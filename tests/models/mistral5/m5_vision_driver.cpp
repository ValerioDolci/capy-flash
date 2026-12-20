// Mistral 5 vision tower below the Engine: reads the checkpoint's vision tensors from a safetensors
// file (the release's shard that holds them), stacks and reorders them as the artifact stores them
// (q|k|v and gate|up rows, the merger's columns in block-row order), pins them, and encodes
// preprocessed images (float32 CHW from the reference) with the streaming encoder. Writes BF16
// dumps of the taps for the reference comparison (tools/ref_m5/compare_tower.py compare) and the
// encode time. Not run by ctest.
//
//   ninfer_mistral5_vision_driver --weights vision.safetensors --images DIR --out DIR [--device N]
//
// DIR holds NAME.f32 (float32 [3, H, W]) and NAME.json ({"height": H, "width": W}) per image.
#include "core/device.h"
#include "models/mistral5/execution/vision.h"

#include <nlohmann/json.hpp>

#include <cuda_runtime.h>

#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <map>
#include <stdexcept>
#include <string>
#include <vector>

using namespace ninfer;
using namespace ninfer::models::mistral5;
namespace fs = std::filesystem;

namespace {

std::uint16_t to_bf16(float value) {
    std::uint32_t bits;
    std::memcpy(&bits, &value, 4);
    if ((bits & 0x7fffffffu) > 0x7f800000u) return 0x7fc0;
    bits += 0x7fffu + ((bits >> 16) & 1u);
    return static_cast<std::uint16_t>(bits >> 16);
}

std::vector<char> read_file(const fs::path& path) {
    std::ifstream in(path, std::ios::binary);
    if (!in) throw std::runtime_error("cannot read " + path.string());
    return std::vector<char>(std::istreambuf_iterator<char>(in), {});
}

struct SafeTensors {
    std::vector<char> data;
    std::map<std::string, std::pair<std::size_t, std::vector<std::int64_t>>> index;
    std::size_t base = 0;

    explicit SafeTensors(const fs::path& path) : data(read_file(path)) {
        std::uint64_t n = 0;
        std::memcpy(&n, data.data(), 8);
        const auto header = nlohmann::json::parse(data.begin() + 8, data.begin() + 8 + n);
        base              = 8 + n;
        for (auto it = header.begin(); it != header.end(); ++it) {
            if (it.key() == "__metadata__") continue;
            if (it.value()["dtype"] != "BF16") throw std::runtime_error(it.key() + " is not BF16");
            index[it.key()] = {it.value()["data_offsets"][0].get<std::size_t>(),
                               it.value()["shape"].get<std::vector<std::int64_t>>()};
        }
    }

    const std::uint16_t* get(const std::string& name, std::size_t elements) const {
        const auto it = index.find(name);
        if (it == index.end()) throw std::runtime_error("missing " + name);
        std::size_t count = 1;
        for (auto d : it->second.second) count *= static_cast<std::size_t>(d);
        if (count != elements) throw std::runtime_error(name + ": unexpected size");
        return reinterpret_cast<const std::uint16_t*>(data.data() + base + it->second.first);
    }
};

// Page-locked BF16 words of the tower in the artifact's order.
struct PinnedTower {
    std::uint16_t* host = nullptr;
    std::size_t used    = 0;
    std::size_t capacity;
    execution::VisionHostWeights weights;

    explicit PinnedTower(std::size_t elements) : capacity(elements) {
        CUDA_CHECK(
            cudaHostAlloc(reinterpret_cast<void**>(&host), elements * 2, cudaHostAllocDefault));
    }

    ~PinnedTower() { cudaFreeHost(host); }

    std::uint16_t* take(std::size_t elements) {
        if (used + elements > capacity) throw std::runtime_error("pinned tower overflow");
        std::uint16_t* out = host + used;
        used += (elements + 127) / 128 * 128;
        return out;
    }

    const void* copy(const std::uint16_t* source, std::size_t elements) {
        std::uint16_t* out = take(elements);
        std::memcpy(out, source, elements * 2);
        return out;
    }
};

class DumpTap final : public execution::VisionTap {
public:
    DumpTap(fs::path dir, std::string name) : dir_(std::move(dir)), name_(std::move(name)) {}

    void capture(std::string_view stage, std::int32_t block, const Tensor& value,
                 cudaStream_t stream) override {
        if (stage == "block" && block % 5 != 0 && block != 29) return;
        CUDA_CHECK(cudaStreamSynchronize(stream));
        std::vector<std::uint16_t> host(static_cast<std::size_t>(value.ne[0]) * value.ne[1]);
        CUDA_CHECK(cudaMemcpy(host.data(), value.data, host.size() * 2, cudaMemcpyDeviceToHost));
        std::string label(stage);
        if (stage == "block") label += std::to_string(block);
        std::ofstream(dir_ / (name_ + "." + label + ".bf16"), std::ios::binary)
            .write(reinterpret_cast<const char*>(host.data()),
                   static_cast<std::streamsize>(host.size() * 2));
        meta_[label] = {value.ne[0], value.ne[1]};
    }

    nlohmann::json meta_;

private:
    fs::path dir_;
    std::string name_;
};

} // namespace

int main(int argc, char** argv) {
    fs::path weights_path, images_dir, out_dir;
    int device = 0;
    for (int i = 1; i + 1 < argc; i += 2) {
        const std::string a = argv[i];
        if (a == "--weights")
            weights_path = argv[i + 1];
        else if (a == "--images")
            images_dir = argv[i + 1];
        else if (a == "--out")
            out_dir = argv[i + 1];
        else if (a == "--device")
            device = std::stoi(argv[i + 1]);
    }
    if (weights_path.empty() || images_dir.empty() || out_dir.empty()) {
        std::cerr << "usage: --weights F --images DIR --out DIR [--device N]\n";
        return 2;
    }
    fs::create_directories(out_dir);
    CUDA_CHECK(cudaSetDevice(device));
    const VisionConfig cfg;
    const std::size_t Hv = cfg.hidden_size, F = cfg.intermediate_size, H = cfg.text_hidden_size;
    const SafeTensors st(weights_path);

    const std::size_t total = Hv * cfg.patch_features() + 3 * Hv +
                              cfg.num_layers * (2 * Hv + 4 * Hv * Hv + 3 * F * Hv) + Hv * 4 * Hv +
                              H * Hv + H * H + 128 * 200;
    PinnedTower tower(total);
    auto& w      = tower.weights;
    w.patch_conv = tower.copy(st.get("vision_encoder.patch_conv.weight", Hv * cfg.patch_features()),
                              Hv * cfg.patch_features());
    w.ln_pre     = tower.copy(st.get("vision_encoder.ln_pre.weight", Hv), Hv);
    for (std::uint32_t l = 0; l < cfg.num_layers; ++l) {
        const std::string p = "vision_encoder.transformer.layers." + std::to_string(l) + ".";
        execution::VisionHostLayer layer;
        layer.attention_norm = tower.copy(st.get(p + "attention_norm.weight", Hv), Hv);
        std::uint16_t* qkv   = tower.take(3 * Hv * Hv);
        std::memcpy(qkv, st.get(p + "attention.wq.weight", Hv * Hv), Hv * Hv * 2);
        std::memcpy(qkv + Hv * Hv, st.get(p + "attention.wk.weight", Hv * Hv), Hv * Hv * 2);
        std::memcpy(qkv + 2 * Hv * Hv, st.get(p + "attention.wv.weight", Hv * Hv), Hv * Hv * 2);
        layer.qkv              = qkv;
        layer.output           = tower.copy(st.get(p + "attention.wo.weight", Hv * Hv), Hv * Hv);
        layer.ffn_norm         = tower.copy(st.get(p + "ffn_norm.weight", Hv), Hv);
        std::uint16_t* gate_up = tower.take(2 * F * Hv);
        std::memcpy(gate_up, st.get(p + "feed_forward.w1.weight", F * Hv), F * Hv * 2);
        std::memcpy(gate_up + F * Hv, st.get(p + "feed_forward.w3.weight", F * Hv), F * Hv * 2);
        layer.gate_up = gate_up;
        layer.down    = tower.copy(st.get(p + "feed_forward.w2.weight", Hv * F), Hv * F);
        w.layers.push_back(layer);
    }
    w.pre_norm = tower.copy(st.get("pre_mm_projector_norm.weight", Hv), Hv);
    {
        // The checkpoint's merger input index is d * 4 + k (channel-major, like F.unfold); the
        // tower feeds four consecutive patch columns, index k * Hv + d.
        const std::uint16_t* src = st.get("patch_merger.merging_layer.weight", Hv * 4 * Hv);
        std::uint16_t* dst       = tower.take(Hv * 4 * Hv);
        for (std::size_t o = 0; o < Hv; ++o) {
            for (std::size_t k = 0; k < 4; ++k) {
                for (std::size_t d = 0; d < Hv; ++d) {
                    dst[o * 4 * Hv + k * Hv + d] = src[o * 4 * Hv + d * 4 + k];
                }
            }
        }
        w.merger = dst;
    }
    w.adapter_in  = tower.copy(st.get("vision_language_adapter.w_in.weight", H * Hv), H * Hv);
    w.adapter_out = tower.copy(st.get("vision_language_adapter.w_out.weight", H * H), H * H);

    execution::VisionEncoder encoder(device);
    cudaStream_t stream;
    CUDA_CHECK(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
    nlohmann::json report;
    for (const auto& entry : fs::directory_iterator(images_dir)) {
        if (entry.path().extension() != ".json") continue;
        const std::string name = entry.path().stem().string();
        const auto meta        = nlohmann::json::parse(std::ifstream(entry.path()));
        const int height = meta["height"], width = meta["width"];
        const int rows      = height / static_cast<int>(cfg.patch_size);
        const int cols      = width / static_cast<int>(cfg.patch_size);
        const auto raw      = read_file(images_dir / (name + ".f32"));
        const auto* pixels  = reinterpret_cast<const float*>(raw.data());
        const std::size_t P = static_cast<std::size_t>(rows) * cols;
        const std::size_t K = cfg.patch_features(), ps = cfg.patch_size;
        const auto pos = execution::vision_patch_positions(rows, cols);
        std::vector<std::uint16_t> patches(P * K);
        for (std::size_t t = 0; t < P; ++t) {
            const std::size_t r = static_cast<std::size_t>(pos[t]);
            const std::size_t c = static_cast<std::size_t>(pos[P + t]);
            std::size_t e       = 0;
            for (std::size_t ch = 0; ch < 3; ++ch)
                for (std::size_t y = 0; y < ps; ++y)
                    for (std::size_t x = 0; x < ps; ++x)
                        patches[t * K + e++] =
                            to_bf16(pixels[(ch * height + r * ps + y) * width + c * ps + x]);
        }
        const auto merged = static_cast<std::uint32_t>(P / 4);
        const auto plan   = execution::plan_vision_workspace(cfg, merged, 256);
        DeviceBuffer workspace(plan.capacity_bytes);
        const DeviceSpan span{workspace.p, plan.capacity_bytes};
        Tensor output = ninfer::models::vision::bind_handoff(span, plan, merged);
        // Warm-up without taps, then a timed run, then the tapped run.
        encoder.encode_image(cfg, w, rows, cols, patches, output, span, plan, stream);
        CUDA_CHECK(cudaStreamSynchronize(stream));
        const auto t0 = std::chrono::steady_clock::now();
        encoder.encode_image(cfg, w, rows, cols, patches, output, span, plan, stream);
        CUDA_CHECK(cudaStreamSynchronize(stream));
        const double ms =
            std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0)
                .count();
        DumpTap tap(out_dir, name);
        encoder.encode_image(cfg, w, rows, cols, patches, output, span, plan, stream, &tap);
        CUDA_CHECK(cudaStreamSynchronize(stream));
        report[name] = {{"rows", rows},
                        {"cols", cols},
                        {"patches", P},
                        {"encode_ms", ms},
                        {"workspace_mib", plan.capacity_bytes / 1048576.0},
                        {"taps", tap.meta_}};
        std::cout << name << ": " << rows << "x" << cols << " patches, encode " << ms
                  << " ms, workspace " << plan.capacity_bytes / 1048576.0 << " MiB\n";
    }
    std::ofstream(out_dir / "report.json") << report.dump(1);
    return 0;
}
