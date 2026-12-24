// Muse Glimmer's image tower below the Engine (execution/vision.h). Loads the artifact with its
// tower at --tp 1 or 2 (devices 0 and 1) and encodes on --vision-rank (0 by default).
//
//   --image PAYLOAD:ROWSxCOLUMNS:DIRECTORY (repeatable)  PAYLOAD the image's patch rows, raw BF16
//         [P, 2 * 3 p²] in raster order, ROWS x COLUMNS its grid in patches. Writes the tower's
//         stages to DIRECTORY as raw BF16, row-major [rows, width]: patch_embed.bf16, pre_norm.bf16
//         and block<i>.bf16 for every 0-based block i of --blocks, [P, Hv] in the image's raster
//         order; merged.bf16 [P / 4, 4 Hv] and output.bf16 [P / 4, H] in the merged tokens' raster
//         order. The stages are compared off line with the reference's
//         (tools/ref_gl/vision_ref.py).
//   --runs N  encodes each image N times more without the dumps and prints the fastest: from the
//         call to the output's last write, the weights streamed from host memory.
// Exit 77 without the artifact or the CUDA devices.

#include "artifact/reader.h"
#include "core/arena.h"
#include "core/device.h"
#include "core/device_scope.h"
#include "models/glimmer/execution/parameters.h"
#include "models/glimmer/execution/vision.h"
#include "models/glimmer/load.h"
#include "models/glimmer/vision_layout.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <exception>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <limits>
#include <memory>
#include <set>
#include <span>
#include <sstream>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace {

using namespace ninfer;
namespace gl   = ninfer::models::glimmer;
namespace exec = ninfer::models::glimmer::execution;
namespace vis  = ninfer::models::vision;
namespace fs   = std::filesystem;

struct Image {
    fs::path payload;
    std::int32_t rows    = 0;
    std::int32_t columns = 0;
    fs::path out;
};

struct Options {
    fs::path artifact;
    int tp          = 2;
    int vision_rank = 0;
    int runs        = 0;
    std::vector<Image> images;
    std::set<std::int32_t> blocks;
};

// Writes every requested stage as raw bytes, the patches' columns in the image's raster order.
class StageFiles final : public exec::VisionTap {
public:
    StageFiles(fs::path directory, std::set<std::int32_t> blocks,
               std::span<const std::int32_t> order)
        : directory_(std::move(directory)), blocks_(std::move(blocks)), order_(order) {}

    void capture(std::string_view stage, std::int32_t block, const Tensor& value,
                 cudaStream_t stream) override {
        std::string name(stage);
        if (stage == "block") {
            if (!blocks_.contains(block)) { return; }
            name += std::to_string(block);
        }
        CUDA_CHECK(cudaStreamSynchronize(stream));
        std::vector<char> bytes(value.bytes());
        CUDA_CHECK(cudaMemcpy(bytes.data(), value.data, bytes.size(), cudaMemcpyDeviceToHost));
        if (static_cast<std::size_t>(value.ne[1]) == order_.size()) {
            const std::size_t row = bytes.size() / order_.size();
            std::vector<char> raster(bytes.size());
            for (std::size_t t = 0; t < order_.size(); ++t) {
                std::memcpy(raster.data() + static_cast<std::size_t>(order_[t]) * row,
                            bytes.data() + t * row, row);
            }
            bytes.swap(raster);
        }
        std::ofstream file(directory_ / (name + ".bf16"), std::ios::binary);
        file.write(bytes.data(), static_cast<std::streamsize>(bytes.size()));
        if (!file) { throw std::runtime_error("cannot write stage " + name); }
    }

private:
    fs::path directory_;
    std::set<std::int32_t> blocks_;
    std::span<const std::int32_t> order_;
};

// The payload's raster rows in the tower's order.
std::vector<std::uint16_t> read_patches(const Image& image, std::size_t features,
                                        std::span<const std::int32_t> order) {
    std::vector<std::uint16_t> raster(order.size() * features);
    std::ifstream file(image.payload, std::ios::binary | std::ios::ate);
    if (!file || static_cast<std::size_t>(file.tellg()) != raster.size() * 2) {
        throw std::runtime_error(image.payload.string() + ": not the patch rows of its grid");
    }
    file.seekg(0);
    file.read(reinterpret_cast<char*>(raster.data()),
              static_cast<std::streamsize>(raster.size() * 2));
    std::vector<std::uint16_t> out(raster.size());
    for (std::size_t t = 0; t < order.size(); ++t) {
        std::memcpy(out.data() + t * features,
                    raster.data() + static_cast<std::size_t>(order[t]) * features, features * 2);
    }
    return out;
}

int run(const Options& options) {
    std::vector<int> devices;
    for (int device = 0; device < options.tp; ++device) { devices.push_back(device); }
    ExecutionContext execution(devices);
    artifact::Reader reader(options.artifact);
    const auto model = gl::materialize_model(
        gl::plan_load(reader, models::LoadOptions{.vision      = true,
                                                  .tp          = options.tp,
                                                  .vision_rank = options.vision_rank}),
        execution);
    const DeviceContext& device = *execution.dev[static_cast<std::size_t>(options.vision_rank)];
    const ScopedCurrentDevice current(device.device);
    const exec::Parameters parameters(*model, options.vision_rank);
    const gl::VisionConfig& config = model->config().vision.value();
    const float eps                = model->config().text.rms_norm_eps;
    exec::VisionEncoder encoder(device.device);
    for (const Image& image : options.images) {
        const vis::Grid grid{1, image.rows, image.columns};
        const std::vector<std::int32_t> order = gl::vision_patch_order(grid, config);
        const gl::VisionLayout layout         = gl::build_vision_layout(grid, config);
        const std::vector<std::uint16_t> patches =
            read_patches(image, config.patch_features(), order);
        const auto merged = static_cast<std::uint32_t>(layout.merged_raster.size());
        // No forward shares this workspace: the smallest general prefix.
        const vis::WorkspacePlan plan =
            exec::plan_vision_workspace(config, merged, vis::kWorkspaceAlignment);
        DeviceBuffer backing(plan.capacity_bytes);
        const DeviceSpan workspace{backing.p, backing.bytes};
        Tensor output = vis::bind_handoff(workspace, plan, merged);
        fs::create_directories(image.out);
        StageFiles files(image.out, options.blocks, order);
        encoder.encode_image(config, *parameters.vision, layout, patches, eps, output, workspace,
                             plan, device.stream, &files);
        CUDA_CHECK(cudaStreamSynchronize(device.stream));
        files.capture("output", 0, output, device.stream);
        double fastest = std::numeric_limits<double>::infinity();
        for (int i = 0; i < options.runs; ++i) {
            const auto begin = std::chrono::steady_clock::now();
            encoder.encode_image(config, *parameters.vision, layout, patches, eps, output,
                                 workspace, plan, device.stream);
            CUDA_CHECK(cudaStreamSynchronize(device.stream));
            fastest = std::min(fastest, std::chrono::duration<double, std::milli>(
                                            std::chrono::steady_clock::now() - begin)
                                            .count());
        }
        std::printf("%s: %d patches, %u merged, %zu window sizes; workspace %.1f MiB",
                    image.out.string().c_str(), layout.patches, merged, layout.windows.size(),
                    double(plan.capacity_bytes) / 1048576.0);
        if (options.runs > 0) { std::printf("; encode %.1f ms", fastest); }
        std::printf("\n");
    }
    return 0;
}

Image parse_image(const std::string& value) {
    const std::size_t last  = value.rfind(':');
    const std::size_t first = last == std::string::npos ? last : value.rfind(':', last - 1);
    Image image;
    char cross = 0;
    if (first != std::string::npos) {
        image.payload = value.substr(0, first);
        image.out     = value.substr(last + 1);
        std::istringstream grid(value.substr(first + 1, last - first - 1));
        grid >> image.rows >> cross >> image.columns;
    }
    if (cross != 'x' || image.rows <= 0 || image.columns <= 0) {
        throw std::invalid_argument("--image takes PAYLOAD:ROWSxCOLUMNS:DIRECTORY");
    }
    return image;
}

Options parse(int argc, char** argv) {
    Options out;
    for (int i = 1; i < argc; i += 2) {
        const std::string flag = argv[i];
        if (i + 1 >= argc) { throw std::invalid_argument(flag + " needs a value"); }
        const std::string value = argv[i + 1];
        if (flag == "--artifact") {
            out.artifact = value;
        } else if (flag == "--tp") {
            out.tp = std::stoi(value);
        } else if (flag == "--vision-rank") {
            out.vision_rank = std::stoi(value);
        } else if (flag == "--runs") {
            out.runs = std::stoi(value);
        } else if (flag == "--image") {
            out.images.push_back(parse_image(value));
        } else if (flag == "--blocks") {
            std::istringstream list(value);
            for (std::string block; std::getline(list, block, ',');) {
                out.blocks.insert(std::stoi(block));
            }
        } else {
            throw std::invalid_argument("unknown flag " + flag);
        }
    }
    return out;
}

} // namespace

int main(int argc, char** argv) {
    try {
        const Options options = parse(argc, argv);
        int devices           = 0;
        if (options.artifact.empty() || cudaGetDeviceCount(&devices) != cudaSuccess ||
            devices < options.tp) {
            std::cout << "SKIP: needs --artifact and " << options.tp << " CUDA devices\n";
            return 77;
        }
        return run(options);
    } catch (const std::exception& error) {
        std::cerr << "FAIL: " << error.what() << '\n';
        return 1;
    }
}
