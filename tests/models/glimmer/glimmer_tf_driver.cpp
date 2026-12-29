// Glimmer Text forward driver below the Engine: loads an artifact at tp 1 or tp 2 (plan_load,
// materialize_model, Parameters per rank), sizes the forward's workspace and the per-rank KV
// state, and drives models/glimmer/execution/forward.h directly.
//
// Modes:
//   score     teacher forcing over the given ids, prefilled in blocks of --block columns; writes a
//             tfdump/1 directory (tools/ref_q4/tfdump.py) with tokens, logits FP32 after the
//             multiplier and the soft cap (the vocabulary's rows of the padded head, rows
//             --logit-rows), hidden/embed (the normed embedding), hidden/L<bb> (the output of
//             layer bb) and hidden/final (the output head's input), for rows --rows. At tp 2 every
//             replicated value of every layer is compared on the two ranks.
//   generate  prefill of the prompt in blocks, then greedy decoding one token at a time up to
//             --max-new tokens or --eos; prints the ids and the prefill and decode rates and, with
//             a reference JSON (tools/ref_gl/greedy.py), the first divergence and the reference's
//             top-1/top-2 margin there. With --graph the decode steps replay one CUDA graph of
//             the T = 1 forward and its argmax (both devices, all-reduces through the mailbox),
//             captured after the prefill; with --graph-check the replayed tokens are compared with
//             the same steps run eagerly on a second load of the model.
//   tp-parity the same ids scored at tp 1 (device 0) and tp 2. The two differ by the BF16
//             rounding of each rank's partials before the two all-reduces of every layer, so the
//             bound is the BF16 reference's own noise: KL(tp1 || tp2) of the capped logits, mean
//             and max, within --kl-mean / --kl-max (twice the synthetic reference's bf16-to-fp64
//             floor), and every replicated value of every layer bit-identical on the two ranks.
//   blocks    the same ids scored token by token and in blocks of each width of --block (a
//             comma-separated list): every column's logits bit for bit (C <= 16 keeps every Op on
//             the arithmetic of one column). With --rows B, B sequences (the ids rotated by b)
//             decoded together as B rows of one call against each decoded alone, bit for bit.
//   chunks    a prompt of --length tokens (the ids over and over) read in calls of each width of
//             --block against calls of 512 columns, which run whole while the widths from 768 up
//             run in slices (forward/overlap.h): the K/V of every layer on every rank and the
//             logits of the last columns, bit for bit. A width W/C: calls of W, each with the
//             route of the call of C it is a piece of, against calls of C.
//   lora      with --lora, an adapter of all four operands: each operand's part alone, the other
//             three left out, against no adapter, in blocks of each width of --block. Every
//             column's logits must differ: a route of the forward that drops an operand's adapter
//             leaves them bit-identical.
// Ids: a whitespace-separated text file, or a reference JSON whose prompt_ids (+ generated_ids
// when scoring) are used. --embedding-host loads every mode's model with the token embedding in
// one mapped page-locked host copy (LoadOptions::embedding_host). Exit 77 without the artifact or
// the CUDA devices. --kv k8v4 keeps the K/V of the global layers in K8V4. --lora FILE
// [--lora-scale S] applies that adapter (docs/maintainer/glimmer-lora.md) to every load of the run.

#include "core/settled_copy.h"
#include "artifact/reader.h"
#include "core/arena.h"
#include "core/decode_graph.h"
#include "core/device.h"
#include "core/device_scope.h"
#include "core/layout.h"
#include "models/glimmer/execution/forward.h"
#include "models/glimmer/execution/parameters.h"
#include "models/glimmer/execution/tp.h"
#include "models/glimmer/load.h"
#include "models/glimmer/load/lora.h"
#include "models/glimmer/state/kv_state.h"
#include "ninfer/ops/allreduce.h"
#include "ninfer/ops/m5_head.h"
#include "ninfer/ops/peer_mailbox.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <map>
#include <memory>
#include <numeric>
#include <optional>
#include <set>
#include <sstream>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace {

using namespace ninfer;
namespace gl   = ninfer::models::glimmer;
namespace exec = ninfer::models::glimmer::execution;
namespace fs   = std::filesystem;

float bf16_to_float(std::uint16_t bits) {
    const std::uint32_t word = std::uint32_t(bits) << 16;
    float value;
    std::memcpy(&value, &word, sizeof(value));
    return value;
}

std::vector<float> download(const Tensor& t, cudaStream_t stream) {
    CUDA_CHECK(cudaStreamSynchronize(stream));
    const auto n = static_cast<std::size_t>(t.numel());
    std::vector<float> out(n);
    if (t.dtype == DType::FP32) {
        CUDA_CHECK(cudaMemcpy(out.data(), t.data, n * 4, cudaMemcpyDeviceToHost));
    } else if (t.dtype == DType::BF16) {
        std::vector<std::uint16_t> bits(n);
        CUDA_CHECK(cudaMemcpy(bits.data(), t.data, n * 2, cudaMemcpyDeviceToHost));
        for (std::size_t i = 0; i < n; ++i) { out[i] = bf16_to_float(bits[i]); }
    } else {
        throw std::invalid_argument("tap of an unexpected dtype");
    }
    return out;
}

std::vector<std::uint8_t> download_bytes(const Tensor& t, cudaStream_t stream) {
    CUDA_CHECK(cudaStreamSynchronize(stream));
    std::vector<std::uint8_t> out(t.bytes());
    CUDA_CHECK(cudaMemcpy(out.data(), t.data, out.size(), cudaMemcpyDeviceToHost));
    return out;
}

// .npy v1.0, little-endian, C order.
void write_npy(const fs::path& path, const char* descr, const void* data, std::size_t item,
               const std::vector<std::size_t>& shape) {
    std::string dims;
    std::size_t count = 1;
    for (const auto d : shape) {
        dims += std::to_string(d) + ",";
        count *= d;
    }
    if (shape.size() > 1) { dims.pop_back(); }
    std::string header = "{'descr': '" + std::string(descr) +
                         "', 'fortran_order': False, 'shape': (" + dims + "), }";
    const std::size_t total = 10 + header.size() + 1;
    header.append((64 - total % 64) % 64, ' ');
    header.push_back('\n');
    std::ofstream out(path, std::ios::binary);
    out.write("\x93NUMPY\x01\x00", 8);
    const auto len = static_cast<std::uint16_t>(header.size());
    out.write(reinterpret_cast<const char*>(&len), 2);
    out.write(header.data(), static_cast<std::streamsize>(header.size()));
    out.write(static_cast<const char*>(data), static_cast<std::streamsize>(count * item));
    if (!out) { throw std::runtime_error("cannot write " + path.string()); }
}

void write_rows(const fs::path& path, const std::vector<std::int64_t>& rows) {
    write_npy(path, "<i8", rows.data(), 8, {rows.size()});
}

std::vector<std::int32_t> int_array(const std::string& text, const std::string& key) {
    const auto at = text.find("\"" + key + "\"");
    if (at == std::string::npos) { return {}; }
    const auto open  = text.find('[', at);
    const auto close = text.find(']', open);
    std::vector<std::int32_t> out;
    std::stringstream in(text.substr(open + 1, close - open - 1));
    std::string item;
    while (std::getline(in, item, ',')) {
        if (item.find_first_not_of(" \n\t\r") != std::string::npos) {
            out.push_back(std::stoi(item));
        }
    }
    return out;
}

// The reference's per-step margins (tools/ref_gl/greedy.py "steps": top1, logit, margin).
std::vector<double> step_margins(const std::string& text) {
    std::vector<double> out;
    auto at = text.find("\"steps\"");
    if (at == std::string::npos) { return out; }
    const auto end = text.find(']', at);
    while ((at = text.find("\"margin\"", at)) != std::string::npos && at < end) {
        at = text.find(':', at);
        out.push_back(std::stod(text.substr(at + 1)));
    }
    return out;
}

struct Ids {
    std::vector<std::int32_t> prompt, continuation;
    std::vector<double> margins;
};

Ids read_ids(const fs::path& path) {
    std::ifstream in(path);
    if (!in) { throw std::runtime_error("cannot read " + path.string()); }
    std::stringstream buffer;
    buffer << in.rdbuf();
    const std::string text = buffer.str();
    Ids ids;
    if (path.extension() == ".json") {
        ids.prompt       = int_array(text, "prompt_ids");
        ids.continuation = int_array(text, "generated_ids");
        ids.margins      = step_margins(text);
    } else {
        std::stringstream words(text);
        std::int32_t id = 0;
        while (words >> id) { ids.prompt.push_back(id); }
    }
    if (ids.prompt.empty()) { throw std::runtime_error(path.string() + ": no ids"); }
    return ids;
}

// Positions (sequence indices) a spec selects: "all" or comma-separated a, a-b, negative from
// the end ("0-3,-28--1").
std::set<std::int64_t> select_rows(const std::string& spec, std::int64_t length) {
    std::set<std::int64_t> out;
    if (spec == "all") {
        for (std::int64_t i = 0; i < length; ++i) { out.insert(i); }
        return out;
    }
    std::stringstream in(spec);
    std::string item;
    auto resolve = [&](std::int64_t v) { return v < 0 ? length + v : v; };
    while (std::getline(in, item, ',')) {
        const auto dash = item.find('-', 1);
        std::int64_t a = std::stoll(item.substr(0, dash)), b = a;
        if (dash != std::string::npos) { b = std::stoll(item.substr(dash + 1)); }
        for (std::int64_t i = resolve(a); i <= resolve(b); ++i) {
            if (i >= 0 && i < length) { out.insert(i); }
        }
    }
    return out;
}

std::vector<std::string> split_list(const std::string& text) {
    std::vector<std::string> out;
    std::stringstream list(text);
    std::string item;
    while (std::getline(list, item, ',')) {
        if (!item.empty()) { out.push_back(item); }
    }
    return out;
}

// tfdump/1 point names: hidden/embed, hidden/L<bb>, hidden/final.
std::string point_name(std::int32_t layer, std::string_view part) {
    if (layer == exec::ForwardTap::kHeadTap) { return std::string(part); }
    char name[16];
    std::snprintf(name, sizeof(name), "L%02d", layer);
    return name;
}

// Collects the wanted rows of the hidden points on the host (rank 0's copy); at tp 2 counts the
// replicated points whose two rank copies differ.
class DumpTap final : public exec::ForwardTap {
public:
    DumpTap(std::set<std::int64_t> rows, bool compare)
        : rows_(std::move(rows)), compare_(compare) {}

    bool wants(std::int32_t layer, std::string_view part) const override {
        return layer != kHeadTap || part == "embed" || part == "final";
    }

    void capture(std::int32_t layer, std::string_view part, const Tensor& value,
                 std::int32_t first_position, cudaStream_t stream) override {
        if (rows_.empty()) { return; }
        const auto host = download(value, stream);
        const auto H    = static_cast<std::size_t>(value.ne[0]);
        const auto T    = static_cast<std::size_t>(value.ne[1]);
        auto& store     = points_[point_name(layer, part)];
        for (std::size_t t = 0; t < T; ++t) {
            const std::int64_t position = first_position + static_cast<std::int64_t>(t);
            if (rows_.count(position) == 0) { continue; }
            store[position].assign(host.begin() + std::ptrdiff_t(t * H),
                                   host.begin() + std::ptrdiff_t((t + 1) * H));
        }
    }

    void compare_ranks(std::int32_t layer, std::string_view part, const Tensor& rank0,
                       const Tensor& rank1, cudaStream_t stream0, cudaStream_t stream1) override {
        if (!compare_) { return; }
        const auto a = download_bytes(rank0, stream0);
        std::vector<std::uint8_t> b;
        {
            const ScopedCurrentDevice scope(1);
            b = download_bytes(rank1, stream1);
        }
        ++compared_;
        if (a != b) {
            ++differing_;
            if (differing_ <= 8) {
                std::printf("rank copies differ at %s\n", point_name(layer, part).c_str());
            }
        }
    }

    void save(const fs::path& directory) const {
        fs::create_directories(directory / "hidden");
        for (const auto& [name, store] : points_) {
            if (store.empty()) { continue; }
            std::vector<std::int64_t> rows;
            std::vector<float> data;
            for (const auto& [position, row] : store) {
                rows.push_back(position);
                data.insert(data.end(), row.begin(), row.end());
            }
            const auto width = store.begin()->second.size();
            write_npy(directory / "hidden" / (name + ".npy"), "<f4", data.data(), 4,
                      {rows.size(), width});
            write_rows(directory / "hidden" / (name + ".rows.npy"), rows);
        }
    }

    [[nodiscard]] std::size_t compared() const { return compared_; }

    [[nodiscard]] std::size_t differing() const { return differing_; }

private:
    std::set<std::int64_t> rows_;
    bool compare_;
    std::map<std::string, std::map<std::int64_t, std::vector<float>>> points_;
    std::size_t compared_ = 0, differing_ = 0;
};

// --embedding-host, for every Session of the run.
bool embedding_host = false;

// --kv, for every Session of the run.
KvCacheStorage kv_storage = KvCacheStorage::BFloat16;

// --lora, --lora-scale, for every Session of the run.
LoraOptions lora_options;

// The one operand (an index of loading::LoraLayer) whose adapter a Session keeps; empty: all.
std::optional<std::size_t> lora_operand;

std::uint64_t used_bytes(int device) {
    const ScopedCurrentDevice scope(device);
    std::size_t free = 0, total = 0;
    CUDA_CHECK(cudaMemGetInfo(&free, &total));
    return total - free;
}

// One loaded model with its forward, workspace and the state of `lanes` sequences.
class Session {
public:
    Session(const fs::path& artifact, int tp, std::int32_t max_block, std::int32_t max_logits,
            std::uint32_t max_context, std::uint32_t lanes = 1)
        : tp_(tp), lanes_(lanes) {
        std::vector<int> devices;
        for (int d = 0; d < tp; ++d) { devices.push_back(d); }
        execution_.emplace(devices);
        if (tp == 2) {
            peer_                   = ops::enable_peer_access(*execution_);
            execution_->peer_access = peer_;
            events_.emplace(*execution_);
        }
        reader_.emplace(artifact);
        models::LoadOptions options{};
        options.tp             = tp;
        options.embedding_host = embedding_host;
        auto plan              = gl::plan_load(*reader_, options);
        model_                 = gl::materialize_model(std::move(plan), *execution_);
        config_                = model_->config().text;
        rank_config_           = tp == 2 ? exec::shard_text_config(config_, 2) : config_;
        bounds_                = {.max_tokens        = max_block,
                                  .max_logit_columns = std::max<std::int32_t>(max_logits, std::int32_t(lanes)),
                                  .max_rows          = std::int32_t(lanes),
                                  .max_context       = max_context,
                                  .kv_storage        = kv_storage};
        std::optional<gl::loading::Lora> lora;
        if (!lora_options.path.empty()) {
            lora = gl::loading::load_lora(lora_options, config_, tp);
            for (auto& layers : lora->ranks) {
                for (auto& layer : layers) {
                    for (std::size_t g = 0; g < layer.size(); ++g) {
                        if (lora_operand && g != *lora_operand) { layer[g] = {}; }
                    }
                }
            }
        }
        for (int r = 0; r < tp; ++r) {
            const ScopedCurrentDevice scope(r);
            parameters_[r] =
                std::make_unique<exec::Parameters>(*model_, r, lora ? &*lora : nullptr);
        }
        const std::int32_t columns = std::max(max_block, std::int32_t(lanes));
        if (tp == 2 && !peer_) {
            // The Program's exchange (glimmer/program/execution.cpp) for these call bounds.
            exchange_.emplace(*execution_,
                              exec::host_exchange_capacity(std::int32_t(config_.hidden_size),
                                                           parameters_[1]->text.head_rows, columns,
                                                           bounds_.max_logit_columns),
                              std::size_t(1) << 20);
            events_->attach_host_exchange(&*exchange_);
        }
        std::array<exec::ForwardRank<WorkspaceArena>, 2> plan_ranks{};
        for (int r = 0; r < tp; ++r) {
            plan_ranks[r].config     = &rank_config_;
            plan_ranks[r].parameters = parameters_[r].get();
            plan_ranks[r].device     = r;
        }
        workspace_bytes_ = exec::forward_workspace_bytes(config_, plan_ranks, tp, bounds_);
        for (int r = 0; r < tp; ++r) {
            const ScopedCurrentDevice scope(r);
            LayoutBuilder builder;
            layout_[r] =
                gl::plan_kv_state(builder, rank_config_, max_context, lanes, 0, kv_storage);
            backing_[r] = std::make_unique<DeviceBuffer>(layout_[r].bytes);
            backing_[r]->fill(0);
            state_[r] = std::make_unique<gl::KvState>(
                DeviceSpan{backing_[r]->p, backing_[r]->bytes}, layout_[r]);
            work_[r]      = std::make_unique<WorkspaceArena>(workspace_bytes_);
            ids_[r]       = std::make_unique<DeviceBuffer>(std::size_t(columns) * 4);
            positions_[r] = std::make_unique<DeviceBuffer>(std::size_t(columns) * 4);
        }
        const ScopedCurrentDevice scope(0);
        logits_mem_ = std::make_unique<DeviceBuffer>(std::size_t(config_.padded_vocab_size) *
                                                     std::size_t(bounds_.max_logit_columns) * 4);
        argmax_mem_ = std::make_unique<DeviceBuffer>(std::size_t(lanes) * 4);
    }

    [[nodiscard]] const gl::TextConfig& config() const { return config_; }

    [[nodiscard]] std::size_t workspace_bytes() const { return workspace_bytes_; }

    [[nodiscard]] std::size_t state_bytes() const { return layout_[0].bytes; }

    [[nodiscard]] std::size_t workspace_peak(int r) const { return work_[r]->peak_used(); }

    // The K/V state of rank `r` as it stands.
    [[nodiscard]] std::vector<std::byte> state_host(int r) const {
        const ScopedCurrentDevice scope(r);
        std::vector<std::byte> host(backing_[r]->bytes);
        CUDA_CHECK(cudaMemcpy(host.data(), backing_[r]->p, host.size(), cudaMemcpyDeviceToHost));
        return host;
    }

    // A new sequence on lane `lane`: its next call starts at position 0.
    void reset(std::uint32_t lane = 0) {
        if (lanes_ == 1) {
            for (int r = 0; r < tp_; ++r) {
                const ScopedCurrentDevice scope(r);
                state_[r]->reset(stream(r));
                CUDA_CHECK(cudaStreamSynchronize(stream(r)));
            }
        }
        position_[lane] = 0;
    }

    // Runs `ids` (at most max_block) on `lane` at its position; the capped logits of the last
    // `logits` columns land in logits() on rank 0. `route_tokens` as exec::ForwardColumns.
    void step(const std::vector<std::int32_t>& ids, std::int32_t logits, exec::ForwardTap* tap,
              std::uint32_t lane = 0, std::uint32_t route_tokens = 0) {
        const auto T = static_cast<std::int32_t>(ids.size());
        std::vector<std::int32_t> positions(ids.size());
        std::iota(positions.begin(), positions.end(), position_[lane]);
        upload(ids, positions, {lane});
        auto ranks = forward_ranks(T);
        exec::Forward<WorkspaceArena> forward(
            config_, ranks, tp_, {&*execution_, events_ ? &*events_ : nullptr}, bounds_);
        bind_logits(logits);
        {
            const ScopedCurrentDevice scope(0);
            forward.run(ids_tensors(T),
                        exec::ForwardColumns{.width          = T,
                                             .first_position = position_[lane],
                                             .logit_columns  = logits,
                                             .route_tokens   = route_tokens},
                        exec::ForwardLogits{&logits_}, tap);
        }
        synchronize();
        position_[lane] += T;
    }

    // One decode token of each lane of `lanes` (distinct) as the rows of one call; every row's
    // logits land in logits().
    void step_rows(const std::vector<std::int32_t>& ids, const std::vector<std::uint32_t>& lanes) {
        const auto B = static_cast<std::int32_t>(ids.size());
        std::vector<std::int32_t> positions;
        std::uint32_t keys = 0;
        for (const auto lane : lanes) {
            positions.push_back(position_[lane]);
            keys = std::max(keys, std::uint32_t(position_[lane] + 1));
        }
        upload(ids, positions, lanes);
        auto ranks = forward_ranks(B);
        exec::Forward<WorkspaceArena> forward(
            config_, ranks, tp_, {&*execution_, events_ ? &*events_ : nullptr}, bounds_);
        bind_logits(B);
        {
            const ScopedCurrentDevice scope(0);
            forward.run(ids_tensors(B), exec::ForwardColumns{B, 0, B, B, keys, keys},
                        exec::ForwardLogits{&logits_}, nullptr);
        }
        synchronize();
        for (const auto lane : lanes) { ++position_[lane]; }
    }

    // Captures one decode step of lane 0 (T = 1, its logits and the argmax on rank 0) into one
    // graph over both devices, with the mailbox as the transport of its all-reduces. The forward
    // reads the token and its position from the fixed device buffers, so the graph replays at any
    // position up to the context.
    void capture_decode() {
        transport();
        upload({0}, {position_[0]}, {0});
        auto ranks = forward_ranks(1);
        exec::Forward<WorkspaceArena> forward(
            config_, ranks, tp_, {&*execution_, events_ ? &*events_ : nullptr}, bounds_);
        bind_logits(1);
        synchronize();
        const ScopedCurrentDevice scope(0);
        const auto ids = ids_tensors(1);
        auto body      = [&] {
            forward.run(ids, exec::ForwardColumns{1, position_[0], 1, 1, 1, bounds_.max_context},
                             exec::ForwardLogits{&logits_}, nullptr);
            Tensor out(argmax_mem_->p, DType::I32, {1});
            ops::greedy_argmax_f32(logits_, nullptr, std::int32_t(config_.vocab_size), out,
                                        stream(0));
        };
        if (tp_ == 2) {
            definition_.capture(stream(0), body, DecodeGraphPeerCapture{&*bridge_, stream(1)});
        } else {
            definition_.capture(stream(0), body);
        }
        graph_.instantiate(definition_);
        graph_.upload(stream(0));
        synchronize();
        std::printf("decode graph: %zu nodes over %d device(s)\n", definition_.node_count(), tp_);
    }

    // One captured decode step: token `id` at lane 0's position; returns the argmax.
    [[nodiscard]] std::int32_t replay(std::int32_t id) {
        upload({id}, {position_[0]}, {0});
        const ScopedCurrentDevice scope(0);
        if (tp_ == 2) { bridge_->gate_launch(stream(1), stream(0)); }
        graph_.launch(stream(0));
        if (tp_ == 2) { bridge_->gate_peer_after_launch(stream(1), stream(0)); }
        std::int32_t next = 0;
        CUDA_CHECK(cudaStreamSynchronize(stream(0)));
        CUDA_CHECK(cudaMemcpy(&next, argmax_mem_->p, 4, cudaMemcpyDeviceToHost));
        synchronize();
        ++position_[0];
        return next;
    }

    // The argmax over the vocabulary of the last logit column.
    [[nodiscard]] std::int32_t argmax_last() {
        const ScopedCurrentDevice scope(0);
        Tensor last = logits_.slice(1, logits_.ne[1] - 1, 1);
        Tensor out(argmax_mem_->p, DType::I32, {1});
        ops::greedy_argmax_f32(last, nullptr, std::int32_t(config_.vocab_size), out, stream(0));
        std::int32_t id = 0;
        CUDA_CHECK(cudaStreamSynchronize(stream(0)));
        CUDA_CHECK(cudaMemcpy(&id, argmax_mem_->p, 4, cudaMemcpyDeviceToHost));
        return id;
    }

    // Rank 0's capped logits of the last call: per column the vocabulary's rows.
    [[nodiscard]] std::vector<std::vector<float>> logits_host() const {
        const ScopedCurrentDevice scope(0);
        const auto host      = download(logits_, stream(0));
        const std::size_t Vp = config_.padded_vocab_size, V = config_.vocab_size;
        std::vector<std::vector<float>> out;
        for (std::int32_t c = 0; c < logits_.ne[1]; ++c) {
            out.emplace_back(host.begin() + std::ptrdiff_t(c * Vp),
                             host.begin() + std::ptrdiff_t(c * Vp + V));
        }
        return out;
    }

    // Rank 0's capped logits of the last call as stored words, the padding rows included.
    [[nodiscard]] std::vector<std::uint8_t> logits_bits() const {
        const ScopedCurrentDevice scope(0);
        return download_bytes(logits_, stream(0));
    }

    [[nodiscard]] cudaStream_t stream(int r) const { return execution_->dev[r]->stream; }

private:
    // Uploads the call's ids, positions and (more than one lane) its rows' lanes into every
    // rank's fixed buffers (streams idle first).
    void upload(const std::vector<std::int32_t>& ids, const std::vector<std::int32_t>& positions,
                const std::vector<std::uint32_t>& lanes) {
        const std::vector<std::int32_t> rows(lanes.begin(), lanes.end());
        for (int r = 0; r < tp_; ++r) {
            const ScopedCurrentDevice scope(r);
            CUDA_CHECK(cudaStreamSynchronize(stream(r)));
            ids_[r]->copy_from_host(ids.data(), ids.size() * 4);
            positions_[r]->copy_from_host(positions.data(), positions.size() * 4);
            if (lanes_ > 1) {
                const Tensor device = state_[r]->rows(std::int32_t(rows.size()));
                CUDA_CHECK(ninfer::try_copy_to_device(device.data, rows.data(), rows.size() * 4));
            }
        }
    }

    [[nodiscard]] std::array<Tensor, 2> ids_tensors(std::int32_t T) const {
        std::array<Tensor, 2> out;
        for (int r = 0; r < tp_; ++r) { out[r] = Tensor(ids_[r]->p, DType::I32, {T}); }
        return out;
    }

    std::array<exec::ForwardRank<WorkspaceArena>, 2> forward_ranks(std::int32_t T) {
        std::array<exec::ForwardRank<WorkspaceArena>, 2> ranks{};
        for (int r = 0; r < tp_; ++r) {
            position_tensors_[r] = Tensor(positions_[r]->p, DType::I32, {T});
            ranks[r].config      = &rank_config_;
            ranks[r].parameters  = parameters_[r].get();
            ranks[r].work        = work_[r].get();
            ranks[r].stream      = stream(r);
            ranks[r].device      = r;
            ranks[r].state       = state_[r].get();
            ranks[r].positions   = &position_tensors_[r];
        }
        return ranks;
    }

    void bind_logits(std::int32_t logits) {
        logits_ = Tensor(logits_mem_->p, DType::FP32,
                         {std::int32_t(config_.padded_vocab_size), std::max(logits, 1)});
    }

    void transport() {
        if (tp_ != 2 || mailbox_) { return; }
        mailbox_.emplace(*execution_, std::size_t{16} << 10, 2);
        // Every kernel that follows an exchange of the forward waits for its dependency before it
        // reads the stream's data, so an exchange may release it at entry.
        mailbox_->set_release_dependents(true);
        events_->attach_mailbox(&*mailbox_);
        bridge_.emplace(0, 1);
    }

    void synchronize() const {
        for (int r = 0; r < tp_; ++r) {
            const ScopedCurrentDevice scope(r);
            CUDA_CHECK(cudaStreamSynchronize(stream(r)));
        }
    }

    int tp_;
    std::uint32_t lanes_ = 1;
    bool peer_           = false;
    std::optional<ExecutionContext> execution_;
    std::optional<ops::PeerEvents> events_;
    std::optional<ops::HostExchange> exchange_;
    std::optional<artifact::Reader> reader_;
    std::unique_ptr<gl::Model> model_;
    gl::TextConfig config_, rank_config_;
    exec::ForwardBounds bounds_;
    std::array<std::unique_ptr<exec::Parameters>, 2> parameters_;
    std::size_t workspace_bytes_ = 0;
    std::array<gl::KvStateLayout, 2> layout_;
    std::array<std::unique_ptr<DeviceBuffer>, 2> backing_, ids_, positions_;
    std::array<std::unique_ptr<gl::KvState>, 2> state_;
    std::array<std::unique_ptr<WorkspaceArena>, 2> work_;
    std::unique_ptr<DeviceBuffer> logits_mem_, argmax_mem_;
    Tensor logits_;
    std::array<Tensor, 2> position_tensors_;
    std::map<std::uint32_t, std::int32_t> position_;
    std::optional<ops::PeerMailbox> mailbox_;
    std::optional<DecodeGraphPeerBridge> bridge_;
    DecodeGraphDefinition definition_;
    DecodeGraphExecutable graph_;
};

struct Options {
    fs::path artifact, ids, out;
    std::string mode  = "score";
    int tp            = 2;
    std::string block = "64";
    std::string rows = "all", logit_rows = "all";
    std::int32_t max_new  = 128;
    std::int32_t eos      = 200001;
    std::uint32_t context = 0;
    std::uint32_t lanes   = 1; // blocks: B rows decoded together
    std::int32_t length   = 0; // chunks: the prompt's tokens
    double kl_mean = 0, kl_max = 0;
    bool graph       = false;
    bool graph_check = false; // generate --graph: the replayed steps against eager on a second load
};

using Clock = std::chrono::steady_clock;

double seconds(Clock::time_point a, Clock::time_point b) {
    return std::chrono::duration<double>(b - a).count();
}

std::int32_t first_block(const Options& o) { return std::stoi(split_list(o.block).at(0)); }

// Scores `seq` in blocks on lane 0; returns the capped logits of every column, [T][V], or with
// `keep` of its rows only (the others left empty).
std::vector<std::vector<float>> score(Session& session, const std::vector<std::int32_t>& seq,
                                      std::int32_t block, exec::ForwardTap* tap = nullptr,
                                      const std::set<std::int64_t>* keep = nullptr) {
    session.reset();
    std::vector<std::vector<float>> out;
    for (std::size_t first = 0; first < seq.size(); first += std::size_t(block)) {
        const std::vector<std::int32_t> ids(
            seq.begin() + static_cast<std::ptrdiff_t>(first),
            seq.begin() + static_cast<std::ptrdiff_t>(std::min(seq.size(), first + block)));
        session.step(ids, static_cast<std::int32_t>(ids.size()), tap);
        for (auto& column : session.logits_host()) {
            const auto position = static_cast<std::int64_t>(out.size());
            out.emplace_back();
            if (keep == nullptr || keep->count(position) != 0) { out.back() = std::move(column); }
        }
    }
    return out;
}

// KL(a || b) of the distributions of every column's capped logits, in FP64: mean and max.
std::pair<double, double> kl_columns(const std::vector<std::vector<float>>& a,
                                     const std::vector<std::vector<float>>& b) {
    double sum = 0, worst = 0;
    for (std::size_t t = 0; t < a.size(); ++t) {
        const auto n = a[t].size();
        double ma = -1e300, mb = -1e300;
        for (std::size_t i = 0; i < n; ++i) {
            ma = std::max(ma, double(a[t][i]));
            mb = std::max(mb, double(b[t][i]));
        }
        double za = 0, zb = 0;
        for (std::size_t i = 0; i < n; ++i) {
            za += std::exp(double(a[t][i]) - ma);
            zb += std::exp(double(b[t][i]) - mb);
        }
        double kl = 0;
        for (std::size_t i = 0; i < n; ++i) {
            const double la = double(a[t][i]) - ma - std::log(za);
            const double lb = double(b[t][i]) - mb - std::log(zb);
            kl += std::exp(la) * (la - lb);
        }
        sum += kl;
        worst = std::max(worst, kl);
    }
    return {sum / double(std::max<std::size_t>(a.size(), 1)), worst};
}

// Columns whose logits differ in any bit; prints the first few.
std::size_t differing_columns(const std::vector<std::vector<float>>& a,
                              const std::vector<std::vector<float>>& b, const std::string& label) {
    std::size_t differing = 0;
    for (std::size_t t = 0; t < std::min(a.size(), b.size()); ++t) {
        if (std::memcmp(a[t].data(), b[t].data(), a[t].size() * 4) == 0) { continue; }
        float worst = 0;
        for (std::size_t i = 0; i < a[t].size(); ++i) {
            worst = std::max(worst, std::abs(a[t][i] - b[t][i]));
        }
        if (++differing <= 8) {
            std::printf("%s: column %zu differs, max |diff| %g\n", label.c_str(), t, double(worst));
        }
    }
    return differing + (a.size() != b.size() ? 1 : 0);
}

int run_score(const Options& o) {
    const Ids ids                 = read_ids(o.ids);
    std::vector<std::int32_t> seq = ids.prompt;
    seq.insert(seq.end(), ids.continuation.begin(), ids.continuation.end());
    const auto length = static_cast<std::int64_t>(seq.size());
    const auto block  = std::min<std::int32_t>(first_block(o), static_cast<std::int32_t>(length));
    Session session(o.artifact, o.tp, block, block,
                    o.context ? o.context : static_cast<std::uint32_t>(length));
    DumpTap tap(select_rows(o.rows, length), o.tp == 2);
    const auto logit_rows = select_rows(o.logit_rows, length);
    const auto t0         = Clock::now();
    const auto columns    = score(session, seq, block, &tap, &logit_rows);
    const double busy     = seconds(t0, Clock::now());
    const std::size_t V   = session.config().vocab_size;
    std::vector<std::int64_t> rows;
    std::vector<float> logits;
    for (std::int64_t t = 0; t < length; ++t) {
        if (logit_rows.count(t) == 0) { continue; }
        rows.push_back(t);
        logits.insert(logits.end(), columns[std::size_t(t)].begin(), columns[std::size_t(t)].end());
    }
    fs::create_directories(o.out);
    tap.save(o.out);
    std::vector<std::int64_t> tokens(seq.begin(), seq.end());
    write_npy(o.out / "tokens.npy", "<i8", tokens.data(), 8, {tokens.size()});
    write_npy(o.out / "logits.npy", "<f4", logits.data(), 4, {rows.size(), V});
    write_rows(o.out / "rows.npy", rows);
    std::ofstream meta(o.out / "meta.json");
    meta << "{\"format\": \"tfdump/1\", \"producer\": \"capy-glimmer-tf-driver\", \"tp\": " << o.tp
         << ", \"block\": " << block << ", \"T\": " << length << ", \"artifact\": \""
         << o.artifact.string() << "\"}\n";
    std::printf("score: %lld tokens, blocks of %d, tp %d, %.2f s (with taps)\n",
                static_cast<long long>(length), block, o.tp, busy);
    std::printf("workspace %.1f MiB per rank (peak used %.1f MiB), state %.1f MiB per rank\n",
                double(session.workspace_bytes()) / (1 << 20),
                double(session.workspace_peak(0)) / (1 << 20),
                double(session.state_bytes()) / (1 << 20));
    if (o.tp == 2) {
        std::printf("rank parity: %zu replicated points compared, %zu differing\n", tap.compared(),
                    tap.differing());
        return tap.differing() == 0 && tap.compared() > 0 ? 0 : 1;
    }
    return 0;
}

int run_generate(const Options& o) {
    const Ids ids      = read_ids(o.ids);
    const auto prompt  = static_cast<std::int32_t>(ids.prompt.size());
    const auto block   = std::min(first_block(o), prompt);
    const auto context = o.context ? o.context : static_cast<std::uint32_t>(prompt + o.max_new);
    Session session(o.artifact, o.tp, block, 1, context);
    session.reset();
    const auto t0 = Clock::now();
    for (std::int32_t first = 0; first < prompt; first += block) {
        session.step(
            {ids.prompt.begin() + first, ids.prompt.begin() + std::min(prompt, first + block)}, 1,
            nullptr);
    }
    std::vector<std::int32_t> generated{session.argmax_last()};
    const auto prefilled = Clock::now();
    if (o.graph) { session.capture_decode(); }
    const auto t1 = Clock::now();
    while (static_cast<std::int32_t>(generated.size()) < o.max_new && generated.back() != o.eos) {
        if (o.graph) {
            generated.push_back(session.replay(generated.back()));
        } else {
            session.step({generated.back()}, 1, nullptr);
            generated.push_back(session.argmax_last());
        }
    }
    const auto t2           = Clock::now();
    const double prefill_s  = seconds(t0, prefilled);
    const double decode_s   = seconds(t1, t2);
    const auto decode_steps = static_cast<double>(generated.size() - 1);
    std::printf("generated:");
    for (const auto id : generated) { std::printf(" %d", id); }
    std::printf("\nprefill %d tokens in %.3f s = %.1f tok/s (blocks of %d); decode %zu tokens in "
                "%.3f s = %.2f tok/s (%s)\n",
                prompt, prefill_s, prompt / prefill_s, block, generated.size() - 1, decode_s,
                decode_steps > 0 ? decode_steps / decode_s : 0.0, o.graph ? "graph" : "eager");
    for (int r = 0; r < o.tp; ++r) {
        std::printf("rank %d: device memory in use %.2f GiB (workspace %.1f MiB, peak used %.1f "
                    "MiB; state %.1f MiB)\n",
                    r, double(used_bytes(r)) / (1ULL << 30),
                    double(session.workspace_bytes()) / (1 << 20),
                    double(session.workspace_peak(r)) / (1 << 20),
                    double(session.state_bytes()) / (1 << 20));
    }
    int failures = 0;
    if (o.graph && o.graph_check) {
        // The replayed steps against the same steps run eagerly on a second model and state.
        Session eager(o.artifact, o.tp, block, 1, context);
        eager.reset();
        for (std::int32_t first = 0; first < prompt; first += block) {
            eager.step(
                {ids.prompt.begin() + first, ids.prompt.begin() + std::min(prompt, first + block)},
                1, nullptr);
        }
        std::vector<std::int32_t> again{eager.argmax_last()};
        for (std::size_t i = 0; i + 1 < generated.size(); ++i) {
            eager.step({generated[i]}, 1, nullptr);
            again.push_back(eager.argmax_last());
        }
        const bool same = again == generated;
        failures += same ? 0 : 1;
        std::printf("graph against eager: %s over %zu tokens\n", same ? "identical" : "DIFFERENT",
                    generated.size());
    }
    if (!ids.continuation.empty()) {
        std::size_t same = 0;
        while (same < generated.size() && same < ids.continuation.size() &&
               generated[same] == ids.continuation[same]) {
            ++same;
        }
        if (same == std::min(generated.size(), ids.continuation.size())) {
            std::printf("reference: identical over %zu tokens\n", same);
        } else {
            std::printf("reference: first divergence at step %zu (engine %d, reference %d), "
                        "reference margin there %.4f\n",
                        same, generated[same], ids.continuation[same],
                        same < ids.margins.size() ? ids.margins[same] : -1.0);
        }
    }
    if (!o.out.empty()) {
        std::ofstream out(o.out);
        out << "{\"generated_ids\": [";
        for (std::size_t i = 0; i < generated.size(); ++i) {
            out << (i ? ", " : "") << generated[i];
        }
        out << "], \"prefill_s\": " << prefill_s << ", \"decode_s\": " << decode_s
            << ", \"prompt\": " << prompt << ", \"block\": " << block << ", \"tp\": " << o.tp
            << "}\n";
    }
    return failures;
}

int run_tp_parity(const Options& o) {
    const Ids ids = read_ids(o.ids);
    const auto block =
        std::min<std::int32_t>(first_block(o), static_cast<std::int32_t>(ids.prompt.size()));
    const auto context = static_cast<std::uint32_t>(ids.prompt.size());
    std::vector<std::vector<float>> one, two;
    std::size_t differing = 0, compared = 0;
    {
        Session session(o.artifact, 1, block, block, context);
        one = score(session, ids.prompt, block);
    }
    {
        Session session(o.artifact, 2, block, block, context);
        // The replicated values must stay bit-identical on the two ranks.
        DumpTap tap({}, true);
        two       = score(session, ids.prompt, block, &tap);
        differing = tap.differing();
        compared  = tap.compared();
    }
    const auto [kl_mean, kl_max] = kl_columns(one, two);
    std::printf("tp 2 against tp 1: %zu columns, KL mean %.3e (bound %.3e), max %.3e (bound "
                "%.3e); rank parity %zu points, %zu differing\n",
                one.size(), kl_mean, o.kl_mean, kl_max, o.kl_max, compared, differing);
    return kl_mean <= o.kl_mean && kl_max <= o.kl_max && differing == 0 && compared > 0 ? 0 : 1;
}

int run_blocks(const Options& o) {
    const Ids ids       = read_ids(o.ids);
    const auto length   = static_cast<std::int32_t>(ids.prompt.size());
    std::int32_t widest = 1;
    const auto widths   = split_list(o.block);
    for (const auto& w : widths) { widest = std::max(widest, std::stoi(w)); }
    widest = std::min(widest, length);
    Session session(o.artifact, o.tp, widest, widest, static_cast<std::uint32_t>(length) + 1,
                    o.lanes);
    const auto tokenwise = score(session, ids.prompt, 1);
    std::size_t failures = 0;
    for (const auto& w : widths) {
        const auto block  = std::min(std::stoi(w), length);
        const auto blocks = score(session, ids.prompt, block);
        const auto differ = differing_columns(tokenwise, blocks, "blocks of " + w);
        failures += differ;
        std::printf("blocks of %d against token by token: %zu columns, %zu differing\n", block,
                    tokenwise.size(), differ);
    }
    if (o.lanes > 1) {
        // B sequences: lane b decodes the ids rotated by b; alone (rows of one call each), then
        // together (one call of B rows per position).
        const std::uint32_t B = o.lanes;
        std::vector<std::vector<std::int32_t>> seqs(B);
        for (std::uint32_t b = 0; b < B; ++b) {
            seqs[b] = ids.prompt;
            std::rotate(seqs[b].begin(), seqs[b].begin() + std::ptrdiff_t(b % ids.prompt.size()),
                        seqs[b].end());
        }
        std::vector<std::vector<std::vector<float>>> alone(B), together(B);
        std::vector<std::uint32_t> lanes(B);
        std::iota(lanes.begin(), lanes.end(), 0U);
        for (std::uint32_t b = 0; b < B; ++b) {
            session.reset(b);
            for (std::int32_t t = 0; t < length; ++t) {
                session.step_rows({seqs[b][std::size_t(t)]}, {b});
                alone[b].push_back(session.logits_host().front());
            }
        }
        for (std::uint32_t b = 0; b < B; ++b) { session.reset(b); }
        for (std::int32_t t = 0; t < length; ++t) {
            std::vector<std::int32_t> column;
            for (std::uint32_t b = 0; b < B; ++b) { column.push_back(seqs[b][std::size_t(t)]); }
            session.step_rows(column, lanes);
            auto rows = session.logits_host();
            for (std::uint32_t b = 0; b < B; ++b) { together[b].push_back(std::move(rows[b])); }
        }
        for (std::uint32_t b = 0; b < B; ++b) {
            const auto differ = differing_columns(
                alone[b], together[b], "row " + std::to_string(b) + " of " + std::to_string(B));
            failures += differ;
            std::printf("row %u of %u rows against alone: %d columns, %zu differing\n", b, B,
                        length, differ);
        }
        // Lane 0 alone as rows of one call against the one-row decode of score().
        const auto differ = differing_columns(tokenwise, alone[0], "lane 0 rows");
        failures += differ;
        std::printf("one-row calls against token by token: %zu differing\n", differ);
    }
    return failures == 0 ? 0 : 1;
}

int run_chunks(const Options& o) {
    constexpr std::int32_t kWhole = 512, kLogits = 64;
    const Ids ids = read_ids(o.ids);
    std::vector<std::int32_t> prompt;
    while (prompt.size() < std::size_t(o.length)) {
        // Each copy starts one token later: no stretch of the prompt repeats another at the same
        // distance.
        const auto shift = std::ptrdiff_t(prompt.size() / ids.prompt.size() % ids.prompt.size());
        prompt.insert(prompt.end(), ids.prompt.begin() + shift, ids.prompt.end());
    }
    prompt.resize(std::size_t(o.length));
    std::int32_t widest = kWhole;
    const auto widths   = split_list(o.block);
    const auto chunk_of = [](const std::string& w) {
        const auto slash = w.find('/');
        return slash == std::string::npos ? 0 : std::stoi(w.substr(slash + 1));
    };
    for (const auto& w : widths) { widest = std::max({widest, std::stoi(w), chunk_of(w)}); }
    Session session(o.artifact, o.tp, widest, kLogits, std::uint32_t(o.length));

    struct Read {
        std::vector<std::vector<float>> logits;
        std::vector<std::vector<std::byte>> state;
    };

    // In calls of `width`; with `chunk`, as pieces of the calls of so many.
    const auto read = [&](std::int32_t width, std::int32_t chunk = 0) {
        session.reset();
        for (std::size_t first = 0; first < prompt.size(); first += std::size_t(width)) {
            const std::vector<std::int32_t> call(
                prompt.begin() + std::ptrdiff_t(first),
                prompt.begin() +
                    std::ptrdiff_t(std::min(prompt.size(), first + std::size_t(width))));
            // Up to 16 columns an Op may take another route than a wide call's.
            if (call.size() <= 16) {
                throw std::invalid_argument("chunks: a call of up to 16 tokens ends the prompt");
            }
            const std::size_t route =
                chunk == 0
                    ? 0
                    : std::min(std::size_t(chunk),
                               prompt.size() - first / std::size_t(chunk) * std::size_t(chunk));
            session.step(call, std::min(kLogits, std::int32_t(call.size())), nullptr, 0,
                         std::uint32_t(route));
        }
        Read out{session.logits_host(), {}};
        for (int r = 0; r < o.tp; ++r) { out.state.push_back(session.state_host(r)); }
        return out;
    };
    const Read usual     = read(kWhole);
    std::size_t failures = 0;
    for (const auto& w : widths) {
        const std::int32_t chunk = chunk_of(w);
        const Read wide          = read(std::stoi(w), chunk);
        std::optional<Read> chunks;
        if (chunk != 0) { chunks = read(chunk); }
        const Read& whole  = chunks ? *chunks : usual;
        const auto columns = std::min(whole.logits.size(), wide.logits.size());
        const auto last    = [&](const Read& from) {
            return std::vector<std::vector<float>>(from.logits.end() - std::ptrdiff_t(columns),
                                                      from.logits.end());
        };
        const auto logits = differing_columns(last(whole), last(wide), "calls of " + w);
        std::size_t state = 0;
        for (std::size_t r = 0; r < wide.state.size(); ++r) {
            for (std::size_t i = 0; i < wide.state[r].size(); ++i) {
                state += wide.state[r][i] != whole.state[r][i] ? 1U : 0U;
            }
        }
        failures += logits + state;
        std::printf("calls of %s against calls of %d: %zu of the last %zu logit columns and %zu "
                    "bytes of state differ\n",
                    w.c_str(), chunk == 0 ? kWhole : chunk, logits, columns, state);
    }
    return failures == 0 ? 0 : 1;
}

int run_lora(const Options& o) {
    constexpr std::array kOperands{"attention_input", "attention_output", "ffn_input", "ffn_down"};
    if (lora_options.path.empty()) { throw std::invalid_argument("lora needs --lora"); }
    const Ids ids       = read_ids(o.ids);
    const auto length   = static_cast<std::int32_t>(ids.prompt.size());
    std::int32_t widest = 1;
    const auto widths   = split_list(o.block);
    for (const auto& w : widths) { widest = std::max(widest, std::stoi(w)); }
    widest = std::min(widest, length);
    // The logits of every column, per width.
    const auto read = [&] {
        Session session(o.artifact, o.tp, widest, widest, static_cast<std::uint32_t>(length));
        std::vector<std::vector<std::vector<float>>> out;
        for (const auto& w : widths) {
            out.push_back(score(session, ids.prompt, std::min(std::stoi(w), length)));
        }
        return out;
    };
    const LoraOptions adapter = std::exchange(lora_options, {});
    const auto base           = read();
    lora_options              = adapter;
    std::size_t failures      = 0;
    for (std::size_t g = 0; g < kOperands.size(); ++g) {
        lora_operand       = g;
        const auto adapted = read();
        for (std::size_t w = 0; w < widths.size(); ++w) {
            std::size_t same = 0;
            for (std::size_t t = 0; t < base[w].size(); ++t) {
                same += adapted[w][t] == base[w][t] ? 1U : 0U;
            }
            failures += same;
            std::printf("adapter of %s alone, blocks of %s: %zu columns, %zu as without it\n",
                        kOperands[g], widths[w].c_str(), base[w].size(), same);
        }
    }
    return failures == 0 ? 0 : 1;
}

} // namespace

int main(int argc, char** argv) {
    try {
        Options o;
        for (int i = 1; i < argc; ++i) {
            const std::string arg(argv[i]);
            auto next = [&]() -> std::string {
                if (i + 1 >= argc) { throw std::invalid_argument(arg + " needs a value"); }
                return argv[++i];
            };
            if (arg == "--artifact") {
                o.artifact = next();
            } else if (arg == "--mode") {
                o.mode = next();
            } else if (arg == "--tp") {
                o.tp = std::stoi(next());
            } else if (arg == "--ids") {
                o.ids = next();
            } else if (arg == "--block") {
                o.block = next();
            } else if (arg == "--out") {
                o.out = next();
            } else if (arg == "--rows") {
                o.rows = next();
            } else if (arg == "--logit-rows") {
                o.logit_rows = next();
            } else if (arg == "--max-new") {
                o.max_new = std::stoi(next());
            } else if (arg == "--eos") {
                o.eos = std::stoi(next());
            } else if (arg == "--kl-mean") {
                o.kl_mean = std::stod(next());
            } else if (arg == "--kl-max") {
                o.kl_max = std::stod(next());
            } else if (arg == "--graph") {
                o.graph = true;
            } else if (arg == "--graph-check") {
                o.graph       = true;
                o.graph_check = true;
            } else if (arg == "--lanes") {
                o.lanes = static_cast<std::uint32_t>(std::stoul(next()));
            } else if (arg == "--length") {
                o.length = std::stoi(next());
            } else if (arg == "--context") {
                o.context = static_cast<std::uint32_t>(std::stoul(next()));
            } else if (arg == "--embedding-host") {
                embedding_host = true;
            } else if (arg == "--kv") {
                const std::string kv = next();
                if (kv != "bf16" && kv != "k8v4") {
                    throw std::invalid_argument("--kv takes bf16 or k8v4");
                }
                kv_storage = kv == "k8v4" ? gl::kKvStateK8v4 : KvCacheStorage::BFloat16;
            } else if (arg == "--lora") {
                lora_options.path = next();
            } else if (arg == "--lora-scale") {
                lora_options.scale = std::stof(next());
            } else {
                std::cerr << "usage: --artifact PATH --ids FILE [--mode score|generate|tp-parity|"
                             "blocks|chunks|lora] [--tp 1|2] [--block N[,N...]] [--lanes B] "
                             "[--length N] [--out PATH] "
                             "[--rows SPEC] [--logit-rows SPEC] [--max-new N] [--eos ID] "
                             "[--context N] [--kl-mean X --kl-max X] [--graph [--graph-check]] "
                             "[--embedding-host] [--kv bf16|k8v4] [--lora FILE [--lora-scale S]]\n";
                return 2;
            }
        }
        if (o.artifact.empty() || o.ids.empty()) {
            std::cout << "SKIP: supply --artifact and --ids\n";
            return 77;
        }
        int devices      = 0;
        const int needed = o.mode == "tp-parity" ? 2 : o.tp;
        if (cudaGetDeviceCount(&devices) != cudaSuccess || devices < needed) {
            std::cout << "SKIP: needs " << needed << " CUDA devices\n";
            return 77;
        }
        int rc = 2;
        if (o.mode == "score") {
            if (o.out.empty()) { throw std::invalid_argument("score needs --out"); }
            rc = run_score(o);
        } else if (o.mode == "generate") {
            rc = run_generate(o);
        } else if (o.mode == "tp-parity") {
            rc = run_tp_parity(o);
        } else if (o.mode == "blocks") {
            rc = run_blocks(o);
        } else if (o.mode == "chunks") {
            rc = run_chunks(o);
        } else if (o.mode == "lora") {
            rc = run_lora(o);
        } else {
            throw std::invalid_argument("unknown mode " + o.mode);
        }
        std::cout << (rc == 0 ? "OK" : "FAIL") << " glimmer driver " << o.mode << '\n';
        return rc;
    } catch (const std::exception& error) {
        std::cerr << "FAIL: " << error.what() << '\n';
        return 1;
    }
}
