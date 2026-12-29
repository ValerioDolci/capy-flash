// Mistral 5 Text forward driver below the Engine: loads an artifact at tp 1 or tp 2 (plan_load,
// materialize_model, Parameters per rank), sizes the forward's workspaces (M and R arenas) and the
// sequence's state (DSA pools, GDP state pool), and drives models/mistral5/execution/forward.h.
//
// Modes:
//   score     teacher forcing over the given ids, prefilled in blocks of --block columns; writes a
//             tfdump/1 directory (--out, execution/m5_tfdump.h) with tokens, logits (FP32,
//             ops::head_f32), hidden/LBB after every block, hidden/final, route/ and topk/.
//   generate  prefill of the prompt in blocks, then greedy decoding one token at a time up to
//             --max-new tokens; prints the ids. With a reference greedy JSON (prompt_ids,
//             generated_ids, steps[].margin = top-1 - top-2) every step is compared:
//             a divergent step is listed with the reference's margin and decoding continues from
//             the reference's token; exit 1 if a divergence has a margin >= --margin (0.3).
//   two-stream the same ids scored in the serial order (routed work on M) and with the routed
//             stream R: every file of the two tfdump directories (--out/serial, --out/two-stream)
//             byte-identical (taps after every block, routes, selections, head input, logits).
//             --repeat N scores the two streams N times, each pass against the serial order (a
//             pass that differs keeps its directory, --out/two-stream-P): a race between the
//             streams shows in some passes only. --taps-blocks also writes those blocks'
//             intermediates in each pass; with --deferred-taps they are copied on the stream that
//             wrote them and written after the call, so that the taps do not serialize the streams.
//   pass      the same ids scored one block of --block columns per call and --chunks blocks per
//             call (Forward::run_pass), --repeat times, at tp 2 again with overlapped exchanges:
//             every file of the two directories (--out/chunks, --out/pass) byte-identical.
//   tail      a prompt of --block + 4100 columns (the ids, repeated) through
//             TextContext::prefill_chunk on a lent workspace, its two chunks one per call and as
//             one pass: the last column that the call leaves in the carried hidden columns, where
//             the Program's tail copy reads it (carried_last_column), byte-identical on every rank,
//             with carried columns wider and narrower than the last chunk. With --misplaced-tail,
//             for a library whose passes leave that column at the end of the carried columns: exit
//             0 only if the wider ones hold it there and nothing where the tail copy reads.
// --serial runs the routed work on M (no R stream); --embedding-host keeps the token embedding in
// one mapped page-locked host copy; --taps-blocks B,B,... (score) also writes the intermediates
// of those blocks under taps/ (precision diagnostics, execution/m5_tfdump.h); --rows (score)
// limits logits and hidden to a reference dump's rows ("default" for long prompts).
// Ids: a whitespace-separated text file, or a JSON with prompt_ids (+ generated_ids when scoring)
// or ids (reference prompts). Exit 77 without the artifact or the CUDA devices.

#include "core/settled_copy.h"
#include "artifact/reader.h"
#include "core/arena.h"
#include "core/device.h"
#include "core/device_scope.h"
#include "core/layout.h"
#include "core/linear_attention_state.h"
#include "models/mistral5/execution/forward.h"
#include "models/mistral5/execution/m5_tfdump.h"
#include "models/mistral5/execution/parameters.h"
#include "models/mistral5/execution/program_parameters.h"
#include "models/mistral5/execution/prompt_pass.h"
#include "models/mistral5/execution/text_context.h"
#include "models/mistral5/execution/tp.h"
#include "models/mistral5/load.h"
#include "models/mistral5/program/round_buffers.h"
#include "models/mistral5/state/decoder_state.h"
#include "ninfer/ops/m5_head.h"
#include "ninfer/ops/linear.h"
#include "ops/common/split_bf16_weight.h"

#include "artifact/schema.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <memory>
#include <optional>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

using namespace ninfer;
using namespace ninfer::models;
namespace m5   = ninfer::models::mistral5;
namespace exec = ninfer::models::mistral5::execution;

struct Options {
    std::filesystem::path artifact, ids, out, reference;
    std::string mode    = "score";
    int tp              = 1;
    int block           = 256;
    int max_new         = 64;
    double margin       = 0.3; // generate: divergences allowed below this reference margin
    bool serial         = false;
    bool embedding_host = false;
    std::vector<int> taps_blocks; // --taps-blocks: blocks whose intermediates are written
    std::string rows = "all";     // --rows: positions with logits and hidden in the dump
    int repeat       = 1;         // two-stream, pass: runs compared with the reference
    int chunks       = 1;         // --chunks: blocks one prefill call may run as a pass
    bool deferred    = false;     // --deferred-taps: intermediates copied without synchronizing
    bool misplaced   = false;     // --misplaced-tail: the tail of a pass is expected out of place
};

// --rows as a reference dump selects them: "all", "default" (the last 512 positions plus one every
// 64, at most 2048) or "last:N".
std::vector<bool> parse_rows(const std::string& spec, std::size_t tokens) {
    std::vector<bool> out(tokens, spec == "all");
    if (spec == "all") { return out; }
    std::size_t last = 0;
    if (spec == "default") {
        last = 512;
        for (std::size_t p = 0; p < tokens; p += 64) { out[p] = true; }
    } else if (spec.rfind("last:", 0) == 0) {
        last = std::stoul(spec.substr(5));
    } else {
        throw std::invalid_argument("--rows: all, default or last:N");
    }
    for (std::size_t p = tokens > last ? tokens - last : 0; p < tokens; ++p) { out[p] = true; }
    if (spec == "default") { // at most 2048 rows: the last ones
        std::size_t kept = 0;
        for (std::size_t p = tokens; p-- > 0;) {
            if (out[p] && ++kept > 2048) { out[p] = false; }
        }
    }
    return out;
}

struct Ids {
    std::vector<std::int32_t> prompt, continuation;
};

Ids read_ids(const std::filesystem::path& path) {
    std::ifstream in(path);
    if (!in) { throw std::runtime_error("cannot read " + path.string()); }
    Ids out;
    if (path.extension() == ".json") {
        const auto json = artifact::Json::parse(in);
        // A greedy reference (prompt_ids, generated_ids) or a prompt (ids).
        out.prompt = json.at(json.contains("prompt_ids") ? "prompt_ids" : "ids")
                         .get<std::vector<std::int32_t>>();
        if (json.contains("generated_ids")) {
            out.continuation = json.at("generated_ids").get<std::vector<std::int32_t>>();
        }
        return out;
    }
    std::int64_t value = 0;
    while (in >> value) { out.prompt.push_back(static_cast<std::int32_t>(value)); }
    return out;
}

} // namespace

namespace {

// Rank 0's intermediates copied on the stream that wrote them into device snapshots and written
// after the call, so that the taps do not synchronize the streams between the copies; the other
// taps go to the dump as they come.
class DeferredTaps final : public exec::ForwardTaps {
public:
    DeferredTaps(exec::M5TfDump& dump, std::size_t bytes)
        : dump_(dump), backing_(bytes), arena_(DeviceSpan{backing_.p, backing_.bytes}) {}

    [[nodiscard]] bool wants(std::int32_t block) const override { return dump_.wants(block); }

    void hidden(std::int32_t block, const Tensor& streams, std::int32_t first_position,
                cudaStream_t stream) override {
        dump_.hidden(block, streams, first_position, stream);
    }

    void route(std::int32_t block, const Tensor& ids, const Tensor& weights,
               std::int32_t first_position, cudaStream_t stream) override {
        dump_.route(block, ids, weights, first_position, stream);
    }

    void topk(std::int32_t block, const Tensor& selected, const Tensor& counts,
              std::int32_t first_position, cudaStream_t stream) override {
        dump_.topk(block, selected, counts, first_position, stream);
    }

    void final_hidden(const Tensor& x, std::int32_t first_position, cudaStream_t stream) override {
        dump_.final_hidden(x, first_position, stream);
    }

    [[nodiscard]] bool wants_intermediates(std::int32_t block) const override {
        return dump_.wants_intermediates(block);
    }

    void intermediate(std::int32_t block, const char* name, int rank, const Tensor& tensor,
                      std::int32_t columns, std::int32_t first_position,
                      cudaStream_t stream) override {
        if (rank != 0) { return; }
        Tensor copy = tensor;
        copy.data   = arena_.alloc_bytes(tensor.bytes()).data;
        CUDA_CHECK(cudaMemcpyAsync(copy.data, tensor.data, tensor.bytes(), cudaMemcpyDeviceToDevice,
                                   stream));
        pending_.push_back({block, name, copy, columns, first_position});
    }

    // After the call, its streams idle.
    void flush(cudaStream_t stream) {
        for (const Pending& p : pending_) {
            dump_.intermediate(p.block, p.name.c_str(), 0, p.copy, p.columns, p.first_position,
                               stream);
        }
        pending_.clear();
        arena_.reset();
    }

private:
    struct Pending {
        std::int32_t block;
        std::string name;
        Tensor copy;
        std::int32_t columns, first_position;
    };

    exec::M5TfDump& dump_;
    DeviceBuffer backing_;
    DeviceArena arena_;
    std::vector<Pending> pending_;
};

// The stored experts, all on the device, behind the interface of a backend that lends a prompt
// workspace: a chunk wider than `base` columns runs on `spans`, up to `chunks` chunks in one pass.
class LendingExperts final : public exec::M5RoutedExperts {
public:
    LendingExperts(const exec::Parameters& parameters, std::int32_t base,
                   const exec::PassWidths& widths, std::array<DeviceSpan, 2> spans)
        : base_(base), widths_(widths), spans_(spans) {
        for (const auto& block : parameters.text.blocks) {
            if (!block.moe) { continue; }
            const auto layer = static_cast<std::size_t>(block.moe->moe_layer);
            banks_.resize(std::max(banks_.size(), layer + 1));
            banks_[layer] = &block.moe->bank;
        }
        unused_.resize(banks_.size());
    }

    void run(std::int32_t layer, const exec::M5ExpertBank&, const Tensor& x, const Tensor& ids,
             const Tensor& weights, Tensor& partial, WorkspaceArena& work,
             cudaStream_t stream) override {
        const auto& stored = *banks_.at(static_cast<std::size_t>(layer));
        const ops::MoeBankRelu2 bank{stored.up, stored.down, stored.first_expert,
                                     stored.down_layout};
        ops::moe_bank_relu2(x, ids, weights, bank, ops::MoeBankOutput::Store, partial, work,
                            stream);
    }

    [[nodiscard]] bool graph_capturable() const noexcept override { return false; }

    [[nodiscard]] exec::PassWidths prompt_pass_widths() const noexcept override { return widths_; }

    [[nodiscard]] std::int32_t prompt_arena_columns() const noexcept override { return base_; }

    [[nodiscard]] std::array<DeviceSpan, 2>
    prompt_workspace(std::span<const cudaStream_t>) override {
        return spans_;
    }

    // What ForwardState::expert_banks indexes by layer; run() reads the stored banks instead.
    [[nodiscard]] std::span<const exec::M5ExpertBank> banks() const { return unused_; }

private:
    std::int32_t base_;
    exec::PassWidths widths_;
    std::array<DeviceSpan, 2> spans_;
    std::vector<const exec::RoutedBankParameters*> banks_;
    std::vector<exec::M5ExpertBank> unused_;
};

// One rank's sequence state, workspaces and streams.
struct RankState {
    int device = 0;
    exec::Parameters parameters;
    DeviceBuffer kv_backing, gdp_backing, work_backing, routed_backing, scratch_backing;
    std::unique_ptr<m5::DecoderState> kv;
    std::unique_ptr<LinearAttentionStatePool> gdp;
    std::unique_ptr<DeviceArena> work, routed_work;
    cudaStream_t routed        = nullptr;
    cudaEvent_t shortcut_ready = nullptr, routed_ready = nullptr;
    std::array<cudaEvent_t, exec::kPassOverlapChunks> pass_ready{};
    std::optional<DeviceKVPageReservation> reservation;
    std::vector<DeviceKVPageLease> pages;
    KVExecutionRowLease row;
    // Per-call I32 operands: ids and positions [block x chunks], table row [1], slot selectors
    // [chunks] each.
    Tensor ids, positions, table_row, source_slot, destination_slot;
    Tensor x_final; // BF16 [H, block x chunks]
    Tensor logits;  // FP32 [V/tp, block]
};

class Session {
public:
    Session(const Options& options, std::uint32_t capacity)
        : options_(options), execution_(device_ids(options.tp)) {
        artifact::Reader reader(options.artifact);
        LoadOptions load;
        load.tp             = options.tp;
        load.embedding_host = options.embedding_host;
        model_              = m5::materialize_model(m5::plan_load(reader, load), execution_);
        config_             = model_->config().text;
        rank_config_        = options.tp == 2 ? exec::shard_text_config(config_, 2) : config_;
        if (options.tp == 2) {
            execution_.peer_access = ops::enable_peer_access(execution_);
            events_.emplace(execution_);
            if (options.chunks > 1) {
                const auto columns = static_cast<std::size_t>(options.block);
                ops::HostExchange::Capacity pinned;
                pinned.call_bytes = columns * std::max(2 * std::size_t(config_.hidden_size),
                                                       4 * std::size_t(config_.expert_latent));
                pinned.lane_bytes.fill(pinned.call_bytes);
                exchange_.emplace(execution_, pinned);
            }
        }
        if (!options.out.empty()) {
            dump_ = std::make_unique<exec::M5TfDump>(options.out,
                                                     std::vector<bool>(config_.num_blocks(), true));
            std::vector<bool> taps(config_.num_blocks(), false);
            for (const int b : options.taps_blocks) {
                if (b < 0 || static_cast<std::size_t>(b) >= taps.size()) {
                    throw std::invalid_argument("--taps-blocks: no block " + std::to_string(b));
                }
                taps[static_cast<std::size_t>(b)] = true;
            }
            dump_->set_intermediates(std::move(taps));
        }
        const std::int32_t T = options.block;
        for (int r = 0; r < options.tp; ++r) {
            const ScopedCurrentDevice device(r);
            auto& s      = ranks_[static_cast<std::size_t>(r)];
            s.device     = r;
            s.parameters = exec::make_parameters(*model_, r);
            // DSA pools: one sequence of `capacity` tokens, table row 0.
            LayoutBuilder kv_builder;
            const auto kv_layout = m5::plan_decoder_state(
                kv_builder, m5::decoder_state_spec(config_, capacity, 1, false));
            s.kv_backing = DeviceBuffer(kv_builder.finish(256));
            s.kv         = std::make_unique<m5::DecoderState>(
                DeviceSpan{s.kv_backing.p, s.kv_backing.bytes}, kv_layout);
            auto& pool       = s.kv->text_kv;
            const auto pages = kv_pages_for_tokens(capacity);
            s.reservation    = pool.page_pool().reserve(pages);
            if (!s.reservation) { throw std::runtime_error("KV pool reservation failed"); }
            s.pages.reserve(pages); // materialize allocates nothing
            pool.page_pool().materialize(*s.reservation, pages, s.pages);
            s.row = pool.execution_tables().acquire(0);
            pool.execution_tables().publish(s.row.handle(), 0, s.pages,
                                            execution_.dev[at(r)]->stream);
            // GDP state: two slots, alternated by the prefill chunks.
            LayoutBuilder gdp_builder;
            const auto gdp_layout =
                plan_linear_attention_state_pool(gdp_builder, m5::gdp_state_spec(rank_config_, 2));
            s.gdp_backing = DeviceBuffer(gdp_builder.finish(256));
            s.gdp         = std::make_unique<LinearAttentionStatePool>(
                DeviceSpan{s.gdp_backing.p, s.gdp_backing.bytes}, gdp_layout);
            s.gdp->zero_all(execution_.dev[at(r)]->stream);
            // Small persistent operands.
            const std::int32_t P = options.chunks;
            const std::int32_t L = options.mode == "tail" ? 1 : T; // tail computes no logits
            s.scratch_backing =
                DeviceBuffer(std::size_t(4) * (2 * T * P + 2 * P + 2) +
                             2 * std::size_t(config_.hidden_size) * T * P +
                             4 * std::size_t(config_.vocab_size / options.tp) * L + 8 * 256);
            DeviceArena scratch(DeviceSpan{s.scratch_backing.p, s.scratch_backing.bytes});
            s.ids              = scratch.alloc(DType::I32, {T * P});
            s.positions        = scratch.alloc(DType::I32, {T * P});
            s.table_row        = scratch.alloc(DType::I32, {1});
            s.source_slot      = scratch.alloc(DType::I32, {P});
            s.destination_slot = scratch.alloc(DType::I32, {P});
            s.x_final = scratch.alloc(DType::BF16, {dimension(config_.hidden_size), T * P});
            s.logits  = scratch.alloc(
                DType::FP32,
                {dimension(config_.vocab_size / static_cast<std::uint32_t>(options.tp)), L});
            const std::int32_t row = s.row.row_index();
            CUDA_CHECK(ninfer::try_copy_to_device(s.table_row.data, &row, sizeof(row)));
            if (!options.serial) {
                CUDA_CHECK(cudaStreamCreateWithFlags(&s.routed, cudaStreamNonBlocking));
                CUDA_CHECK(cudaEventCreateWithFlags(&s.shortcut_ready, cudaEventDisableTiming));
                CUDA_CHECK(cudaEventCreateWithFlags(&s.routed_ready, cudaEventDisableTiming));
                for (cudaEvent_t& ready : s.pass_ready) {
                    CUDA_CHECK(cudaEventCreateWithFlags(&ready, cudaEventDisableTiming));
                }
            }
        }
        plan_workspaces(capacity);
        for (int r = 0; r < options.tp; ++r) {
            CUDA_CHECK(cudaSetDevice(r));
            CUDA_CHECK(cudaDeviceSynchronize());
        }
    }

    ~Session() {
        for (int r = 0; r < options_.tp; ++r) {
            auto& s = ranks_[static_cast<std::size_t>(r)];
            const ScopedCurrentDevice device(r);
            if (s.routed != nullptr) {
                (void)cudaStreamDestroy(s.routed);
                (void)cudaEventDestroy(s.shortcut_ready);
                (void)cudaEventDestroy(s.routed_ready);
                for (const cudaEvent_t ready : s.pass_ready) { (void)cudaEventDestroy(ready); }
            }
        }
    }

    [[nodiscard]] const m5::TextConfig& config() const { return config_; }

    // tp 2 with --chunks: the collectives through a HostExchange, whose lanes the exchanges of a
    // pass overlap on, or as the driver's peer copies.
    [[nodiscard]] bool has_exchange() const { return exchange_.has_value(); }

    void use_exchange(bool on) { events_->attach_host_exchange(on ? &*exchange_ : nullptr); }

    [[nodiscard]] exec::M5TfDump* dump() const { return dump_.get(); }

    void set_dump(std::unique_ptr<exec::M5TfDump> dump) {
        deferred_.reset();
        dump_ = std::move(dump);
        if (dump_ && options_.deferred) {
            deferred_ = std::make_unique<DeferredTaps>(*dump_, std::size_t(256) << 20);
        }
    }

    // Without R: the routed work on M, in the serial order.
    void set_serial(bool serial) { serial_ = serial; }

    // A new sequence: zero GDP state, slot 0 (the KV pages are rewritten by the appends).
    void reset() {
        for (int r = 0; r < options_.tp; ++r) {
            const ScopedCurrentDevice device(r);
            ranks_[at(r)].gdp->zero_all(execution_.dev[at(r)]->stream);
            CUDA_CHECK(cudaStreamSynchronize(execution_.dev[at(r)]->stream));
        }
        slot_ = 0;
    }

    // Runs `ids` at positions [first, first + n) and returns their logits FP32 [n][V] (rank blocks
    // concatenated). Prefill: n <= block x chunks, more than a block as one pass of blocks.
    std::vector<std::vector<float>> step(const std::int32_t* ids, std::int32_t n,
                                         std::int32_t first, bool prefill) {
        const int tp             = options_.tp;
        const std::int32_t block = options_.block;
        const std::int32_t count = (n + block - 1) / block;
        if (count < 1 || count > options_.chunks || (count > 1 && !prefill)) {
            throw std::invalid_argument("a step's columns do not fit its operands");
        }
        std::array<exec::ForwardRank<WorkspaceArena>, 2> ranks{};
        std::vector<exec::PassChunk> pass(static_cast<std::size_t>(count));
        views_.assign(static_cast<std::size_t>(count), {});
        std::vector<std::int32_t> positions(static_cast<std::size_t>(n));
        for (std::int32_t i = 0; i < n; ++i) { positions[static_cast<std::size_t>(i)] = first + i; }
        const std::int32_t destination = prefill ? 1 - slot_ : slot_;
        // The first chunk advances the state from its slot into the other one, the later ones
        // advance that one in place.
        std::vector<std::int32_t> sources(static_cast<std::size_t>(count), destination);
        sources[0] = slot_;
        const std::vector<std::int32_t> destinations(static_cast<std::size_t>(count), destination);
        for (int r = 0; r < tp; ++r) {
            auto& s = ranks_[static_cast<std::size_t>(r)];
            const ScopedCurrentDevice device(r);
            CUDA_CHECK(ninfer::try_copy_to_device(s.ids.data, ids, sizeof(std::int32_t) * n));
            CUDA_CHECK(ninfer::try_copy_to_device(s.positions.data, positions.data(),
                                                  sizeof(std::int32_t) * n));
            CUDA_CHECK(ninfer::try_copy_to_device(s.source_slot.data, sources.data(),
                                                  sizeof(std::int32_t) * sources.size()));
            CUDA_CHECK(ninfer::try_copy_to_device(s.destination_slot.data, destinations.data(),
                                                  sizeof(std::int32_t) * destinations.size()));
            for (std::int32_t i = 0; i < count; ++i) {
                const std::int32_t begin = i * block;
                const std::int32_t width = std::min(block, n - begin);
                auto& chunk              = pass[static_cast<std::size_t>(i)];
                auto& view               = views_[static_cast<std::size_t>(i)][at(r)];
                view                     = {s.positions.slice(0, begin, width).view({width, 1}),
                                            s.source_slot.slice(0, i, 1), s.destination_slot.slice(0, i, 1)};
                auto& c                  = chunk.columns[at(r)];
                c.width                  = width;
                c.batch                  = 1;
                c.cache_positions        = &view[0];
                c.table_rows             = &s.table_row;
                c.max_visible            = static_cast<std::uint32_t>(first + begin + width);
                c.prefill                = prefill;
                c.source_slot            = sources[static_cast<std::size_t>(i)];
                c.destination_slot       = destination;
                c.source_slots           = &view[1];
                c.destination_slots      = &view[2];
                c.first_position         = first + begin;
                chunk.ids[at(r)]         = s.ids.slice(0, begin, width);
                chunk.x_final[at(r)]     = s.x_final.slice(1, begin, width);
            }
            auto& rank       = ranks[at(r)];
            rank.config      = &rank_config_;
            rank.parameters  = &s.parameters;
            rank.work        = s.work.get();
            rank.routed_work = s.routed_work.get();
            rank.stream      = execution_.dev[at(r)]->stream;
            if (s.routed != nullptr && !serial_) {
                rank.routed =
                    exec::RoutedStream{s.routed, s.shortcut_ready, s.routed_ready, s.pass_ready};
            }
            rank.execution    = execution_.dev[at(r)]->execution_view();
            rank.device       = r;
            rank.columns      = pass[0].columns[at(r)];
            rank.state.kv     = s.kv.get();
            rank.state.linear = s.gdp.get();
            rank.state.taps   = r != 0      ? nullptr
                                : deferred_ ? static_cast<exec::ForwardTaps*>(deferred_.get())
                                            : dump_.get();
        }
        exec::ForwardCollectives collectives;
        if (tp == 2) { collectives = {&execution_, &*events_}; }
        exec::Forward<WorkspaceArena> forward(config_, ranks, tp, collectives, 1, block);
        if (count == 1) {
            forward.run(pass[0].ids, pass[0].x_final);
        } else {
            forward.run_pass(pass);
        }
        slot_ = destination;
        const auto rows =
            static_cast<std::size_t>(config_.vocab_size / static_cast<std::uint32_t>(tp));
        std::vector<std::vector<float>> out(
            static_cast<std::size_t>(n), std::vector<float>(rows * static_cast<std::size_t>(tp)));
        for (std::int32_t i = 0; i < count; ++i) {
            const auto begin         = static_cast<std::size_t>(i * block);
            const std::int32_t width = pass[static_cast<std::size_t>(i)].columns[0].width;
            std::vector<float> host(rows * static_cast<std::size_t>(width));
            for (int r = 0; r < tp; ++r) {
                auto& s = ranks_[static_cast<std::size_t>(r)];
                const ScopedCurrentDevice device(r);
                const Weight& head = s.parameters.text.output_head.weight;
                if (head.qtype != QType::BF16_SPLIT12 ||
                    head.n != static_cast<std::int32_t>(rows)) {
                    throw std::runtime_error("the output head is not in split planes [V/tp, H]");
                }
                Tensor logits(s.logits.data, DType::FP32, {head.n, width});
                ops::head_f32(ops::detail::split_bf16_planes(head),
                              pass[static_cast<std::size_t>(i)].x_final[at(r)], logits,
                              execution_.dev[at(r)]->stream);
                CUDA_CHECK(cudaStreamSynchronize(execution_.dev[at(r)]->stream));
                CUDA_CHECK(cudaMemcpy(host.data(), s.logits.data, host.size() * sizeof(float),
                                      cudaMemcpyDeviceToHost));
                for (std::size_t c = 0; c < static_cast<std::size_t>(width); ++c) {
                    std::copy_n(host.data() + c * rows, rows,
                                out[begin + c].data() + static_cast<std::size_t>(r) * rows);
                }
            }
        }
        if (deferred_) { deferred_->flush(execution_.dev[0]->stream); }
        return out;
    }

    struct PromptTail {
        std::uint32_t last_chunk = 0; // columns of the last chunk
        // Per rank, BF16 [H]: the column the tail copy reads, and the last of the carried ones.
        std::vector<std::vector<std::uint16_t>> read, end;
    };

    // The prompt `ids` from position 0 through TextContext::prefill_chunk, `calls` of so many
    // columns, each a pass of chunks of up to `widths` columns, wider ones than `base` on a lent
    // workspace (the session's own, which the calls leave unused then). The carried hidden columns
    // are `base` wide and start as NaN.
    PromptTail prompt_tail(const std::vector<std::int32_t>& ids, std::int32_t base,
                           const exec::PassWidths& widths,
                           const std::vector<std::uint32_t>& calls) {
        reset();
        const int tp         = options_.tp;
        const std::int32_t H = dimension(config_.hidden_size);
        std::array<std::unique_ptr<exec::ProgramParameters>, 2> parameters;
        std::array<DeviceBuffer, 2> backing;
        std::array<Tensor, 2> carried;
        std::array<DeviceSpan, 2> lent{};
        exec::PromptWorkspacePlan plan{.base_chunk = base, .steps = {}};
        plan.steps.push_back({.columns = options_.block});
        for (int r = 0; r < tp; ++r) {
            const ScopedCurrentDevice device(r);
            auto& s             = ranks_[at(r)];
            parameters[at(r)]   = std::make_unique<exec::ProgramParameters>(*model_, r);
            carried[at(r)]      = Tensor(nullptr, DType::BF16, {H, base});
            backing[at(r)]      = DeviceBuffer(carried[at(r)].bytes());
            carried[at(r)].data = backing[at(r)].p;
            CUDA_CHECK(cudaMemset(backing[at(r)].p, 0xFF, backing[at(r)].bytes));
            CUDA_CHECK(cudaDeviceSynchronize());
            lent[at(r)] = DeviceSpan{s.work_backing.p, s.work_backing.bytes};
        }
        std::array<std::optional<LendingExperts>, 2> experts;
        std::array<exec::RankExperts, 2> rank_experts;
        for (int r = 0; r < tp; ++r) {
            experts[at(r)].emplace(*parameters[at(r)], base, widths, lent);
            rank_experts[at(r)] = {&*experts[at(r)], experts[at(r)]->banks(),
                                   r == 0 ? &plan : nullptr};
        }
        m5::RoundState io;
        io.text_kv_table_row = ranks_[0].table_row;
        std::optional<exec::TpExecution> peer;
        if (tp == 2) {
            auto& s = ranks_[1];
            peer.emplace(exec::TpExecution{.execution         = &execution_,
                                           .events            = &*events_,
                                           .parameters        = parameters[1].get(),
                                           .work              = s.work.get(),
                                           .linear_attention  = s.gdp.get(),
                                           .text_cache        = &s.kv->text_kv,
                                           .text_kv_table_row = s.table_row,
                                           .prefill_hidden    = carried[1],
                                           .decoder           = s.kv.get(),
                                           .experts           = &rank_experts[1]});
        }
        PromptTail out;
        const std::vector<int> prompt(ids.begin(), ids.end());
        std::uint32_t begin = 0;
        for (const std::uint32_t columns : calls) {
            auto& s = ranks_[0];
            exec::TextContext context(*execution_.dev[0], *parameters[0], *s.work,
                                      {s.kv->text_kv, s.row.row_index()}, *s.gdp, io, carried[0],
                                      static_cast<std::uint32_t>(options_.block), begin, {},
                                      s.kv.get(), peer ? &*peer : nullptr);
            context.set_experts(&rank_experts[0]);
            context.set_linear_state_slots(slot_, 1 - slot_);
            const auto result = context.prefill_chunk(prompt, begin, columns, false);
            if (result.processed_tokens != columns) {
                throw std::runtime_error("a call ran " + std::to_string(result.processed_tokens) +
                                         " columns of " + std::to_string(columns));
            }
            slot_ = 1 - slot_;
            begin += columns;
            out.last_chunk = result.last_chunk_tokens;
        }
        for (int r = 0; r < tp; ++r) {
            const ScopedCurrentDevice device(r);
            CUDA_CHECK(cudaDeviceSynchronize());
            const auto column = [&](std::int32_t index) {
                std::vector<std::uint16_t> host(static_cast<std::size_t>(H));
                const Tensor source = carried[at(r)].slice(1, index, 1);
                CUDA_CHECK(
                    cudaMemcpy(host.data(), source.data, source.bytes(), cudaMemcpyDeviceToHost));
                return host;
            };
            out.read.push_back(
                column(exec::carried_last_column(static_cast<std::int32_t>(out.last_chunk), base)));
            out.end.push_back(column(base - 1));
        }
        return out;
    }

private:
    static std::size_t at(int r) { return static_cast<std::size_t>(r); }

    static std::vector<int> device_ids(int tp) {
        int devices = 0;
        if (cudaGetDeviceCount(&devices) != cudaSuccess || devices < tp) {
            throw std::runtime_error("SKIP");
        }
        return tp == 2 ? std::vector<int>{0, 1} : std::vector<int>{0};
    }

    static std::int32_t dimension(std::uint64_t value) { return exec::dimension(value); }

    // The workspaces of the largest call (block columns, the whole capacity visible).
    void plan_workspaces(std::uint32_t capacity) {
        // The serial order (routed work on M) and the two streams, so that one session runs both.
        std::array<std::size_t, 2> m_bytes{}, r_bytes{};
        for (const bool serial : {true, false}) {
            if (!serial && options_.serial) { continue; }
            std::array<WorkspaceLayoutBuilder, 2> work, routed;
            std::array<exec::ForwardRank<WorkspaceLayoutBuilder>, 2> ranks{};
            for (int r = 0; r < options_.tp; ++r) {
                auto& rank       = ranks[at(r)];
                rank.config      = &rank_config_;
                rank.parameters  = &ranks_[at(r)].parameters;
                rank.work        = &work[at(r)];
                rank.routed_work = &routed[at(r)];
                if (!serial) { rank.routed = exec::RoutedStream{}; }
                rank.device              = r;
                rank.columns.width       = options_.block;
                rank.columns.batch       = 1;
                rank.columns.max_visible = capacity;
            }
            exec::Forward<WorkspaceLayoutBuilder> planning(config_, ranks, options_.tp, {}, 1,
                                                           options_.block);
            std::array<Tensor, 2> ids, x;
            planning.run(ids, x);
            for (int r = 0; r < options_.tp; ++r) {
                m_bytes[at(r)] = std::max(m_bytes[at(r)], work[at(r)].peak_bytes());
                r_bytes[at(r)] = std::max(r_bytes[at(r)], routed[at(r)].peak_bytes());
            }
        }
        for (int r = 0; r < options_.tp; ++r) {
            const ScopedCurrentDevice device(r);
            auto& s        = ranks_[at(r)];
            s.work_backing = DeviceBuffer(
                m_bytes[at(r)] + (1U << 20) +
                static_cast<std::size_t>(options_.chunks - 1) *
                    exec::prompt_pass_chunk_bytes(config_, options_.block, options_.tp) +
                // tail: the first chunk's ids, positions and x_final too (prefill_chunk).
                (options_.mode == "tail" ? (2 * std::size_t(config_.hidden_size) + 8) *
                                                   static_cast<std::size_t>(options_.block) +
                                               (1U << 20)
                                         : 0));
            s.work =
                std::make_unique<DeviceArena>(DeviceSpan{s.work_backing.p, s.work_backing.bytes});
            s.routed_backing = DeviceBuffer(r_bytes[at(r)] + (1U << 20));
            s.routed_work    = std::make_unique<DeviceArena>(
                DeviceSpan{s.routed_backing.p, s.routed_backing.bytes});
            std::printf("rank %d workspace: M %.1f MiB, R %.1f MiB\n", r,
                        double(m_bytes[at(r)]) / (1 << 20), double(r_bytes[at(r)]) / (1 << 20));
        }
    }

    Options options_;
    ExecutionContext execution_;
    std::unique_ptr<m5::Model> model_;
    m5::TextConfig config_, rank_config_;
    std::optional<ops::PeerEvents> events_;
    std::optional<ops::HostExchange> exchange_;
    std::unique_ptr<exec::M5TfDump> dump_;
    std::unique_ptr<DeferredTaps> deferred_;
    bool serial_ = false;
    std::array<RankState, 2> ranks_;
    // [chunk][rank]: the last step's positions, source and destination selectors.
    std::vector<std::array<std::array<Tensor, 3>, 2>> views_;
    std::int32_t slot_ = 0;
};

// Every file under `a` equals the file of the same name under `b`, byte for byte.
std::size_t compare_trees(const std::filesystem::path& a, const std::filesystem::path& b,
                          std::size_t& files) {
    std::vector<std::filesystem::path> differ;
    for (const auto& entry : std::filesystem::recursive_directory_iterator(a)) {
        if (!entry.is_regular_file() || entry.path().filename() == "meta.json") { continue; }
        const auto relative = std::filesystem::relative(entry.path(), a);
        std::ifstream x(entry.path(), std::ios::binary), y(b / relative, std::ios::binary);
        const std::string bx((std::istreambuf_iterator<char>(x)), {});
        const std::string by((std::istreambuf_iterator<char>(y)), {});
        ++files;
        if (!y || bx != by) { differ.push_back(relative); }
    }
    std::sort(differ.begin(), differ.end());
    for (std::size_t i = 0; i < differ.size() && i < 10; ++i) {
        std::printf("  differs: %s\n", differ[i].c_str());
    }
    return differ.size();
}

std::vector<std::int32_t> scored_tokens(const Options& options) {
    const Ids ids                    = read_ids(options.ids);
    std::vector<std::int32_t> tokens = ids.prompt;
    tokens.insert(tokens.end(), ids.continuation.begin(), ids.continuation.end());
    return tokens;
}

void score_into(Session& session, const std::vector<std::int32_t>& tokens, int block) {
    session.dump()->write_tokens(tokens);
    for (std::size_t first = 0; first < tokens.size(); first += static_cast<std::size_t>(block)) {
        const auto n = static_cast<std::int32_t>(
            std::min<std::size_t>(static_cast<std::size_t>(block), tokens.size() - first));
        const auto logits =
            session.step(tokens.data() + first, n, static_cast<std::int32_t>(first), true);
        for (std::int32_t c = 0; c < n; ++c) {
            session.dump()->write_logits(logits[static_cast<std::size_t>(c)],
                                         static_cast<std::int32_t>(first) + c);
        }
    }
    session.dump()->flush();
}

// The serial order (routed work on M) and the two streams over the same ids: every tap (S after
// each block, routes, selections, the head input) and every logit bit-identical.
int two_stream(const Options& options) {
    if (options.out.empty() || options.serial) {
        throw std::invalid_argument("two-stream needs --out and the routed stream");
    }
    const auto tokens = scored_tokens(options);
    Options quiet     = options;
    quiet.out.clear();
    Session session(quiet, static_cast<std::uint32_t>(tokens.size()));
    const std::vector<bool> every(session.config().num_blocks(), true);
    std::vector<bool> intermediates(session.config().num_blocks(), false);
    for (const int b : options.taps_blocks) {
        if (b >= 0 && static_cast<std::size_t>(b) < intermediates.size()) {
            intermediates[static_cast<std::size_t>(b)] = true;
        }
    }
    const auto pass_into = [&](bool serial, const std::filesystem::path& directory) {
        session.reset();
        session.set_serial(serial);
        auto dump = std::make_unique<exec::M5TfDump>(directory, every);
        dump->set_intermediates(intermediates);
        session.set_dump(std::move(dump));
        score_into(session, tokens, options.block);
        session.set_dump(nullptr);
    };
    pass_into(true, options.out / "serial");
    int failed = 0;
    for (int pass = 0; pass < options.repeat; ++pass) {
        const auto directory = options.out / (pass == 0 ? std::string("two-stream")
                                                        : "two-stream-" + std::to_string(pass));
        pass_into(false, directory);
        std::size_t files = 0;
        const auto differ = compare_trees(options.out / "serial", directory, files);
        std::printf("two streams against the serial order at tp %d, pass %d/%d: %zu files, %zu "
                    "differ\n",
                    options.tp, pass + 1, options.repeat, files, differ);
        if (differ != 0 || files == 0) {
            ++failed;
        } else if (pass > 0) {
            std::filesystem::remove_all(directory);
        }
    }
    std::printf("two streams against the serial order at tp %d: %d/%d passes differ\n", options.tp,
                failed, options.repeat);
    return failed == 0 ? 0 : 1;
}

// The same ids block by block and in passes of --chunks blocks (Forward::run_pass): every tap and
// every logit bit-identical; a pass continues the K/V and the GDP state of the one before it.
int pass(const Options& options) {
    if (options.out.empty() || options.chunks < 2) {
        throw std::invalid_argument("pass needs --out and --chunks 2 or more");
    }
    const auto tokens = scored_tokens(options);
    Options quiet     = options;
    quiet.out.clear();
    Session session(quiet, static_cast<std::uint32_t>(tokens.size()));
    const auto into = [&](int columns, const std::filesystem::path& directory) {
        session.reset();
        session.set_dump(std::make_unique<exec::M5TfDump>(
            directory, std::vector<bool>(session.config().num_blocks(), true)));
        score_into(session, tokens, columns);
        session.set_dump(nullptr);
    };
    into(options.block, options.out / "chunks");
    int failed = 0;
    for (const bool overlap : {false, true}) {
        if (overlap) {
            if (!session.has_exchange() ||
                static_cast<std::size_t>(options.chunks) > exec::kPassOverlapChunks) {
                break;
            }
            session.use_exchange(true);
        }
        for (int run = 0; run < options.repeat; ++run) {
            into(options.block * options.chunks, options.out / "pass");
            std::size_t files = 0;
            const auto differ = compare_trees(options.out / "chunks", options.out / "pass", files);
            std::printf("passes of %d blocks%s against single blocks at tp %d, run %d/%d: %zu "
                        "files, %zu differ\n",
                        options.chunks, overlap ? " with overlapped exchanges" : "", options.tp,
                        run + 1, options.repeat, files, differ);
            failed += differ != 0 || files == 0 ? 1 : 0;
        }
    }
    return failed == 0 ? 0 : 1;
}

// A prompt of two chunks (at most --block columns) in one pass and one per call: the carried hidden
// columns hold the same last column where the tail copy reads.
int tail(const Options& options) {
    constexpr std::int32_t kPrompt = 8330;
    constexpr std::array<std::int32_t, 2> kCarried{4224, 4096}; // around the last chunk's width
    if (options.chunks != 2 || options.block <= kCarried[0]) {
        throw std::invalid_argument("tail needs --chunks 2 and --block above 4224");
    }
    const auto ids = scored_tokens(options);
    if (ids.empty()) { throw std::invalid_argument("tail needs ids"); }
    std::vector<std::int32_t> prompt(static_cast<std::size_t>(kPrompt));
    for (std::size_t i = 0; i < prompt.size(); ++i) { prompt[i] = ids[i % ids.size()]; }
    Session session(options, static_cast<std::uint32_t>(prompt.size()));
    if (session.has_exchange()) { session.use_exchange(true); }
    // Whether every rank's column still holds the NaN the carried columns start with, or none does.
    const auto untouched = [](const std::vector<std::vector<std::uint16_t>>& ranks, bool every) {
        return std::all_of(ranks.begin(), ranks.end(), [&](const auto& column) {
            return every == std::all_of(column.begin(), column.end(),
                                        [](std::uint16_t x) { return x == 0xFFFF; });
        });
    };
    int failed = 0;
    for (const std::int32_t base : kCarried) {
        const exec::PassWidths pair{options.block, options.block};
        const auto planned =
            exec::next_pass({.widths = pair, .arena = base, .ranks = options.tp},
                            {.begin = 0, .end = kPrompt, .rewrite_frontiers = {}}, kPrompt);
        std::vector<std::uint32_t> one_by_one;
        for (const auto& chunk : planned) {
            one_by_one.push_back(static_cast<std::uint32_t>(chunk.columns));
        }
        const auto last   = static_cast<std::int32_t>(one_by_one.back());
        const auto pass   = session.prompt_tail(prompt, base, pair, {kPrompt});
        const auto chunks = session.prompt_tail(prompt, base, {kPrompt}, one_by_one);
        const bool shape  = planned.size() == 2 && (last < base) == (base == kCarried[0]) &&
                           chunks.last_chunk == one_by_one.back() &&
                           pass.last_chunk == one_by_one.back();
        const bool written   = untouched(chunks.read, false);
        const bool same      = chunks.read == pass.read;
        const bool misplaced = untouched(pass.read, true) && chunks.read == pass.end;
        const bool expected  = options.misplaced && base > last ? misplaced : same;
        std::printf(
            "last column of a %d + %d prompt at tp %d, %d carried columns, one pass against "
            "its chunks: %s%s\n",
            kPrompt - last, last, options.tp, base,
            !shape      ? "not the expected chunks"
            : !written  ? "not written"
            : same      ? "identical"
            : misplaced ? "left at the end by the pass, not where the tail copy reads"
                        : "different",
            shape && written && expected ? "" : " FAIL");
        failed += shape && written && expected ? 0 : 1;
    }
    return failed == 0 ? 0 : 1;
}

int score(const Options& options) {
    const Ids ids                    = read_ids(options.ids);
    std::vector<std::int32_t> tokens = ids.prompt;
    tokens.insert(tokens.end(), ids.continuation.begin(), ids.continuation.end());
    Session session(options, static_cast<std::uint32_t>(tokens.size()));
    if (session.dump() == nullptr) { throw std::invalid_argument("score needs --out"); }
    session.dump()->write_tokens(tokens);
    session.dump()->set_rows(parse_rows(options.rows, tokens.size()));
    for (std::size_t first = 0; first < tokens.size();
         first += static_cast<std::size_t>(options.block)) {
        const auto n = static_cast<std::int32_t>(
            std::min<std::size_t>(static_cast<std::size_t>(options.block), tokens.size() - first));
        const auto logits =
            session.step(tokens.data() + first, n, static_cast<std::int32_t>(first), true);
        for (std::int32_t c = 0; c < n; ++c) {
            session.dump()->write_logits(logits[static_cast<std::size_t>(c)],
                                         static_cast<std::int32_t>(first) + c);
        }
    }
    session.dump()->flush();
    session.dump()->write_meta("capy-m5int", options.artifact.filename().string(), "score",
                               options.ids.filename().string());
    std::printf("scored %zu tokens into %s\n", tokens.size(), session.dump()->directory().c_str());
    return 0;
}

int generate(const Options& options) {
    const Ids ids = read_ids(options.ids);
    std::vector<std::int32_t> reference;
    std::vector<double> margins;
    if (!options.reference.empty()) {
        std::ifstream in(options.reference);
        const auto json = artifact::Json::parse(in);
        reference       = json.at("generated_ids").get<std::vector<std::int32_t>>();
        if (json.contains("steps")) { // a reference greedy JSON: {id, logit, margin} per step
            for (const auto& step : json.at("steps")) {
                margins.push_back(step.at("margin").get<double>());
            }
        } else if (json.contains("margins")) {
            margins = json.at("margins").get<std::vector<double>>();
        }
    }
    const int steps     = reference.empty()
                              ? options.max_new
                              : std::min(options.max_new, static_cast<int>(reference.size()));
    const auto capacity = static_cast<std::uint32_t>(ids.prompt.size() + steps + 1);
    Session session(options, capacity);
    std::vector<float> last;
    for (std::size_t first = 0; first < ids.prompt.size();
         first += static_cast<std::size_t>(options.block)) {
        const auto n = static_cast<std::int32_t>(std::min<std::size_t>(
            static_cast<std::size_t>(options.block), ids.prompt.size() - first));
        last = session.step(ids.prompt.data() + first, n, static_cast<std::int32_t>(first), true)
                   .back();
    }

    // With a reference, a divergent step is listed and decoding continues from the reference's
    // token, so that every later step is compared on the same prefix.
    struct Divergence {
        int step;
        std::int32_t engine, reference;
        double reference_margin, engine_margin;
    };

    std::vector<Divergence> divergences;
    std::vector<std::int32_t> generated;
    auto position = static_cast<std::int32_t>(ids.prompt.size());
    for (int i = 0; i < steps; ++i) {
        const auto best =
            static_cast<std::int32_t>(std::max_element(last.begin(), last.end()) - last.begin());
        generated.push_back(best);
        std::int32_t next = best;
        if (!reference.empty() && best != reference[static_cast<std::size_t>(i)]) {
            next = reference[static_cast<std::size_t>(i)];
            divergences.push_back({i, best, next,
                                   static_cast<std::size_t>(i) < margins.size()
                                       ? margins[static_cast<std::size_t>(i)]
                                       : std::nan(""),
                                   static_cast<double>(last[static_cast<std::size_t>(best)]) -
                                       static_cast<double>(last[static_cast<std::size_t>(next)])});
        }
        if (i + 1 == steps) { break; }
        last = session.step(&next, 1, position++, false).front();
    }
    std::printf("generated:");
    for (const auto id : generated) { std::printf(" %d", id); }
    std::printf("\n");
    if (reference.empty()) { return 0; }
    std::size_t wide = 0;
    for (const auto& d : divergences) {
        const bool allowed = d.reference_margin < options.margin;
        wide += allowed ? 0 : 1;
        std::printf("divergence at step %d: engine %d, reference %d, reference margin %.4f, engine "
                    "margin %.4f%s\n",
                    d.step, d.engine, d.reference, d.reference_margin, d.engine_margin,
                    allowed ? "" : "  <-- margin >= limit");
    }
    std::printf("%s greedy over %d steps: %zu divergences, %zu at a reference margin >= %.2f%s\n",
                wide == 0 ? "PASS" : "FAIL", steps, divergences.size(), wide, options.margin,
                divergences.empty() ? " (identical)" : " (resynchronized on the reference)");
    return wide == 0 ? 0 : 1;
}

} // namespace

int main(int argc, char** argv) {
    try {
        Options options;
        for (int i = 1; i < argc; ++i) {
            const std::string arg(argv[i]);
            const auto value = [&]() -> std::string {
                if (i + 1 >= argc) { throw std::invalid_argument(arg + " needs a value"); }
                return argv[++i];
            };
            if (arg == "--artifact") {
                options.artifact = value();
            } else if (arg == "--ids") {
                options.ids = value();
            } else if (arg == "--out") {
                options.out = value();
            } else if (arg == "--reference") {
                options.reference = value();
            } else if (arg == "--mode") {
                options.mode = value();
            } else if (arg == "--tp") {
                options.tp = std::stoi(value());
            } else if (arg == "--block") {
                options.block = std::stoi(value());
            } else if (arg == "--margin") {
                options.margin = std::stod(value());
            } else if (arg == "--max-new") {
                options.max_new = std::stoi(value());
            } else if (arg == "--serial") {
                options.serial = true;
            } else if (arg == "--embedding-host") {
                options.embedding_host = true;
            } else if (arg == "--rows") {
                options.rows = value();
            } else if (arg == "--repeat") {
                options.repeat = std::max(1, std::stoi(value()));
            } else if (arg == "--chunks") {
                options.chunks = std::max(1, std::stoi(value()));
            } else if (arg == "--deferred-taps") {
                options.deferred = true;
            } else if (arg == "--misplaced-tail") {
                options.misplaced = true;
            } else if (arg == "--taps-blocks") {
                std::stringstream list(value());
                for (std::string item; std::getline(list, item, ',');) {
                    options.taps_blocks.push_back(std::stoi(item));
                }
            } else {
                std::cerr
                    << "usage: --artifact PATH --ids FILE [--mode score|generate] [--out DIR] "
                       "[--reference JSON] [--margin M] [--tp 1|2] [--block N] [--max-new N] "
                       "[--serial] [--embedding-host] [--taps-blocks B,B,...] "
                       "[--rows all|default|last:N] [--repeat N] [--deferred-taps] "
                       "[--misplaced-tail]\n";
                return 2;
            }
        }
        if (options.artifact.empty() || options.ids.empty()) {
            std::cout << "SKIP: supply --artifact and --ids\n";
            return 77;
        }
        if (options.mode == "score") { return score(options); }
        if (options.mode == "generate") { return generate(options); }
        if (options.mode == "two-stream") { return two_stream(options); }
        if (options.mode == "pass") { return pass(options); }
        if (options.mode == "tail") { return tail(options); }
        std::cerr << "unknown mode " << options.mode << '\n';
        return 2;
    } catch (const std::exception& error) {
        if (std::string(error.what()) == "SKIP") {
            std::cout << "SKIP: not enough CUDA devices\n";
            return 77;
        }
        std::cerr << "FAIL: " << error.what() << '\n';
        return 1;
    }
}
