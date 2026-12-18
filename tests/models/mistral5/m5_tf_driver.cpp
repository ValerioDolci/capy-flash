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
// --serial runs the routed work on M (no R stream); --embedding-host keeps the token embedding in
// one mapped page-locked host copy; --taps-blocks B,B,... (score) also writes the intermediates
// of those blocks under taps/ (precision diagnostics, execution/m5_tfdump.h); --rows (score)
// limits logits and hidden to a reference dump's rows ("default" for long prompts).
// Ids: a whitespace-separated text file, or a JSON with prompt_ids (+ generated_ids when scoring)
// or ids (reference prompts). Exit 77 without the artifact or the CUDA devices.

#include "artifact/reader.h"
#include "core/arena.h"
#include "core/device.h"
#include "core/device_scope.h"
#include "core/layout.h"
#include "core/linear_attention_state.h"
#include "models/mistral5/execution/forward.h"
#include "models/mistral5/execution/m5_tfdump.h"
#include "models/mistral5/execution/parameters.h"
#include "models/mistral5/execution/tp.h"
#include "models/mistral5/load.h"
#include "models/mistral5/state/decoder_state.h"
#include "ninfer/ops/m5_head.h"
#include "ninfer/ops/linear.h"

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
    int repeat       = 1;         // two-stream: passes of the two streams
    bool deferred    = false;     // --deferred-taps: intermediates copied without synchronizing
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
    std::optional<DeviceKVPageReservation> reservation;
    std::vector<DeviceKVPageLease> pages;
    KVExecutionRowLease row;
    // Per-call I32 operands: ids [block], positions [block], table row [1], slot selectors [2].
    Tensor ids, positions, table_row, source_slot, destination_slot;
    Tensor x_final; // BF16 [H, block]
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
            (void)ops::enable_peer_access(execution_);
            events_.emplace(execution_);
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
            s.scratch_backing = DeviceBuffer(
                std::size_t(4) * (2 * T + 4) + 2 * std::size_t(config_.hidden_size) * T +
                4 * std::size_t(config_.vocab_size / options.tp) * T + 8 * 256);
            DeviceArena scratch(DeviceSpan{s.scratch_backing.p, s.scratch_backing.bytes});
            s.ids              = scratch.alloc(DType::I32, {T});
            s.positions        = scratch.alloc(DType::I32, {T});
            s.table_row        = scratch.alloc(DType::I32, {1});
            s.source_slot      = scratch.alloc(DType::I32, {1});
            s.destination_slot = scratch.alloc(DType::I32, {1});
            s.x_final          = scratch.alloc(DType::BF16, {dimension(config_.hidden_size), T});
            s.logits           = scratch.alloc(
                DType::FP32,
                {dimension(config_.vocab_size / static_cast<std::uint32_t>(options.tp)), T});
            const std::int32_t row = s.row.row_index();
            CUDA_CHECK(cudaMemcpy(s.table_row.data, &row, sizeof(row), cudaMemcpyHostToDevice));
            if (!options.serial) {
                CUDA_CHECK(cudaStreamCreateWithFlags(&s.routed, cudaStreamNonBlocking));
                CUDA_CHECK(cudaEventCreateWithFlags(&s.shortcut_ready, cudaEventDisableTiming));
                CUDA_CHECK(cudaEventCreateWithFlags(&s.routed_ready, cudaEventDisableTiming));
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
            }
        }
    }

    [[nodiscard]] const m5::TextConfig& config() const { return config_; }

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

    // Runs `ids` at positions [first, first + n) (n <= block) and returns their logits FP32
    // [n][V] (rank blocks concatenated).
    std::vector<std::vector<float>> step(const std::int32_t* ids, std::int32_t n,
                                         std::int32_t first, bool prefill) {
        const int tp = options_.tp;
        std::array<exec::ForwardRank<WorkspaceArena>, 2> ranks{};
        std::array<Tensor, 2> ids_t, x_t;
        std::vector<std::int32_t> positions(static_cast<std::size_t>(n));
        for (std::int32_t i = 0; i < n; ++i) { positions[static_cast<std::size_t>(i)] = first + i; }
        const std::int32_t source = slot_, destination = prefill ? 1 - slot_ : slot_;
        for (int r = 0; r < tp; ++r) {
            auto& s = ranks_[static_cast<std::size_t>(r)];
            const ScopedCurrentDevice device(r);
            CUDA_CHECK(
                cudaMemcpy(s.ids.data, ids, sizeof(std::int32_t) * n, cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMemcpy(s.positions.data, positions.data(), sizeof(std::int32_t) * n,
                                  cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMemcpy(s.source_slot.data, &source, 4, cudaMemcpyHostToDevice));
            CUDA_CHECK(
                cudaMemcpy(s.destination_slot.data, &destination, 4, cudaMemcpyHostToDevice));
            positions_view_[at(r)] = s.positions.slice(0, 0, n).view({n, 1});
            source_view_[at(r)]    = s.source_slot;
            dest_view_[at(r)]      = s.destination_slot;
            auto& rank             = ranks[at(r)];
            rank.config            = &rank_config_;
            rank.parameters        = &s.parameters;
            rank.work              = s.work.get();
            rank.routed_work       = s.routed_work.get();
            rank.stream            = execution_.dev[at(r)]->stream;
            if (s.routed != nullptr && !serial_) {
                rank.routed = exec::RoutedStream{s.routed, s.shortcut_ready, s.routed_ready};
            }
            rank.execution      = execution_.dev[at(r)]->execution_view();
            rank.device         = r;
            auto& c             = rank.columns;
            c.width             = n;
            c.batch             = 1;
            c.cache_positions   = &positions_view_[at(r)];
            c.table_rows        = &s.table_row;
            c.max_visible       = static_cast<std::uint32_t>(first + n);
            c.prefill           = prefill;
            c.source_slot       = source;
            c.destination_slot  = destination;
            c.source_slots      = &source_view_[at(r)];
            c.destination_slots = &dest_view_[at(r)];
            c.first_position    = first;
            rank.state.kv       = s.kv.get();
            rank.state.linear   = s.gdp.get();
            rank.state.taps     = r != 0      ? nullptr
                                  : deferred_ ? static_cast<exec::ForwardTaps*>(deferred_.get())
                                              : dump_.get();
            ids_t[at(r)]        = s.ids.slice(0, 0, n);
            x_t[at(r)]          = s.x_final.slice(1, 0, n);
        }
        exec::ForwardCollectives collectives;
        if (tp == 2) { collectives = {&execution_, &*events_}; }
        exec::Forward<WorkspaceArena> forward(config_, ranks, tp, collectives, 1, options_.block);
        forward.run(ids_t, x_t);
        slot_ = destination;
        const auto rows =
            static_cast<std::size_t>(config_.vocab_size / static_cast<std::uint32_t>(tp));
        std::vector<std::vector<float>> out(
            static_cast<std::size_t>(n), std::vector<float>(rows * static_cast<std::size_t>(tp)));
        std::vector<float> host(rows * static_cast<std::size_t>(n));
        for (int r = 0; r < tp; ++r) {
            auto& s = ranks_[static_cast<std::size_t>(r)];
            const ScopedCurrentDevice device(r);
            const Weight& head = s.parameters.text.output_head.weight;
            if (head.qtype != QType::BF16 || head.n != static_cast<std::int32_t>(rows) ||
                head.payload_bytes != std::uint64_t(2) * rows * std::uint64_t(head.k)) {
                throw std::runtime_error("the output head is not a contiguous BF16 [V/tp, H]");
            }
            Tensor logits(s.logits.data, DType::FP32, {head.n, n});
            ops::head_f32(head, x_t[at(r)], logits, execution_.dev[at(r)]->stream);
            CUDA_CHECK(cudaStreamSynchronize(execution_.dev[at(r)]->stream));
            CUDA_CHECK(cudaMemcpy(host.data(), s.logits.data, host.size() * sizeof(float),
                                  cudaMemcpyDeviceToHost));
            for (std::size_t c = 0; c < static_cast<std::size_t>(n); ++c) {
                std::copy_n(host.data() + c * rows, rows,
                            out[c].data() + static_cast<std::size_t>(r) * rows);
            }
        }
        if (deferred_) { deferred_->flush(execution_.dev[0]->stream); }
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
            s.work_backing = DeviceBuffer(m_bytes[at(r)] + (1U << 20));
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
    std::unique_ptr<exec::M5TfDump> dump_;
    std::unique_ptr<DeferredTaps> deferred_;
    bool serial_ = false;
    std::array<RankState, 2> ranks_;
    std::array<Tensor, 2> positions_view_, source_view_, dest_view_;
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
            } else if (arg == "--deferred-taps") {
                options.deferred = true;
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
                       "[--rows all|default|last:N] [--repeat N] [--deferred-taps]\n";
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
