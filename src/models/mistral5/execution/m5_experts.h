#pragma once

// Routed-expert backends of the Mistral 5 MoE block (adapted from
// src/models/qwen3_5/execution/qwen4_experts.h: the Qwen4Exp backends with the relu²
// experts of include/ninfer/ops/moe_relu2.h, mxfp4 weights and A16 activations; no GGUF banks).
//
// The block computes router, latent projections, norm and shared expert itself (steps R1-R3 of
// the two-stream block); a backend only produces the FP32 partial sum of the routed experts in the
// latent width (768),
//
//   partial[:,t] = sum_k weights[k,t] * expert_{ids[k,t]}(z[:,t])     (every k, every t)
//
// Backends:
//   * M5ResidentExperts - every routed expert of the GPU's partition resident in device memory.
//   * M5OffloadExperts (default) - per layer, inside the round's CUDA Graph: right after the
//     router the layer's routing and input go to the CPU through ops::host::HostMoeMailbox
//     (stream memory operations, no SM held); the GPU runs ops::moe_slots_relu2 over the experts
//     resident in a device slot cache (ExpertCache, slot table read in the kernel) while the CPU
//     computes the routed experts the table does not hold (ops::host::HostRelu2Executor); the CPU
//     partial is added in FP32. A prefill chunk hands all its columns over in one call per layer.
//     The cache policy runs on the host, overlapped with the round: the execution thread reads
//     each layer's routing from the mailbox's routing log while the GPU works, decides insertions
//     (LRU, optional decayed-frequency admission, insertion cap per layer per window) and issues
//     their copies on a separate stream as soon as the GPU has left the layer; a copied expert is
//     published at the first window that begins after its copy. The first device_layers layers
//     hold every expert in their slots for good: neither the CPU nor the policy has a part in them.
//   * M5MappedExperts - every expert read in place from its host-mapped bank over PCIe
//     (zero-copy, slot table = identity): the reference route, slow.
// An expert gives the same value wherever it runs up to the order of the FP32 sums (GPU Ops and
// CPU executor share the decode and the one BF16 rounding of h).
//
// Window protocol (Program, execution thread): every execution that runs the experts is one
// window: begin_window(stream, kind) before anything of it is enqueued, observe_window(stream)
// once it is enqueued (returns when the device is done or, for decode rounds, when every layer's
// routing has been observed: overlaps the policy and the fills with the GPU), end_window(stream)
// after the device completed it. Executions outside a window (CUDA Graph preparation at startup)
// are allowed only while no fill is in flight. Once the offload backend's host executor has failed
// (an exception on its service thread; its doorbells are then answered without a partial), the
// end_window of the window that saw it throws (the window is closed first) and so does every later
// begin_window: the execution fails instead of returning logits without the CPU experts.

#include "core/arena.h"
#include "ninfer/ops/peer_mailbox.h"
#include "core/expert_cache.h"
#include "models/mistral5/execution/m5_expert_stream.h"
#include "models/mistral5/execution/prompt_pass.h"
#include "core/tensor.h"
#include "core/weight_view.h"
#include "ninfer/ops/moe_relu2.h"
#include "ninfer/types.h"
#include "ops/host_moe/host_moe_mailbox.h"

#include <cuda_runtime.h>

#include <limits>
#include <stdexcept>

#include <array>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <functional>
#include <memory>
#include <span>
#include <string>
#include <vector>

namespace ninfer::models::mistral5::execution {

// Column groups of a wide prefill call. While the forward has one installed (around one
// rank's M5RoutedExperts::run(), on the execution thread), a backend that computes a wide call
// in column groups (the TP2 prefill streaming path) calls `ready(first, count)` after enqueuing
// the work that makes columns [first, first + count) of the partial final, in order, and
// advances `done`; columns it never reported ([done, T)) are final when run() returns. The groups
// are whole pieces of ops::moe_grouped_relu2, so the bits equal one whole call's.
struct M5ColumnGroups {
    std::int32_t group_columns = 0;
    std::int32_t done          = 0;
    std::function<void(std::int32_t first, std::int32_t count)> ready;
};

inline thread_local M5ColumnGroups* m5_column_groups = nullptr;

// One layer's routed experts as loaded: the layer's host-mapped mxfp4 banks seen as a slot pool,
// slot = expert id (E slots), each plane an expert's row block of its bank (up codes, up scales,
// down codes, down scales; ops::Relu2SlotPool). The down planes are NeuronMajor, as the CPU
// executor and the kernels read them; those of M5OffloadExperts' device layers are RowMajor, the
// artifact's bytes, and it turns them as it copies them to the GPUs.
struct M5ExpertBank {
    ops::Relu2SlotPool bank;
};

// The bank of one layer from its whole stacked views up [E*I, H] and down [E*H, I]
// (mxfp4_e2m1_g32_ue8m0 / block_scale_k32_v1, complete resident parents), the down planes in
// `down_layout` (Model::expert_down_layout).
[[nodiscard]] M5ExpertBank m5_expert_bank(const WeightView& up, const WeightView& down,
                                          ops::Relu2DownLayout down_layout);

enum class M5Window : std::uint8_t {
    Decode, // one decode round (T <= 8 columns per layer)
    Prompt, // one prefill / scoring chunk
};

// At tensor-parallel width 2 the Program holds one backend per rank, each constructed for the
// rank's partition of the experts (ID parity); routed()/run() are called on the rank's
// stream with the rank's device current and write that partition's FP32 partial alone. The
// forward adds the gated shared expert on the block's owner rank and then sums the two partials
// with one FP32 all-reduce (text_forward/moe.h). The offload backend at tp 2 is one
// M5OffloadExperts on rank 0 owning the cache of both GPUs (partition by ID parity), the
// mailbox and the CPU executor, and a M5OffloadPeerExperts on rank 1: each rank runs the
// experts resident in its own slots; the CPU computes every routed expert resident on neither GPU
// (rank 0 publishes them, reading a residency mirror of both tables) and its FP32 partial joins
// rank 0's partial, so the all-reduce sums resident (both ranks) + CPU experts and rank 1 never
// waits on the host. The window hooks of rank 0's backend drive both GPUs' tables; rank 1's are
// no-ops.

// The device rule (ops::host::HostMoeSplit) of a miss split.
[[nodiscard]] ops::host::HostMoeSplit host_miss_split(const MissSplitOptions& split) noexcept;
// True when the offload backend for `experts` needs the miss split's scratch slots
// (kMissSplitSlots, planned with the slot pool).
[[nodiscard]] bool staged_miss_split(const RoutedExpertOptions& experts) noexcept;
inline constexpr std::int32_t kMissSplitSlots = ops::host::HostMoeSplit::kMaxReads;

class M5RoutedExperts {
public:
    virtual ~M5RoutedExperts() = default;

    // Called right after the router of `layer`, before the shared expert: x BF16 [H,T],
    // ids I32 [K,T], weights FP32 [K,T] (the same tensors run() receives). Allocations from
    // `work` (at most routed_workspace_bytes(T)) live until the caller's scope ends, after run().
    virtual void routed(std::int32_t layer, const M5ExpertBank& bank, const Tensor& x,
                        const Tensor& ids, const Tensor& weights, WorkspaceArena& work,
                        cudaStream_t stream) {
        (void)layer, (void)bank, (void)x, (void)ids, (void)weights, (void)work, (void)stream;
    }

    // x BF16 [H,T], ids I32 [K,T], weights FP32 [K,T], partial FP32 [H,T] (written whole);
    // `layer` is the Text layer index (the MTP layer: num_hidden_layers) and `bank` its stored
    // experts. Any T >= 1.
    virtual void run(std::int32_t layer, const M5ExpertBank& bank, const Tensor& x,
                     const Tensor& ids, const Tensor& weights, Tensor& partial,
                     WorkspaceArena& work, cudaStream_t stream) = 0;

    // Decode at tp 2: L2 prefetch ranges the next run() issues once this rank's device experts are
    // enqueued, while it waits for the host's experts. Timings only; the default ignores them.
    virtual void set_wait_prefetch(std::span<const ops::PeerL2Range> ranges) { (void)ranges; }

    // True when routed()/run() only enqueue device work (no host synchronization), so a decode
    // round that calls them can be captured in a CUDA Graph.
    [[nodiscard]] virtual bool graph_capturable() const noexcept = 0;

    // Prompt chunks wider than prompt_arena_columns() run on a workspace lent by the backend
    // (the offload backend lends slot-pool memory for the duration of the prompt). Before
    // begin_window of a prompt chunk the caller announces its width; inside the window,
    // prompt_workspace() returns each GPU's lent span (rank 0, then rank 1 at tp 2) and orders the
    // given compute streams (one per GPU) after the lend. `begin` is the chunk's first position
    // (the KV already holds [0, begin): the prefix restored from the context cache and the
    // prompt's earlier chunks) and `prompt_tokens` the whole prompt's length.
    virtual void prepare_prompt(std::int32_t columns, std::int64_t begin,
                                std::int64_t prompt_tokens) {
        (void)columns, (void)begin, (void)prompt_tokens;
    }

    // Several prompt chunks run as one pass (Forward::run_pass): one window, every layer called
    // once per chunk in the chunks' order before the next layer, so the layer's experts are copied
    // once. prompt_pass_widths: the widest chunks of a pass of each length the backend can run now
    // (the first is prompt_chunk_columns); prepare_pass replaces prepare_prompt and takes the width
    // of each chunk.
    [[nodiscard]] virtual PassWidths prompt_pass_widths() const noexcept {
        return {prompt_chunk_columns()};
    }

    virtual void prepare_pass(std::span<const std::int32_t> columns, std::int64_t begin,
                              std::int64_t prompt_tokens) {
        for (const std::int32_t c : columns) {
            prepare_prompt(c, begin, prompt_tokens);
            begin += c;
        }
    }

    [[nodiscard]] virtual std::int32_t prompt_arena_columns() const noexcept {
        return std::numeric_limits<std::int32_t>::max();
    }

    // The widest prompt chunk the backend can run now: the workspace it can lend depends on the
    // memory the KV leaves it, so the caller caps every chunk at this before prepare_prompt.
    [[nodiscard]] virtual std::int32_t prompt_chunk_columns() const noexcept {
        return std::numeric_limits<std::int32_t>::max();
    }

    [[nodiscard]] virtual std::array<DeviceSpan, 2>
    prompt_workspace(std::span<const cudaStream_t> streams) {
        (void)streams;
        throw std::logic_error("Mistral 5 routed experts: no lent prompt workspace");
    }

    // tp 2: after `layer`'s MoE all-reduce was enqueued on `stream` (this rank's compute stream).
    // The offload backend joins a decode call's L2 prefetch (set_wait_prefetch) here.
    virtual void exchanged(std::int32_t layer, cudaStream_t stream) { (void)layer, (void)stream; }

    // Window hooks (header comment), on the execution thread.
    virtual void begin_window(cudaStream_t stream, M5Window kind) { (void)stream, (void)kind; }

    virtual void observe_window(cudaStream_t stream) { (void)stream; }

    virtual void end_window(cudaStream_t stream) { (void)stream; }

    // Closes an open window after a failed execution (the device is idle), ignoring errors.
    virtual void abandon_window(cudaStream_t stream) noexcept { (void)stream; }

    // Workspace of one run() over at most `tokens` columns at `geometry`, for any backend
    // (moe_slots scratch of one call on each of two streams and one FP32 partial of 8 columns,
    // or one grouped call), and of one routed().
    [[nodiscard]] static std::size_t workspace_bytes(const ops::Relu2ExpertGeometry& geometry,
                                                     std::int32_t tokens);
    [[nodiscard]] static std::size_t
    routed_workspace_bytes(const ops::Relu2ExpertGeometry& geometry, std::int32_t tokens);
};

class M5MappedExperts final : public M5RoutedExperts {
public:
    // `table` is a device I32 [512] tensor (Program-owned): e for every expert this backend
    // computes (read in place from the bank, slot = expert), -1 for the others. At one device it
    // is the identity; at tp 2 rank r's table keeps the experts with e % 2 == r (the cache's
    // partition), so each rank streams its half of the routed experts over its own link and its
    // partial holds only its partition.
    explicit M5MappedExperts(Tensor table) : table_(table) {}

    void run(std::int32_t layer, const M5ExpertBank& bank, const Tensor& x, const Tensor& ids,
             const Tensor& weights, Tensor& partial, WorkspaceArena& work,
             cudaStream_t stream) override;

    [[nodiscard]] bool graph_capturable() const noexcept override { return true; }

private:
    Tensor table_;
};

// Calls of at least this many columns run grouped by expert (moe_grouped_relu2): prompt chunks
// only, since a decode or verification window has at most 8 lanes x 6 columns or one of 32.
// Narrower calls run moe_slots_relu2 in slices of kMoeSlotsMaxTokens columns. A column's bits do
// not depend on the other columns of the call, nor on the route up to 204 columns (moe_relu2.h).
inline constexpr std::int32_t kM5ResidentGroupedColumns = 64;

// The widest decode call: a one-row round that verifies a window copied from the text
// (kMtpDecodeMaximumWidth). Its ids are published for the host experts right after the router, as
// a narrow round's.
inline constexpr std::int32_t kM5WindowMaxTokens = 32;

// Copy groups of a streamed prefill call (M5OffloadOptions::stream_copy_groups). Two: the first
// group's expert kernel overlaps the second group's copy (8k prompt at tp 2, PERF=1: 5 900 tok/s
// against 5 400 with one group; four groups do not gain over two).
inline constexpr std::int32_t kM5StreamCopyGroups = 2;

// Streamed prefill calls of at least this many columns plan the next layer's copies ahead, right
// after their expert kernels (M5ExpertStream::plan_ahead): every non-resident expert of the
// partition, before the next layer's routing exists, so the copies overlap the next block's
// mixer and exchanges instead of starting after its router (as Qwen4ExpertStream does). A chunk
// this wide routes to nearly every expert (8192 tokens: ~90 of 512 get none), so the extra
// copies cost little; a narrower chunk keeps the plan from its routing. tp 2, 2x 16 GB: 8k
// prompt 4 733-4 901 -> 4 933-5 082 tok/s, 60k 5 688-5 712 -> 6 006-6 036 (+4-6 %), decode
// unchanged. The groups of a layer planned ahead hold other experts than those of its routed
// plan: the expert kernels' FP32 partials are summed in another order.
inline constexpr std::int32_t kM5StreamAheadColumns = 4096;
static_assert(kPassChunkColumns >= kM5StreamAheadColumns);

class M5ResidentExperts final : public M5RoutedExperts {
public:
    // Program-owned device memory of one rank: four planar slot arrays (plane q of slot s at
    // pool[q] + s * the plane's bytes per expert) holding the layers' slots one after the other
    // (layer i at slots [i * slots_per_layer, (i + 1) * slots_per_layer)) and the I32 [E] expert
    // -> slot table of the rank's partition (the same for every layer).
    struct DeviceMemory {
        std::array<std::byte*, 4> pool{};
        Tensor table;
    };

    // Slots of one layer on each of `ranks` GPUs: the larger ID-parity partition, ceil(E / ranks).
    [[nodiscard]] static std::int32_t slots_per_layer(const ops::Relu2ExpertGeometry& geometry,
                                                      std::int32_t ranks);
    // Bytes of each planar array for `layers` layers.
    [[nodiscard]] static std::array<std::int64_t, 4>
    pool_plane_bytes(const ops::Relu2ExpertGeometry& geometry, std::int32_t layers,
                     std::int32_t ranks);

    // `banks`: the Text layers, then the MTP layer. Rank `rank` of `ranks` holds the experts with
    // e % ranks == rank, expert e in slot e / ranks of its layer. Copies them from the stored banks
    // into `memory` and writes the table, on `stream`, and synchronizes it: nothing reads the
    // stored banks afterwards.
    M5ResidentExperts(const ops::Relu2ExpertGeometry& geometry, std::span<const M5ExpertBank> banks,
                      DeviceMemory memory, std::int32_t rank, std::int32_t ranks,
                      cudaStream_t stream);

    void run(std::int32_t layer, const M5ExpertBank& bank, const Tensor& x, const Tensor& ids,
             const Tensor& weights, Tensor& partial, WorkspaceArena& work,
             cudaStream_t stream) override;

    [[nodiscard]] bool graph_capturable() const noexcept override { return true; }

private:
    ops::Relu2ExpertGeometry geometry_;
    DeviceMemory memory_;
    std::int32_t layers_ = 0;
    std::int32_t slots_  = 0;
};

struct M5OffloadOptions {
    // The policy fields come from the Engine's routed-expert options, the one source of their
    // defaults (cpu_threads 0 = from the machine, resolved by the caller); the Program then sets
    // the planned sizes.
    explicit M5OffloadOptions(const RoutedExpertOptions& experts);

    std::int32_t slots_per_layer = 0; // device slots per layer (>= 10)
    // Elastic columns: per GPU this many more slots per layer, after the base slots in
    // column-major order, which set_active_columns() shrinks and grows at runtime
    // (ExpertCachePolicy::set_active_columns). 0 = none.
    std::int32_t elastic_columns = 0;
    std::int32_t cpu_threads; // host expert threads, spread over the CCDs
    // RoutedExpertOptions::cpus: the executor's CPUs in place of cpu_threads spread over the
    // CCDs; empty = NINFER_HOST_MOE_CPUS or the spread (ops::host::HostMoeMailboxConfig).
    std::vector<int> cpus;
    std::int32_t insert_cap; // insertions per layer per decode window (0 = no cap)
    double admit_threshold;  // > 0: decayed-frequency admission into a full layer
    double half_life_tokens;
    double evict_tau_windows;       // > 0: frequency x recency victim, 0 = LRU
    std::int32_t prompt_tokens = 8; // largest prefill chunk
    // Layers [0, text_layers) are run once per window, in order (the Text layers); the layers
    // after them (the MTP layer) may run several times per window (an MTP round's alignment and
    // draft calls): their calls append to the layer's routing log and the policy observes the
    // whole log once the window has completed. 0 = every layer is a Text layer.
    std::int32_t text_layers = 0;
    // The first Text layers whose every expert lives in the device slots (RoutedExpertOptions::
    // exclusive_layers): the constructor copies them from their banks (W2 by rows, any host
    // memory), which nothing reads afterwards. The other layers share the slots left; a device
    // layer's slots of the elastic columns stay empty.
    std::int32_t device_layers = 0;
    // Split of every decode call's missing experts (<= 8 columns) between the CPU and the GPU,
    // which copies its share of the expert weights from the host bank over PCIe into VRAM scratch
    // slots (DeviceMemory::staging) on a second stream and computes it there while the CPU
    // computes the rest; at tp 2 rank 1 computes the share. The publish kernel decides it
    // per layer call from the call's routing (ops::host::HostMoeSplit: Off or Cost = auto).
    // Prefill chunks leave every missing expert to the CPU.
    ops::host::HostMoeSplit split;
    // Cost split only (MissSplitOptions::calibrate): the GPU share's copy rate is timed at
    // startup, the first kSplitCalibrationCalls decode calls keep every miss on the CPU while the
    // mailbox times them, then the fitted CPU line and the measured GPU cost replace `split`'s
    // costs (written to a device copy of the rule the publishes read; no graph is captured again).
    bool split_calibrate;
    // Prefill calls of at least this many columns stream the layer's routed non-resident
    // experts into a ring of slots lent by the cache and run them on the GPU (M5ExpertStream,
    // ops::moe_grouped_relu2), planned from the call's routing; 0 = never (the CPU computes them).
    std::int32_t stream_min_tokens;
    std::int32_t stream_ring_slots; // rounded up to whole cache layers
    // Host share of a streamed call (RoutedExpertOptions::stream_cpu_tail and its cost model): the
    // host executor computes the layer's least-routed experts while its estimated time stays
    // within the copy time of the others (ops::moe_relu2_stream_plan), on both GPUs' partitions
    // at tp 2. The plan reads the call's own routing, so it holds at any width
    // (RoutedExpertOptions::stream_cpu_max_tokens, a bound of the predicted shares, does not
    // apply).
    // Opt-in: it runs only when the caller sets the costs (the Engine's defaults are Flash-Next's).
    // Measured at 8k, tp 2, with Mistral 5's costs (host executor at 6 threads: 60 us per expert
    // and 24 per routed token; 124 us per SM copy of an expert) it slows the prefill (5 200 against
    // 5 740 tok/s): the host's publish and the accumulate of its 25 MB partial over PCIe sit on the
    // routed stream's path and share the link with the copies.
    bool stream_cpu_tail;
    double stream_cpu_expert_us;
    double stream_cpu_token_us;
    double stream_link_us;
    // Per route of a GPU's expert kernel, which the host share overlaps too.
    double stream_device_route_us;
    // CTAs of each copy kernel of a streamed layer (ops::moe_relu2_stream_copy), and the copy
    // groups: the expert kernel of a group runs while the next group copies (the groups' partials
    // are summed in FP32: another order of the sums than one kernel over the layer).
    std::int32_t stream_copy_blocks = 16;
    std::int32_t stream_copy_groups = kM5StreamCopyGroups;
    // Borrowed prompt workspace: prompt chunks of more than `base_chunk` columns run on the slots
    // of the cache layers just below the streaming ring (the last Text layers when the ring holds
    // elastic columns, M5OffloadExperts::ring_columns), lent for the duration of the prompt
    // (reclaimed and refilled before the first decode window, as the ring). 0 = off.
    std::int32_t base_chunk = 0;

    // Per planned chunk width (ascending, last = the widest) the workspace it needs, and what each
    // further chunk of a pass adds to it; a chunk borrows the layers of the narrowest planned width
    // >= its columns.
    struct PromptWorkspaceStep {
        std::int32_t columns          = 0;
        std::int64_t bytes            = 0;
        std::int64_t pass_chunk_bytes = 0;
    };

    std::vector<PromptWorkspaceStep> prompt_workspace_steps;
    // Chunks of one pass at most (1 = every chunk alone; at tp 2 kPassOverlapChunks).
    std::int32_t prompt_pass_chunks;
    // The first `boost_windows` decode windows after a prompt insert up to `boost_cap`
    // experts per layer per GPU instead of insert_cap: the prompt's residency predicts the
    // decode's routing poorly (agentic turns: 10-30 % hits at the first window), and the
    // capped insertions refill it at <= 2 experts per layer per window (0 windows = off, cap 0 =
    // no cap).
    std::int32_t boost_windows = 24;
    std::int32_t boost_cap     = 8;
    // Validation aid (NINFER_QWEN4_EXPERT_FREEZE=1): residency is decided by the prompt windows
    // alone and settles before the first decode window (each prompt window waits for its fills),
    // decode windows insert nothing. Which experts run on the GPU (W4A4) and which on the CPU
    // (W4A8) then depends only on the prompt, so two decodes of one prompt that consume the same
    // tokens (MTP vs its no-draft control) compute identical logits.
    bool freeze_after_prompt = false;
    // Validation aid (NINFER_QWEN4_EXPERT_FREEZE=all): no window inserts or evicts anything, prompt
    // windows included; residency stays what initialization (or `snapshot_load`) made it.
    bool freeze_all = false;
    // Validation aid (NINFER_QWEN4_EXPERT_SYNC=1): every window waits at its end until its fills
    // landed (M5OffloadWindowStats::fill_wait_us), so the residency each window sees depends on
    // the routing alone, not on copy timing; the policy runs as usual.
    bool sync_fills = false;
    // Residency snapshots (NINFER_QWEN4_EXPERT_SNAPSHOT / NINFER_QWEN4_EXPERT_SNAPSHOT_SAVE).
    // File: blocks "snap <i>" followed by one line per cache layer, "<layer> <expert ids...>" (a
    // file without "snap" lines is one block). Save: one block per request, the residency the
    // policy holds when the request's first decode window begins. Load: request r (counted by its
    // first prompt window) starts from block r mod blocks, restored before its prefill.
    std::string snapshot_load;
    std::string snapshot_save;
    // Warm start: a prompt window (prefill chunk) observes each layer's routing as soon as the
    // chunk has passed the layer, so its residency fills start during the prefill instead of after
    // it, and the fills still queued are reordered hottest first across layers (rank of the expert
    // in its layer's prompt targets), so the experts the decode needs most land first. Off: the
    // prompt window is observed once the chunk completed, its fills queue layer by layer.
    bool warm_start;
    // keep_decode_residency: prompt windows change neither the residency nor the frequencies
    // (ExpertCachePolicy::count_prompt; their routing still feeds the streaming CPU tail and the
    // counters), and the layers a prompt lends refill afterwards with the experts they held when
    // lent, most recently used first, instead of the prompt's hottest: in agentic turns the decode
    // after a prompt routes like the decode before it, not like the prompt (a wide chunk would
    // replace most residents and its decay would erase the decode's frequencies). Off (the
    // validation aid freeze_after_prompt turns it off): the prompt's routed experts become
    // resident (decide_prompt) and the lent layers refill with the prompt's hottest.
    // This holds only for a prompt that continues a cached conversation: a request whose first
    // text chunk starts at position begin < keep_min_cached * prompt tokens (less than that share
    // of the prompt restored from the context cache) is a new conversation. Its routing counts,
    // summed over its prompt windows, are applied once when its first decode window begins
    // (ExpertCache::apply_prompt): with new_prompt_cap -1 to the frequencies only, so the
    // post-prompt boost inserts the prompt's hottest experts first (copies during the prompt
    // would delay the first token); new_prompt_cap >= 0 also makes that many targets per layer
    // and GPU resident (decide_prompt, 0 = the slot count). Lent layers are restored either way.
    bool keep_decode_residency  = true;
    double keep_min_cached      = 0.5;
    std::int32_t new_prompt_cap = -1;
    // Validation / measurement aid: one JSON line per window and a summary at destruction.
    std::string trace_path;
    // Measurement aid: every observed layer's routing appended to this binary file (records of
    // int32 {window, kind (0 decode, 1 prompt), layer, tokens} then tokens x 10 int32 ids).
    std::string routing_path;
};

// Per-window statistics of M5OffloadExperts (sums over the window's layers).
struct M5OffloadWindowStats {
    M5Window kind              = M5Window::Decode;
    std::int32_t tokens        = 0;
    std::int32_t layers        = 0; // layers whose routing was observed
    std::int64_t accesses      = 0; // (token, top-k) routes
    std::int64_t device_hits   = 0; // routes served from a published slot
    std::int64_t policy_hits   = 0; // routes the policy counted resident (incl. fills in flight)
    std::int64_t missing       = 0; // distinct experts per layer computed on the CPU
    std::int64_t inserts       = 0;
    std::int64_t fills_issued  = 0;
    std::int64_t fill_bytes    = 0;
    std::int64_t fills_pending = 0; // at the end of the window
    double wall_us             = 0; // begin_window -> end_window
    double observe_us          = 0; // host policy work inside observe_window
    double fill_wait_us        = 0; // sync_fills: end_window waiting for the window's fills
    // Deterministic publication: the window's begin_window waited for copies due in it.
    std::int64_t publish_waits = 0;
    double publish_wait_us     = 0;
    double cpu_us              = 0; // host executor busy (doorbell seen -> done), all layers
    std::int64_t cpu_experts   = 0;
    // Device stamps (trace only), all layers: publish -> after the resident experts, -> wait
    // released, and doorbell latency (publish -> host saw it).
    double gpu_resident_us = 0;
    double gpu_wait_us     = 0;
    double doorbell_us     = 0;
    // Host clock only: routing flag seen by the execution thread -> doorbell seen by the CPU
    // executor's service thread (the doorbell's own latency after the publish kernel).
    double bell_after_flag_us = 0;
    // Prompt windows that streamed (M5ExpertStream): experts copied, bytes, layers.
    std::int64_t streamed_experts = 0;
    std::int64_t streamed_bytes   = 0;
    std::int64_t streamed_layers  = 0;
    // Missing experts / routes the GPU computed itself (miss split; device counters, always on).
    std::int64_t gpu_read_experts = 0;
    std::int64_t gpu_read_routes  = 0;
    std::int64_t host_experts     = 0; // experts the host executor computed (always on)
};

// Totals over the decode windows of a backend (miss split counters, always on).
struct M5OffloadSplitCounters {
    std::int64_t decode_windows = 0;
    std::int64_t accesses       = 0; // routes
    std::int64_t device_hits    = 0; // routes served from a published slot
    std::int64_t missing        = 0; // distinct missing experts per layer (policy view)
    std::int64_t gpu_experts    = 0; // of those, computed by the GPU over PCIe
    std::int64_t gpu_routes     = 0;
    std::int64_t cpu_experts    = 0; // experts the host executor computed in the decode windows
};

class M5OffloadExperts final : public M5RoutedExperts {
public:
    // Program-owned device memory: the slot-major pool of `layers * slots_per_layer` slots
    // (pool[q] = plane q of slot 0, kSlotBytes apart: slot_plane_offsets()) and the I32 slot table
    // [layers * 512].
    struct DeviceMemory {
        std::array<std::byte*, 4> pool{};
        std::int32_t* table = nullptr;
        std::int32_t* reads = nullptr; // I32 [10 * 8]: ids the device reads itself
        // tp 2: I32 [layers * 512] residency of both GPUs' slots (ExpertCache mirror).
        std::int32_t* mirror        = nullptr;
        std::int32_t* stream_tables = nullptr; // I32 [text_layers * 512] (prefill streaming)
        // Miss split only: four planar arrays of HostMoeSplit::kMaxReads scratch slots, the
        // scratch table I32 [512] and the pick list I32 [kMaxReads + 1].
        std::array<std::byte*, 4> staging{};
        std::int32_t* stage_table = nullptr;
        std::int32_t* picks       = nullptr;
    };

    // tp 2: rank 1's device, compute stream and slot memory (pool, table).
    struct Peer {
        int device          = 1;
        cudaStream_t stream = nullptr;
        std::array<std::byte*, 4> pool{};
        std::int32_t* table         = nullptr;
        std::int32_t* stream_tables = nullptr; // rank 1's prefill streaming tables
        // Miss-split share on rank 1: its residency mirror, reads, staged scratch.
        std::int32_t* mirror      = nullptr;
        std::int32_t* reads       = nullptr;
        std::int32_t* stage_table = nullptr;
        std::int32_t* picks       = nullptr;
        std::array<std::byte*, 4> staging{};
    };

    // `options.slots_per_layer` is per GPU; with `peer` the cache spans both GPUs. Each GPU's
    // pool arrays hold layers * (slots_per_layer + elastic_columns) slots.
    M5OffloadExperts(std::span<const M5ExpertBank> banks, const M5OffloadOptions& options,
                     DeviceMemory memory, int device, cudaStream_t stream,
                     const Peer* peer = nullptr);
    ~M5OffloadExperts() override;
    M5OffloadExperts(const M5OffloadExperts&)            = delete;
    M5OffloadExperts& operator=(const M5OffloadExperts&) = delete;

    void routed(std::int32_t layer, const M5ExpertBank& bank, const Tensor& x, const Tensor& ids,
                const Tensor& weights, WorkspaceArena& work, cudaStream_t stream) override;
    void run(std::int32_t layer, const M5ExpertBank& bank, const Tensor& x, const Tensor& ids,
             const Tensor& weights, Tensor& partial, WorkspaceArena& work,
             cudaStream_t stream) override;

    [[nodiscard]] bool graph_capturable() const noexcept override { return true; }

    void begin_window(cudaStream_t stream, M5Window kind) override;
    void observe_window(cudaStream_t stream) override;
    void end_window(cudaStream_t stream) override;
    void abandon_window(cudaStream_t stream) noexcept override;

    void prepare_prompt(std::int32_t columns, std::int64_t begin,
                        std::int64_t prompt_tokens) override;
    [[nodiscard]] PassWidths prompt_pass_widths() const noexcept override;
    void prepare_pass(std::span<const std::int32_t> columns, std::int64_t begin,
                      std::int64_t prompt_tokens) override;
    void exchanged(std::int32_t layer, cudaStream_t stream) override;

    void set_wait_prefetch(std::span<const ops::PeerL2Range> ranges) override {
        wait_prefetch_.assign(ranges.begin(), ranges.end());
    }

    [[nodiscard]] std::int32_t prompt_arena_columns() const noexcept override;
    [[nodiscard]] std::int32_t prompt_chunk_columns() const noexcept override;
    [[nodiscard]] std::array<DeviceSpan, 2>
    prompt_workspace(std::span<const cudaStream_t> streams) override;

    // tp 2: whether rank 1's call of `layer` with `columns` columns streams (then rank 1's
    // M5OffloadPeerExperts runs it through run_peer_streamed).
    [[nodiscard]] bool streams_call(std::int32_t layer, std::int32_t columns) const noexcept;
    void run_peer_streamed(std::int32_t layer, const M5ExpertBank& bank, const Tensor& x,
                           const Tensor& ids, const Tensor& weights, Tensor& partial,
                           WorkspaceArena& work, cudaStream_t stream);

    // tp 2, miss split on: rank 1 adds the miss-split share of a decode call of `layer` (<= 8
    // columns) to its FP32 partial, picked from its mirror by the rule rank 0's publish used.
    [[nodiscard]] bool peer_shares() const noexcept { return split_on_peer_; }

    void run_peer_share(std::int32_t layer, const Tensor& x, const Tensor& ids,
                        const Tensor& weights, Tensor& partial, WorkspaceArena& work,
                        cudaStream_t stream);

    [[nodiscard]] const expert_cache::CacheCounters& counters() const noexcept {
        return cache_->counters();
    }

    // ExpertCache::publish_lag in force.
    [[nodiscard]] std::int32_t publish_lag() const noexcept { return cache_->publish_lag(); }

    // Elastic columns: the first `columns` stay backed (the KV took the others), between
    // windows with the device idle. One column of plane q is elastic_column_bytes(q) contiguous
    // bytes of every GPU's plane q. The cache keeps them (ExpertCache::set_active_columns on
    // every GPU) except the last ones while the prefill ring holds them (ring_columns): the ring
    // keeps those of its columns that stay backed, or none when they no longer hold a layer of
    // experts (the next prompt chunk places the ring again).
    void set_active_columns(std::int32_t columns);

    // The backed columns: the cache's and the ring's.
    [[nodiscard]] std::int32_t active_columns() const noexcept {
        return cache_->active_columns() + ring_columns_;
    }

    [[nodiscard]] std::int32_t elastic_columns() const noexcept { return options_.elastic_columns; }

    [[nodiscard]] std::int32_t base_slots() const noexcept { return options_.slots_per_layer; }

    [[nodiscard]] std::int64_t elastic_column_bytes(std::int32_t plane) const;

    [[nodiscard]] const M5OffloadWindowStats& last_window() const noexcept { return window_; }

    // Snapshot state (snapshot_load / snapshot_save).
private:
    std::vector<std::vector<std::vector<std::int32_t>>> snapshot_blocks_;
    std::int64_t snapshot_request_ = 0;
    std::int64_t snapshot_saved_   = 0;
    bool snapshot_any_window_      = false;
    M5Window snapshot_last_kind_   = M5Window::Decode;
    // Early reclaim: whether the refill lands before the chunk runs (with deterministic
    // publication).
    [[nodiscard]] bool early_reclaim_waits() const noexcept;
    void snapshot_save_block();
public:
    [[nodiscard]] M5OffloadSplitCounters split_counters() const noexcept;

    // Bytes of four planar arrays of `layers * slots_per_layer` slots (the miss split's scratch).
    [[nodiscard]] static std::array<std::int64_t, 4> pool_plane_bytes(std::int32_t layers,
                                                                      std::int32_t slots_per_layer);
    // The slot pool is slot-major: slot s is one contiguous run of kSlotBytes bytes holding
    // its four planes at slot_plane_offsets(), so plane q of slot s begins at
    // pool[0] + s * kSlotBytes + slot_plane_offsets()[q] and every plane strides by kSlotBytes
    // (pool_strides()). A run of slots is then one region of all their bytes, which a prompt can
    // borrow whole.
    static constexpr std::int64_t kSlotBytes =
        ops::kMoeM5Nano.up_code_bytes() + ops::kMoeM5Nano.up_scale_bytes() +
        ops::kMoeM5Nano.down_code_bytes() + ops::kMoeM5Nano.down_scale_bytes();
    [[nodiscard]] static std::array<std::int64_t, 4> slot_plane_offsets() noexcept;
    [[nodiscard]] static std::array<std::int64_t, 4> pool_strides() noexcept;
    // Bytes of one slot in the pool's region of plane q (the planner's cache_pool[q]): the whole
    // slot in region 0, nothing in the placeholders 1..3.
    [[nodiscard]] static std::int64_t region_slot_bytes(std::int32_t plane);
    // Device bytes of one slot of every layer (the four planes).
    [[nodiscard]] static std::int64_t slot_bytes(std::int32_t layers);
    // Borrowed prompt workspace: the lent layers' whole slots (one contiguous region of the
    // slot-major pool) hold it.
    static constexpr std::int64_t kLendSlotBytes = kSlotBytes;

    // Whether a prompt may lend the last `layers` Text layers (ring + workspace): they hold at most
    // a fraction of the Text layers' base slots (`layer_base`, layer_slot_profile), so the other
    // layers keep the rest of the residents: three quarters at tp 2, 0.9 at one GPU (room
    // for a 8192-column prompt chunk next to the ring). With the ring in elastic columns
    // (workspace_layers) the workspace may take every Text layer.
    [[nodiscard]] static bool may_lend(std::span<const std::int32_t> layer_base,
                                       std::int32_t text_layers, std::int32_t layers,
                                       std::int32_t partitions);

    // Base slots of each cache layer on one GPU (prod/cache): `slots_per_layer` for every layer,
    // or, for Mistral 5 Nano at tp 2 (28 Text layers, with or without the MTP layer), the same
    // total divided by the per-layer slot demand curves (m5_slot_curves.h): each slot goes where
    // the modelled GPU wait drops most at this pool size, at least kM5MinBaseSlots a layer and at
    // most the partition's experts minus the elastic columns. The pool size is the same either
    // way (the elastic columns stay one per layer). The curves are read at base + all elastic
    // columns; with elastic KV the KV takes columns back on long contexts, where the allocation
    // was chosen for more columns than the layers hold. The first `device_layers` layers take the
    // partition's experts each and the others divide the rest of the pool (throws when that leaves
    // them less than kM5MinBaseSlots on average).
    [[nodiscard]] static std::vector<std::int32_t>
    layer_slot_profile(std::int32_t layers, std::int32_t text_layers, std::int32_t slots_per_layer,
                       std::int32_t elastic_columns, std::int32_t partitions,
                       std::int32_t device_layers);
    // Whether this pool holds `device_layers` device layers: layer_slot_profile takes them and,
    // with prefill streaming (`ring_slots` = stream_ring_slots, 0 = none), the ring fits in the
    // last half of the Text layers above them.
    [[nodiscard]] static bool holds_device_layers(std::int32_t device_layers, std::int32_t layers,
                                                  std::int32_t text_layers,
                                                  std::int32_t slots_per_layer,
                                                  std::int32_t elastic_columns,
                                                  std::int32_t partitions, std::int32_t ring_slots);
    // The most of them it holds.
    [[nodiscard]] static std::int32_t
    most_device_layers(std::int32_t layers, std::int32_t text_layers, std::int32_t slots_per_layer,
                       std::int32_t elastic_columns, std::int32_t partitions,
                       std::int32_t ring_slots);
    // The least slots per layer, at most `slots_per_layer`, with which it holds `device_layers`.
    [[nodiscard]] static std::int32_t least_slots(std::int32_t device_layers, std::int32_t layers,
                                                  std::int32_t text_layers,
                                                  std::int32_t slots_per_layer,
                                                  std::int32_t elastic_columns,
                                                  std::int32_t partitions, std::int32_t ring_slots);
    // Slots of the prefill streaming ring of one GPU: `ring_slots` (stream_ring_slots), halved at
    // tp 2 (`partitions` 2), where a GPU streams only its expert partition. The startup
    // planner sizes the prompt chunk with the same count, so the workspace it plans always fits
    // next to the ring.
    [[nodiscard]] static std::int32_t ring_slots_for(std::int32_t ring_slots,
                                                     std::int32_t partitions);
    // Whole cache layers the ring borrows: the last Text layers (`layer_base`, one GPU's base
    // slots per layer, layer_slot_profile) holding at least the ring's slots.
    [[nodiscard]] static std::int32_t ring_layers(std::int32_t ring_slots,
                                                  std::span<const std::int32_t> layer_base,
                                                  std::int32_t text_layers,
                                                  std::int32_t partitions);
    // The fewest layers just below layer `end` whose base slots hold `slots` (end + 1 when even
    // layers [0, end) do not; 1 when `end` <= 0).
    [[nodiscard]] static std::int32_t layers_below(std::span<const std::int32_t> layer_base,
                                                   std::int32_t end, std::int64_t slots);
    // The prefill ring in elastic columns (one GPU, NVFP4 banks, ElasticKvOptions), for the
    // prompts whose chunks borrow a workspace: instead of the
    // base slots of the last Text layers the ring takes the last backed elastic columns (`layers`
    // contiguous pool slots each, one per cache layer), which the cache gives up for the prompt
    // (it keeps each layer's hottest experts in the other columns), so the base slots of every
    // Text layer can hold the prompt workspace. Returns the columns the ring takes of `columns`
    // backed ones: enough for two layers of experts plus the margin `ring_slots`
    // (stream_ring_slots) has over one, so no layer's copies wait for the layer before it; fewer
    // when the KV left fewer; 0 when they do not hold one layer of experts (the ring then
    // takes the last Text layers, ring_layers).
    [[nodiscard]] static std::int32_t ring_columns(std::int32_t ring_slots, std::int32_t layers,
                                                   std::int32_t columns);
    // Whole Text layers whose base slots hold a prompt chunk's workspace of `slots` slots of the
    // lend plane: the layers just below the ring's `ring_layers` Text layers, where may_lend
    // must allow both, or with `column_ring` (the ring in elastic columns, ring_columns) the last
    // Text layers, any number of them (every layer keeps the residents of the cache's elastic
    // columns). Never the first `device_layers` layers. 0 when the workspace does not fit. The
    // startup planner and the backend size the prompt chunks with this one rule.
    [[nodiscard]] static std::int32_t workspace_layers(std::span<const std::int32_t> layer_base,
                                                       std::int32_t text_layers,
                                                       std::int32_t ring_layers, std::int64_t slots,
                                                       std::int32_t partitions, bool column_ring,
                                                       std::int32_t device_layers = 0);

    // Whether every expert of `layer` lives in the device slots (M5OffloadOptions::device_layers).
    [[nodiscard]] bool on_device(std::int32_t layer) const noexcept {
        return layer < options_.device_layers;
    }

private:
    [[nodiscard]] Tensor layer_table(std::int32_t layer) const;
    // The table publish_table reads: this GPU's own, or at tp 2 the residency of both.
    [[nodiscard]] const std::int32_t* residency_table(std::int32_t layer) const;
    [[nodiscard]] std::span<const cudaStream_t> window_streams(cudaStream_t stream);
    // The GPU share of `layer`'s misses on the side stream (forked from / joined to `stream` by
    // events), staged into the scratch slots first.
    void fork_device_reads(std::int32_t layer, const M5ExpertBank& bank, const Tensor& x,
                           const Tensor& weights, const Tensor& out, WorkspaceArena& work,
                           cudaStream_t stream);

    [[nodiscard]] bool splitting() const noexcept {
        return options_.split.mode != ops::host::HostMoeSplit::Mode::Off;
    }

    // The constructor's copy of the device layers' experts into their slots on every GPU.
    void load_device_layers(std::span<const M5ExpertBank> banks);
    void observe_layer(std::int32_t layer);
    // Throws when the host expert executor has failed (HostMoeMailbox::failed).
    void require_executor() const;
    // Decode calls timed before --miss-split calibrate fits the CPU cost line.
    static constexpr std::int64_t kSplitCalibrationCalls = 4096;
    // Warm start: the prompt window's layers as the chunk passes them (fills pumped meanwhile).
    void observe_prompt_layers(cudaStream_t stream);
    void close_stream() noexcept;
    // Opens the streams of the window (lends the ring first when nothing is lent).
    void open_stream();
    // A streamed call on `rank` (0: this GPU; 1: rank 1's, at tp 2).
    void stream_call(int rank, std::int32_t layer, const M5ExpertBank& bank, const Tensor& x,
                     const Tensor& ids, const Tensor& weights, Tensor& partial,
                     WorkspaceArena& work, cudaStream_t stream);
    // After `rank`'s streamed call of `layer`, the last of its pass, over `columns` columns: the
    // next layer's copies ahead (kM5StreamAheadColumns).
    void stream_ahead(int rank, std::int32_t layer, std::int32_t columns, cudaStream_t stream);
    // Lends layers [first, text_layers_) (ring + borrowed workspace) for a prompt, growing an
    // existing smaller lending; between windows only.
    void lend_prompt_layers(std::int32_t first);
    // The ring in elastic columns, between windows. ring_columns_now(): the columns it would
    // take of those backed now (0: it takes the last Text layers). place_ring(columns) gives the
    // ring that many (0: none): the cache shrinks to the other backed columns, after the residency
    // of every layer was saved as its refill profile (keep_decode_residency); layers lent for the
    // other placement of the ring are reclaimed first. release_ring_columns() returns them to the
    // cache and completes the layers that are not lent from their saved residency (the lent ones
    // are completed by their reclaim).
    [[nodiscard]] std::int32_t ring_columns_now() const noexcept;
    void place_ring(std::int32_t columns);
    void release_ring_columns();

    // The layer the borrowed workspace ends below: the ring's first layer, or with the ring in
    // elastic columns the end of the Text layers.
    [[nodiscard]] std::int32_t workspace_end() const noexcept {
        return ring_columns_ > 0 ? text_layers_ : lend_first_;
    }

    // Ends the lending (between windows) of the first `count` lent layers: they refill from
    // lent_profile_ (in profile-rank order across layers).
    void reclaim_lent(std::int32_t count);
    void refill_lent(std::int32_t count);
    // keep_decode_residency: saves the residency of layers [first, first + count) as their
    // refill profile (lent_profile_), most recently used first, before they are lent; a layer
    // that already holds a saved profile (lent earlier in the same prompt, or saved when the ring
    // took elastic columns) keeps it. save_residency: the same without marking the layers lent.
    void save_lent_residency(std::int32_t first, std::int32_t count);
    void save_residency(std::int32_t first, std::int32_t count);
    // Lent workspace layers a pass of `chunks` prompt chunks of up to `columns` columns needs, with
    // the ring in elastic columns (`column_ring`) or in the last Text layers.
    [[nodiscard]] std::int32_t workspace_layers_for(std::int32_t columns, std::int32_t chunks,
                                                    bool column_ring) const noexcept;
    // The widest planned chunks of a pass of each length that the slots can lend a workspace for,
    // with the ring there.
    [[nodiscard]] PassWidths planned_pass_widths(bool column_ring) const noexcept;
    // Whether the open window's calls of Text layer `layer` have all logged their routing.
    [[nodiscard]] bool layer_logged(std::int32_t layer) const;
    // Routing-log offset of a publish of `tokens` columns of `layer` (0 for the Text layers;
    // the calls of a later layer in one execution append, wrapping at the log's length).
    std::int32_t log_offset(std::int32_t layer, std::int32_t tokens);
    void finish_trace();

    // First base slot of each layer in one GPU's pool ([layers_ + 1], layer_slot_profile prefix).
    [[nodiscard]] std::int64_t base_offset(std::int32_t layer) const noexcept {
        return layer_offset_[static_cast<std::size_t>(layer)];
    }

    std::int32_t pool_slots_ = 0; // one GPU's pool slots (all layers, base and elastic)

    std::int32_t layers_     = 0;
    std::int32_t partitions_ = 1;            // GPUs the cache spans
    std::vector<std::int32_t> layer_base_;   // [layers_] base slots per layer on each GPU
    std::vector<std::int64_t> layer_offset_; // [layers_ + 1] prefix of layer_base_
    std::array<cudaStream_t, 2> streams_{};
    cudaStream_t peer_stream_ = nullptr;
    std::int32_t text_layers_ = 0;
    std::int32_t log_tokens_  = 0;           // routing log length per layer (a pass of chunks)
    std::vector<std::int32_t> extra_offset_; // [layers_ - text_layers_] next log offset
    M5OffloadOptions options_;
    DeviceMemory memory_;
    std::vector<M5ExpertBank> device_banks_; // the pool as slots
    std::unique_ptr<expert_cache::ExpertCache> cache_;
    std::vector<std::int32_t> prompt_rank_; // warm start: [layers * 512] rank in the targets
    std::unique_ptr<ops::host::HostMoeMailbox> mailbox_;
    std::vector<expert_cache::Routed> routed_;

    // Window state.
    bool open_                         = false;
    M5Window kind_                     = M5Window::Decode;
    std::int32_t observed_             = 0; // layers observed in this window (in order)
    std::int64_t begin_ns_             = 0;
    std::int64_t host_served_at_begin_ = 0;
    cudaEvent_t enqueued_              = nullptr;
    expert_cache::CacheCounters at_begin_{};
    M5OffloadWindowStats window_;
    std::int32_t published_layer_ = -1;      // routed() published this layer, run() consumes it
    cudaStream_t side_            = nullptr; // device reads of host experts
    cudaEvent_t fork_             = nullptr;
    cudaEvent_t join_             = nullptr;
    // set_wait_prefetch(): consumed by the next run(), issued on prefetch_stream_ (on the compute
    // stream its kernel would outlast a short host wait) and joined back into the
    // compute stream by exchanged(), after the MoE exchange.
    std::vector<ops::PeerL2Range> wait_prefetch_;
    cudaStream_t prefetch_stream_        = nullptr;
    cudaEvent_t prefetch_fork_           = nullptr;
    cudaEvent_t prefetch_join_           = nullptr;
    bool prefetch_pending_               = false;
    unsigned long long prefetch_capture_ = 0; // capture id of the pending fork (0: not capturing)
    Tensor side_partial_; // routed() -> run(): FP32 [2560,T] of the device reads

    // Prefill streaming (null when off): the ring is the slots of the cache layers
    // [lend_first_, lend_first_ + lend_count_), lent while prompts stream, or the last
    // ring_columns_ backed elastic columns (ring_columns; column_ring_: this backend may place
    // it there). lent_for_column_ring_: the lent layers hold a workspace that ends at the last
    // Text layer. column_residency_saved_: every layer's residency was saved when the ring took
    // its columns and the layers not lent since still wait for their top-up.
    std::unique_ptr<M5ExpertStream> stream_;
    std::unique_ptr<M5ExpertStream> peer_stream_obj_; // tp 2: rank 1's partition
    std::int32_t lend_first_     = 0; // the ring's layers [lend_first_, lend_first_ + lend_count_)
    std::int32_t lend_count_     = 0;
    bool column_ring_            = false;
    std::int32_t ring_columns_   = 0;
    bool lent_for_column_ring_   = false;
    bool column_residency_saved_ = false;
    bool streaming_              = false; // the open window streams
    // Borrowed prompt workspace: planned_pass_widths with the ring in the last Text layers / in
    // elastic columns (0: nothing to lend there), the prepared width of the next prompt chunk, and
    // whether each GPU's compute stream has waited for the current lending.
    std::array<PassWidths, 2> pass_widths_{};
    std::int32_t prompt_columns_ = 0;

    // The prepared or open window's pass: its chunks, their columns together, and on each GPU the
    // calls of each Text layer so far and the columns they had.
    struct LayerCalls {
        std::int32_t calls   = 0;
        std::int32_t columns = 0;
    };

    std::int32_t pass_chunks_  = 1;
    std::int32_t pass_columns_ = 0;
    std::array<std::vector<LayerCalls>, 2> pass_calls_;
    std::array<bool, 2> lend_waited_{};
    std::array<std::byte*, 4> peer_pool_{};
    std::array<int, 2> device_ids_{};
    bool split_on_peer_ = false;
    // --miss-split calibrate: device copies of the split rule (rank 0's publish, rank 1's share
    // selection), the rule they get once the CPU has been measured, the GPU share's copy cost
    // measured at startup (us per expert, fixed us).
    std::array<ops::host::HostMoeSplit*, 2> split_live_{};
    ops::host::HostMoeSplit split_measured_{};
    bool split_calibrated_     = false;
    float share_copy_us_       = 0.0F;
    float share_copy_fixed_us_ = 0.0F;
    void setup_split_calibration();
    void finish_split_calibration(cudaStream_t stream);
    Peer peer_{};                     // rank 1's memory (tp 2)
    std::vector<M5ExpertBank> banks_; // host banks (planes)
    // Pinned fallback: [layers] bank in pageable host memory (the CPU reads it in place, the
    // cache fills through its staging ring, never streamed nor read by a kernel).
    std::vector<std::uint8_t> pageable_;
    std::int32_t pageable_layers_ = 0;
    // The refill profile of each lent Text layer ([layer]): the last prompt window's routing,
    // hottest first, or (keep_decode_residency) the residency the layer held when lent, most
    // recently used first.
    std::vector<std::vector<std::int32_t>> lent_profile_;
    std::vector<std::int32_t> refill_rank_;   // [layers * 512] queue order of the refill
    std::int32_t chunk_workspace_layers_ = 0; // workspace layers of the open prompt chunk
    std::int32_t boost_left_             = 0; // decode windows left at the boosted cap
    // The request's first text chunk has been announced (prepare_prompt) since the last
    // decode window, and whether that request is a new conversation (its prompt windows update
    // the residency).
    bool text_prompt_seen_          = false;
    bool prompt_new_                = false;
    std::int64_t prompt_next_begin_ = 0; // the position the request's next chunk starts at
    // The new conversation's routing counts summed over its prompt windows ([layer][expert]),
    // their tokens ([layer]), the first layer it lent (layers [from, text_layers_) were lent).
    std::vector<std::vector<std::int32_t>> pending_counts_;
    std::vector<std::int32_t> pending_tokens_;
    bool pending_prompt_           = false;
    std::int32_t prompt_lent_from_ = std::numeric_limits<std::int32_t>::max();
    void apply_pending_prompt();
    bool after_prompt_ = false; // the last window was a prompt window

    // Trace.
    std::FILE* trace_          = nullptr;
    std::FILE* routing_        = nullptr;
    std::int64_t clock_offset_ = 0;
    std::int64_t windows_      = 0;
    std::vector<std::int64_t> flag_seen_ns_;     // [layers] routing flag seen (observe_window)
    std::vector<std::uint32_t> served_at_begin_; // [layers] mailbox served counts at begin_window
    std::int64_t routing_windows_ = 0;
    M5OffloadWindowStats decode_sum_;
    // Trace only: over the decode Text layer-windows, the distinct experts and the distinct
    // experts not published at begin_window (misses) of the window's first c+1 routed columns,
    // summed, and how many layer-windows have a routed column c (c < 8).
    std::array<std::int64_t, 8> column_layers_{};
    std::array<std::int64_t, 8> column_distinct_{};
    std::array<std::int64_t, 8> column_missing_{};
    std::int64_t decode_windows_ = 0;
    M5OffloadSplitCounters split_totals_;
};

// tp 2, rank 1: the experts resident in rank 1's slots (M5OffloadExperts owns the cache, the
// CPU path and the windows). run() writes rank 1's FP32 partial of its resident experts.
class M5OffloadPeerExperts final : public M5RoutedExperts {
public:
    // `owner` (rank 0's backend) streams rank 1's partition of wide prefill calls.
    M5OffloadPeerExperts(std::int32_t layers, std::int32_t slots_per_layer,
                         const M5OffloadExperts::Peer& memory, M5OffloadExperts* owner = nullptr,
                         std::int32_t elastic_columns = 0)
        : layers_(layers), slots_per_layer_(slots_per_layer + elastic_columns), memory_(memory),
          owner_(owner) {}

    void run(std::int32_t layer, const M5ExpertBank& bank, const Tensor& x, const Tensor& ids,
             const Tensor& weights, Tensor& partial, WorkspaceArena& work,
             cudaStream_t stream) override;

    [[nodiscard]] bool graph_capturable() const noexcept override { return true; }

private:
    std::int32_t layers_          = 0;
    std::int32_t slots_per_layer_ = 0;
    M5OffloadExperts::Peer memory_;
    M5OffloadExperts* owner_ = nullptr;
};

} // namespace ninfer::models::mistral5::execution
