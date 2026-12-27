// Implements: include/ninfer/ops/peer_mailbox.h
//
// The pinned host slab layout of each slot set, in one allocation per set (the wide set has no
// hang word):
//
//   [ payload rank0 slot0 .. slotN-1 ][ payload rank1 slot0 .. slotN-1 ]
//   [ flags rank0 slot0 lane0..L-1 .. slotN-1 ][ flags rank1 ... ][ hang word ]
//
// Payload slots are 256-byte aligned (the vectorized exchange reads and writes 16-byte units;
// the headroom also keeps a slot's stores on distinct cache lines). Every release flag has a
// 64-byte line of its own (kPeerFlagStride): L per slot and rank, one per warp lane of the
// exchange kernel at the widest payload. Flag words sit after the payload so a payload overflow
// from a mis-sized slot cannot reach them without being loudly out of contract, and the hang word
// is last, on its own line.
//
// Each rank's epochs live in that rank's device memory: only that rank's kernels touch them, and
// the epoch is read at the start of every exchange, where a pinned host read would add a PCIe round
// trip.

#include "ninfer/ops/peer_mailbox.h"

#include "ops/common/math.h"
#include "ops/common/pdl_launch.cuh"
#include "ops/kernel/peer_exchange.cuh" // detail::peer_exchange_pipelined_kernel

#include "core/device.h" // CUDA_CHECK

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <string>

namespace ninfer::ops {

namespace {

constexpr std::size_t kSlotAlignment = 256;

std::size_t aligned(std::size_t bytes) {
    return (bytes + kSlotAlignment - 1) & ~(kSlotAlignment - 1);
}

std::size_t aligned_vecs(std::size_t bytes) {
    return (bytes + sizeof(detail::PeerVec) - 1) / sizeof(detail::PeerVec);
}

// Current-device save/restore for the phases that need a rank's device current.
class ScopedDevice {
public:
    ScopedDevice() { CUDA_CHECK(cudaGetDevice(&previous_)); }

    ~ScopedDevice() { (void)cudaSetDevice(previous_); }

    ScopedDevice(const ScopedDevice&)            = delete;
    ScopedDevice& operator=(const ScopedDevice&) = delete;

    static void set(int device) { CUDA_CHECK(cudaSetDevice(device)); }

private:
    int previous_ = 0;
};

void require_two_devices(const ExecutionContext& ec, const char* message) {
    if (ec.tp != 2 || !ec.dev[0].has_value() || !ec.dev[1].has_value() ||
        ec.dev[0]->device == ec.dev[1]->device) {
        throw std::invalid_argument(message);
    }
}

void throw_on_error(cudaError_t status, const char* what) {
    if (status != cudaSuccess) {
        throw std::runtime_error(std::string("PeerMailbox: ") + what + " failed: " +
                                 cudaGetErrorName(status) + ": " + cudaGetErrorString(status));
    }
}

// The largest slab left on the driver's 4 KiB pages (PAGES in the header).
constexpr std::size_t kSmallSlabBytes = std::size_t{384} << 10;

// A zeroed mapped slab.
void allocate_slab(std::optional<PinnedHostBuffer>& slab, std::size_t bytes) {
    slab.emplace(bytes, HostMapping::Yes,
                 bytes <= kSmallSlabBytes ? PinnedHostPages::Default
                                          : PinnedHostPages::HugeConfirmed);
    std::memset(slab->data(), 0, bytes);
}

// `count` zeroed words on the current device.
std::uint32_t* allocate_words(std::size_t count) {
    void* words             = nullptr;
    const std::size_t bytes = count * sizeof(std::uint32_t);
    throw_on_error(cudaMalloc(&words, bytes), "cudaMalloc");
    // The legacy default stream does not order the Program's non-blocking streams, so the zeroing
    // is retired here rather than left for the first captured exchange to race.
    throw_on_error(cudaMemsetAsync(words, 0, bytes, nullptr), "cudaMemsetAsync");
    throw_on_error(cudaStreamSynchronize(nullptr), "cudaStreamSynchronize");
    return static_cast<std::uint32_t*>(words);
}

} // namespace

PeerMailbox::PeerMailbox(const ExecutionContext& ec, std::size_t slot_bytes, int slots,
                         std::size_t wide_slot_bytes)
    : slots_(slots) {
    require_two_devices(ec, "PeerMailbox: requires an ExecutionContext with two distinct devices");
    if (slots < 2) { throw std::invalid_argument("PeerMailbox: requires at least two slots"); }
    if (slot_bytes == 0) { throw std::invalid_argument("PeerMailbox: slot bytes must be nonzero"); }

    const int pair[2] = {ec.dev[0]->device, ec.dev[1]->device};
    devices_[0]       = pair[0];
    devices_[1]       = pair[1];

    const std::size_t set_bytes[2] = {
        aligned(slot_bytes),
        aligned(wide_slot_bytes) > aligned(slot_bytes) ? aligned(wide_slot_bytes) : 0};
    // Everything allocates into the sets first and the destructor's release() frees whatever was
    // allocated: a throwing constructor does not run the destructor, so it releases itself.
    const ScopedDevice scope;
    try {
        for (int index = 0; index < 2; ++index) {
            if (set_bytes[index] == 0) { continue; }
            SlotSet& set   = sets_[index];
            set.slot_bytes = set_bytes[index];
            set.lanes      = detail::peer_pipelined_warps(set.slot_bytes / sizeof(detail::PeerVec),
                                                          detail::kPeerPipelinedVecsPerLane);
            const std::size_t payload_bytes = static_cast<std::size_t>(slots_) * set.slot_bytes * 2;
            const std::size_t flag_words    = static_cast<std::size_t>(slots_) *
                                           static_cast<std::size_t>(set.lanes) *
                                           detail::kPeerFlagStride;
            // Both ranks' flag lines, then (ordinary set) the hang word's line.
            const std::size_t words_bytes =
                (2 * flag_words + (index == 0 ? detail::kPeerFlagStride : 0)) *
                sizeof(std::uint32_t);
            allocate_slab(set.slab, payload_bytes + words_bytes);
            auto* base     = static_cast<std::uint8_t*>(set.slab->data());
            set.payload[0] = base;
            set.payload[1] = base + static_cast<std::size_t>(slots_) * set.slot_bytes;
            auto* flags    = reinterpret_cast<std::uint32_t*>(base + payload_bytes);
            set.flags[0]   = flags;
            set.flags[1]   = flags + flag_words;
            if (index == 0) { hang_ = flags + 2 * flag_words; }
            for (int rank = 0; rank < 2; ++rank) {
                ScopedDevice::set(pair[rank]);
                set.device_words[rank] = allocate_words(static_cast<std::size_t>(slots_) *
                                                        static_cast<std::size_t>(set.lanes));
            }
        }
        for (int rank = 0; rank < 2; ++rank) {
            ScopedDevice::set(pair[rank]);
            // Loads the exchange kernels on this device now: a module cannot be loaded inside the
            // capture that first launches it.
            cudaFuncAttributes attributes{};
            constexpr int kVecsPerLane = detail::kPeerPipelinedVecsPerLane;
            constexpr int kWide        = detail::kPeerPrefetchRanges;
            throw_on_error(cudaFuncGetAttributes(
                               &attributes, detail::peer_exchange_pipelined_kernel<kVecsPerLane>),
                           "cudaFuncGetAttributes");
            throw_on_error(
                cudaFuncGetAttributes(
                    &attributes,
                    detail::peer_exchange_pipelined_kernel<kVecsPerLane, detail::kPeerPollAcquire,
                                                           false, kWide>),
                "cudaFuncGetAttributes");
            throw_on_error(
                cudaFuncGetAttributes(&attributes,
                                      detail::peer_exchange_pipelined_f32_kernel<kVecsPerLane>),
                "cudaFuncGetAttributes");
            throw_on_error(
                cudaFuncGetAttributes(
                    &attributes, detail::peer_exchange_pipelined_f32_kernel<kVecsPerLane, kWide>),
                "cudaFuncGetAttributes");
            throw_on_error(
                cudaFuncGetAttributes(&attributes,
                                      detail::peer_exchange_pipelined_pair_kernel<kVecsPerLane>),
                "cudaFuncGetAttributes");
            throw_on_error(
                cudaFuncGetAttributes(
                    &attributes, detail::peer_exchange_pipelined_pair_kernel<kVecsPerLane, kWide>),
                "cudaFuncGetAttributes");
            throw_on_error(cudaFuncGetAttributes(&attributes, detail::peer_message_kernel),
                           "cudaFuncGetAttributes");
            throw_on_error(cudaFuncGetAttributes(&attributes, detail::peer_gather_publish_kernel),
                           "cudaFuncGetAttributes");
            throw_on_error(cudaFuncGetAttributes(&attributes, detail::peer_gather_rows_kernel),
                           "cudaFuncGetAttributes");
        }
    } catch (...) {
        release();
        throw;
    }
}

void PeerMailbox::release() noexcept {
    for (SlotSet& set : sets_) {
        for (int rank = 0; rank < 2; ++rank) {
            if (set.device_words[rank] == nullptr) { continue; }
            (void)cudaSetDevice(devices_[rank]);
            (void)cudaFree(set.device_words[rank]);
            set.device_words[rank] = nullptr;
        }
        set.slab.reset();
    }
    for (int rank = 0; rank < 2; ++rank) {
        if (gather_.device_words[rank] == nullptr) { continue; }
        (void)cudaSetDevice(devices_[rank]);
        (void)cudaFree(gather_.device_words[rank]);
        gather_.device_words[rank] = nullptr;
    }
    gather_.slab.reset();
}

PeerMailbox::~PeerMailbox() {
    const ScopedDevice scope;
    // The owner destroys every graph executable first, but a launch may still be in flight: the
    // pinned slabs and the counters are released only once both devices retired it.
    for (int rank = 0; rank < 2; ++rank) {
        if (cudaSetDevice(devices_[rank]) != cudaSuccess) { continue; }
        const cudaError_t status = cudaDeviceSynchronize();
        if (status != cudaSuccess) {
            std::fprintf(stderr, "CUDA cleanup failed during cudaDeviceSynchronize: %s: %s\n",
                         cudaGetErrorName(status), cudaGetErrorString(status));
        }
    }
    release();
}

bool PeerMailbox::serves(const ExecutionContext& ec) const noexcept {
    if (ec.tp != 2 || !ec.dev[0].has_value() || !ec.dev[1].has_value()) { return false; }
    return ec.dev[0]->device == devices_[0] && ec.dev[1]->device == devices_[1];
}

int PeerMailbox::take_capture_slot(std::size_t bytes) noexcept {
    SlotSet& set   = sets_[set_for(bytes)];
    const int slot = set.next_slot;
    set.next_slot  = (set.next_slot + 1) % slots_;
    ++captured_exchanges_;
    return slot;
}

bool PeerMailbox::gather_follows_gather(unsigned long long capture) noexcept {
    const bool follows = gather_.capture == capture && gather_.exchanges == captured_exchanges_;
    gather_.capture    = capture;
    gather_.exchanges  = captured_exchanges_;
    return follows;
}

namespace {
// A hint holds at most PeerMailbox::kL2PrefetchRanges ranges, which the wide launch argument must
// carry; the narrow one is taken only for hints that fit it.
static_assert(PeerMailbox::kL2PrefetchRanges <= detail::kPeerPrefetchRanges);
static_assert(detail::kPeerPrefetchRangesNarrow < detail::kPeerPrefetchRanges);

template <int R>
detail::PeerPipelinedTuningT<R> pipelined_tuning(bool release_dependents) {
    detail::PeerPipelinedTuningT<R> tuning{};
    tuning.release_dependents = release_dependents;
    return tuning;
}
} // namespace

void PeerMailbox::set_l2_prefetch(int rank, std::span<const PeerL2Range> ranges) {
    if (rank < 0 || rank > 1 || ranges.size() > static_cast<std::size_t>(kL2PrefetchRanges)) {
        throw std::invalid_argument("PeerMailbox: rank or L2 prefetch range count out of range");
    }
    L2Hint hint{};
    for (const PeerL2Range& range : ranges) {
        const auto begin           = reinterpret_cast<std::uintptr_t>(range.data);
        const std::uintptr_t first = (begin + 15u) & ~std::uintptr_t{15};
        const std::uintptr_t last  = (begin + range.bytes) & ~std::uintptr_t{15};
        if (range.data == nullptr || last <= first) { continue; }
        const std::size_t bytes   = std::min<std::size_t>(last - first, std::size_t{1} << 30);
        hint.ranges[hint.count++] = {reinterpret_cast<const void*>(first), bytes};
    }
    l2_hint_[rank] = hint;
}

namespace {
// Takes rank `rank`'s pending hint into `tuning` behind `blocks` exchange blocks; returns the
// prefetching blocks to add to the grid.
template <class Hint, class Tuning>
int take_l2_hint(Hint& hint, int blocks, int threads, Tuning& tuning) {
    auto& prefetch = tuning.prefetch;
    for (int r = 0; r < hint.count; ++r) {
        prefetch.data[r]  = hint.ranges[r].data;
        prefetch.bytes[r] = static_cast<std::uint32_t>(hint.ranges[r].bytes);
    }
    prefetch.ranges      = hint.count;
    prefetch.first_block = blocks;
    hint.count           = 0;
    const int extra      = detail::peer_prefetch_blocks(prefetch, threads);
    if (extra == 0) { prefetch.ranges = 0; }
    return extra;
}
} // namespace

void PeerMailbox::enqueue_exchange_sum(int rank, int slot, void* data, std::size_t bytes,
                                       cudaStream_t stream) const {
    if (rank < 0 || rank > 1 || slot < 0 || slot >= slots_) {
        throw std::invalid_argument("PeerMailbox: rank or slot out of range");
    }
    const SlotSet& set = sets_[set_for(bytes)];
    if (bytes == 0 || bytes > set.slot_bytes || (bytes % sizeof(detail::PeerVec)) != 0 ||
        (reinterpret_cast<std::uintptr_t>(data) % sizeof(detail::PeerVec)) != 0) {
        throw std::invalid_argument(
            "PeerMailbox: an exchange carries whole, aligned 16-byte vectors within one slot");
    }
    const std::size_t offset = static_cast<std::size_t>(slot) * set.slot_bytes;
    const std::size_t lane_base =
        static_cast<std::size_t>(slot) * static_cast<std::size_t>(set.lanes);
    const std::size_t flag_slot = lane_base * detail::kPeerFlagStride;
    const std::size_t vecs      = bytes / sizeof(detail::PeerVec);
    std::uint32_t* words        = set.device_words[rank];
    auto* partial               = static_cast<detail::PeerVecBf16*>(data);
    auto* mine_payload = reinterpret_cast<detail::PeerVecBf16*>(set.payload[rank] + offset);
    const auto* peer_payload =
        reinterpret_cast<const detail::PeerVecBf16*>(set.payload[1 - rank] + offset);
    constexpr int kVecsPerLane = detail::kPeerPipelinedVecsPerLane;
    constexpr int kThreads     = detail::kPeerPipelinedThreads;
    const int blocks           = detail::peer_pipelined_blocks(vecs, kVecsPerLane, kThreads);
    const auto launch          = [&](auto tuning) {
        constexpr int kRanges     = decltype(tuning.prefetch)::kRanges;
        const int prefetch_blocks = take_l2_hint(l2_hint_[rank], blocks, kThreads, tuning);
        detail::launch_maybe_dependent(
            release_dependents_, dim3(blocks + prefetch_blocks), dim3(kThreads), 0, stream,
            detail::peer_exchange_pipelined_kernel<kVecsPerLane, detail::kPeerPollAcquire, false,
                                                            kRanges>,
            partial, mine_payload, set.flags[rank] + flag_slot, peer_payload,
            set.flags[1 - rank] + flag_slot, words + lane_base, hang_, static_cast<int>(vecs),
            tuning);
    };
    if (l2_hint_[rank].count > detail::kPeerPrefetchRangesNarrow) {
        ++wide_prefetch_launches_;
        launch(pipelined_tuning<detail::kPeerPrefetchRanges>(release_dependents_));
    } else {
        launch(pipelined_tuning<detail::kPeerPrefetchRangesNarrow>(release_dependents_));
    }
    CUDA_CHECK(cudaGetLastError());
}

void PeerMailbox::enqueue_exchange_sum_f32(int rank, int slot, void* data, std::size_t bytes,
                                           void* bf16_out, cudaStream_t stream) const {
    if (rank < 0 || rank > 1 || slot < 0 || slot >= slots_) {
        throw std::invalid_argument("PeerMailbox: rank or slot out of range");
    }
    const SlotSet& set = sets_[set_for(bytes)];
    if (bytes == 0 || bytes > set.slot_bytes || (bytes % sizeof(detail::PeerVec)) != 0 ||
        (reinterpret_cast<std::uintptr_t>(data) % sizeof(detail::PeerVec)) != 0 ||
        (reinterpret_cast<std::uintptr_t>(bf16_out) % sizeof(detail::PeerVec)) != 0) {
        throw std::invalid_argument(
            "PeerMailbox: an exchange carries whole, aligned 16-byte vectors within one slot");
    }
    const std::size_t offset = static_cast<std::size_t>(slot) * set.slot_bytes;
    const std::size_t lane_base =
        static_cast<std::size_t>(slot) * static_cast<std::size_t>(set.lanes);
    const std::size_t flag_slot = lane_base * detail::kPeerFlagStride;
    const std::size_t vecs      = bytes / sizeof(detail::PeerVec);
    constexpr int kVecsPerLane  = detail::kPeerPipelinedVecsPerLane;
    constexpr int kThreads      = detail::kPeerPipelinedThreads;
    const int blocks            = detail::peer_pipelined_blocks(vecs, kVecsPerLane, kThreads);
    const auto launch           = [&](auto tuning) {
        constexpr int kRanges     = decltype(tuning.prefetch)::kRanges;
        const int prefetch_blocks = take_l2_hint(l2_hint_[rank], blocks, kThreads, tuning);
        detail::launch_maybe_dependent(
            release_dependents_, dim3(blocks + prefetch_blocks), dim3(kThreads), 0, stream,
            detail::peer_exchange_pipelined_f32_kernel<kVecsPerLane, kRanges>,
            static_cast<detail::PeerVec*>(data),
            reinterpret_cast<detail::PeerVec*>(set.payload[rank] + offset),
            set.flags[rank] + flag_slot,
            reinterpret_cast<const detail::PeerVec*>(set.payload[1 - rank] + offset),
            set.flags[1 - rank] + flag_slot, set.device_words[rank] + lane_base, hang_,
            static_cast<int>(vecs), static_cast<__nv_bfloat16*>(bf16_out), tuning);
    };
    if (l2_hint_[rank].count > detail::kPeerPrefetchRangesNarrow) {
        ++wide_prefetch_launches_;
        launch(pipelined_tuning<detail::kPeerPrefetchRanges>(release_dependents_));
    } else {
        launch(pipelined_tuning<detail::kPeerPrefetchRangesNarrow>(release_dependents_));
    }
    CUDA_CHECK(cudaGetLastError());
}

std::size_t PeerMailbox::pair_bytes(std::size_t bf16_bytes, std::size_t f32_bytes) noexcept {
    constexpr std::size_t kLaneBytes =
        32 * detail::kPeerPipelinedVecsPerLane * sizeof(detail::PeerVec);
    return div_up(bf16_bytes, kLaneBytes) * kLaneBytes + f32_bytes;
}

void PeerMailbox::enqueue_exchange_sum_pair(int rank, int slot, void* bf16, std::size_t bf16_bytes,
                                            void* f32, std::size_t f32_bytes,
                                            cudaStream_t stream) const {
    if (rank < 0 || rank > 1 || slot < 0 || slot >= slots_) {
        throw std::invalid_argument("PeerMailbox: rank or slot out of range");
    }
    constexpr std::size_t kVec = sizeof(detail::PeerVec);
    const std::size_t bytes    = pair_bytes(bf16_bytes, f32_bytes);
    const SlotSet& set         = sets_[set_for(bytes)];
    if (bf16_bytes == 0 || f32_bytes == 0 || bytes > set.slot_bytes || bf16_bytes % kVec != 0 ||
        f32_bytes % kVec != 0 || reinterpret_cast<std::uintptr_t>(bf16) % kVec != 0 ||
        reinterpret_cast<std::uintptr_t>(f32) % kVec != 0) {
        throw std::invalid_argument(
            "PeerMailbox: an exchange carries whole, aligned 16-byte vectors within one slot");
    }
    const std::size_t offset = static_cast<std::size_t>(slot) * set.slot_bytes;
    const std::size_t lane_base =
        static_cast<std::size_t>(slot) * static_cast<std::size_t>(set.lanes);
    const std::size_t flag_slot = lane_base * detail::kPeerFlagStride;
    constexpr int kVecsPerLane  = detail::kPeerPipelinedVecsPerLane;
    constexpr int kThreads      = detail::kPeerPipelinedThreads;
    const int blocks = detail::peer_pipelined_blocks(bytes / kVec, kVecsPerLane, kThreads);
    const detail::PeerPair pair{
        static_cast<detail::PeerVec*>(bf16), static_cast<detail::PeerVec*>(f32),
        static_cast<int>(bf16_bytes / kVec), static_cast<int>(f32_bytes / kVec)};
    const auto launch = [&](auto tuning) {
        constexpr int kRanges     = decltype(tuning.prefetch)::kRanges;
        const int prefetch_blocks = take_l2_hint(l2_hint_[rank], blocks, kThreads, tuning);
        detail::launch_maybe_dependent(
            release_dependents_, dim3(blocks + prefetch_blocks), dim3(kThreads), 0, stream,
            detail::peer_exchange_pipelined_pair_kernel<kVecsPerLane, kRanges>, pair,
            reinterpret_cast<detail::PeerVec*>(set.payload[rank] + offset),
            set.flags[rank] + flag_slot,
            reinterpret_cast<const detail::PeerVec*>(set.payload[1 - rank] + offset),
            set.flags[1 - rank] + flag_slot, set.device_words[rank] + lane_base, hang_, tuning);
    };
    if (l2_hint_[rank].count > detail::kPeerPrefetchRangesNarrow) {
        ++wide_prefetch_launches_;
        launch(pipelined_tuning<detail::kPeerPrefetchRanges>(release_dependents_));
    } else {
        launch(pipelined_tuning<detail::kPeerPrefetchRangesNarrow>(release_dependents_));
    }
    CUDA_CHECK(cudaGetLastError());
}

void PeerMailbox::enqueue_message(int rank, int slot, bool sends,
                                  std::span<const PeerMessageRange> ranges,
                                  cudaStream_t stream) const {
    static_assert(kMessageRanges == detail::kPeerMessageRanges);
    static_assert(kMessageBytes == detail::kPeerMessageBytes);
    if (rank < 0 || rank > 1 || slot < 0 || slot >= slots_ || ranges.size() > kMessageRanges) {
        throw std::invalid_argument("PeerMailbox: rank, slot or message range count out of range");
    }
    detail::PeerMessage message{};
    message.sends              = sends;
    message.release_dependents = release_dependents_;
    std::size_t total          = 0;
    for (const PeerMessageRange& range : ranges) {
        if (range.data == nullptr || range.bytes % sizeof(std::uint32_t) != 0 ||
            reinterpret_cast<std::uintptr_t>(range.data) % sizeof(std::uint32_t) != 0) {
            throw std::invalid_argument("PeerMailbox: a message carries whole, aligned words");
        }
        message.data[message.ranges] = static_cast<std::uint32_t*>(range.data);
        message.words[message.ranges] =
            static_cast<std::int32_t>(range.bytes / sizeof(std::uint32_t));
        ++message.ranges;
        total += range.bytes;
    }
    const SlotSet& set = sets_[0];
    if (total == 0 || total > kMessageBytes || total > set.slot_bytes) {
        throw std::invalid_argument("PeerMailbox: a message is empty or exceeds one warp lane");
    }
    const std::size_t offset = static_cast<std::size_t>(slot) * set.slot_bytes;
    const std::size_t lane_base =
        static_cast<std::size_t>(slot) * static_cast<std::size_t>(set.lanes);
    const std::size_t flag_slot = lane_base * detail::kPeerFlagStride;
    const auto vecs             = static_cast<int>(aligned_vecs(total));
    detail::launch_maybe_dependent(
        release_dependents_, dim3(1), dim3(32), 0, stream, detail::peer_message_kernel, message,
        reinterpret_cast<detail::PeerVec*>(set.payload[rank] + offset), set.flags[rank] + flag_slot,
        reinterpret_cast<const detail::PeerVec*>(set.payload[1 - rank] + offset),
        set.flags[1 - rank] + flag_slot, set.device_words[rank] + lane_base, hang_, vecs);
}

void PeerMailbox::reserve_gather(std::size_t bytes) {
    if (gather_.bytes != 0) { throw std::logic_error("PeerMailbox: gather already reserved"); }
    if (bytes == 0) { return; }
    const std::size_t payload = aligned(bytes);
    const auto lanes = div_up(aligned_vecs(payload), std::size_t{detail::kPeerGatherLaneVecs});
    if (aligned_vecs(payload) > static_cast<std::size_t>(std::numeric_limits<int>::max() / 2)) {
        throw std::invalid_argument("PeerMailbox: gather too large");
    }
    const ScopedDevice scope;
    allocate_slab(gather_.slab, payload + lanes * detail::kPeerFlagStride * sizeof(std::uint32_t));
    gather_.payload = static_cast<std::uint8_t*>(gather_.slab->data());
    gather_.flags   = reinterpret_cast<std::uint32_t*>(gather_.payload + payload);
    for (int rank = 0; rank < 2; ++rank) {
        ScopedDevice::set(devices_[rank]);
        gather_.device_words[rank] = allocate_words(lanes);
    }
    gather_.bytes = payload;
}

namespace {
bool whole_vecs(const void* data, std::size_t bytes) {
    return bytes != 0 && bytes % sizeof(detail::PeerVec) == 0 &&
           reinterpret_cast<std::uintptr_t>(data) % sizeof(detail::PeerVec) == 0;
}
} // namespace

void PeerMailbox::enqueue_gather_publish(const void* block, std::size_t bytes,
                                         cudaStream_t stream) const {
    if (!whole_vecs(block, bytes) || bytes > gather_.bytes) {
        throw std::invalid_argument(
            "PeerMailbox: a gather carries whole, aligned 16-byte vectors within its reservation");
    }
    const auto vecs = static_cast<std::int32_t>(aligned_vecs(bytes));
    detail::launch_maybe_dependent(
        release_dependents_, dim3(div_up(vecs, detail::kPeerGatherLaneVecs)),
        dim3(detail::kPeerGatherThreads), 0, stream, detail::peer_gather_publish_kernel,
        static_cast<const detail::PeerVec*>(block),
        reinterpret_cast<detail::PeerVec*>(gather_.payload), gather_.flags, gather_.device_words[1],
        vecs);
}

void PeerMailbox::enqueue_gather_rows(const void* own, std::size_t own_bytes,
                                      std::size_t peer_bytes, std::size_t columns, void* out,
                                      cudaStream_t stream) const {
    if (!whole_vecs(own, own_bytes) || !whole_vecs(out, peer_bytes) || columns == 0 ||
        columns * peer_bytes > gather_.bytes ||
        columns * (own_bytes + peer_bytes) / sizeof(detail::PeerVec) >
            static_cast<std::size_t>(std::numeric_limits<int>::max() / 2)) {
        throw std::invalid_argument(
            "PeerMailbox: a gather carries whole, aligned 16-byte vectors within its reservation");
    }
    detail::PeerGatherRows gather{
        .own       = static_cast<const detail::PeerVec*>(own),
        .payload   = reinterpret_cast<const detail::PeerVec*>(gather_.payload),
        .out       = static_cast<detail::PeerVec*>(out),
        .flags     = gather_.flags,
        .epochs    = gather_.device_words[0],
        .hang      = hang_,
        .own_rows  = static_cast<std::int32_t>(aligned_vecs(own_bytes)),
        .peer_rows = static_cast<std::int32_t>(aligned_vecs(peer_bytes)),
        .columns   = static_cast<std::int32_t>(columns),
        .lanes     = 0,
    };
    gather.lanes         = div_up(gather.peer_rows * gather.columns, detail::kPeerGatherLaneVecs);
    const int own_blocks = div_up(gather.own_rows * gather.columns, detail::kPeerGatherLaneVecs);
    detail::launch_maybe_dependent(release_dependents_, dim3(gather.lanes + own_blocks),
                                   dim3(detail::kPeerGatherThreads), 0, stream,
                                   detail::peer_gather_rows_kernel, gather);
}

bool PeerMailbox::hang_reported() const noexcept {
    return *static_cast<volatile const std::uint32_t*>(hang_) != 0;
}

void PeerMailbox::report_hang() noexcept { *static_cast<volatile std::uint32_t*>(hang_) = 1u; }

namespace {
struct WideL2Prefetch {
    const void* data[kL2PrefetchKernelRanges]    = {};
    std::uint32_t bytes[kL2PrefetchKernelRanges] = {};
    int ranges                                   = 0;
};

// Worker w issues chunks w, w + workers, ... of every range (detail::peer_prefetch_l2's loop).
__global__ void l2_prefetch_kernel(WideL2Prefetch prefetch) {
    const std::uint64_t worker  = static_cast<std::uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const std::uint64_t workers = static_cast<std::uint64_t>(gridDim.x) * blockDim.x;
    for (int r = 0; r < prefetch.ranges; ++r) {
        const auto* base = static_cast<const std::uint8_t*>(prefetch.data[r]);
        for (std::uint64_t offset = worker * detail::kPeerPrefetchChunk; offset < prefetch.bytes[r];
             offset += workers * detail::kPeerPrefetchChunk) {
            const auto bytes = static_cast<std::uint32_t>(
                min(static_cast<std::uint64_t>(detail::kPeerPrefetchChunk),
                    prefetch.bytes[r] - offset));
            asm volatile("cp.async.bulk.prefetch.L2.global [%0], %1;" ::"l"(base + offset),
                         "r"(bytes)
                         : "memory");
        }
    }
}
} // namespace

void l2_prefetch(std::span<const PeerL2Range> ranges, cudaStream_t stream) {
    WideL2Prefetch prefetch{};
    std::uint64_t chunks = 0;
    for (const PeerL2Range& range : ranges) {
        if (prefetch.ranges == kL2PrefetchKernelRanges) { break; }
        const auto begin           = reinterpret_cast<std::uintptr_t>(range.data);
        const std::uintptr_t first = (begin + 15u) & ~std::uintptr_t{15};
        const std::uintptr_t last  = (begin + range.bytes) & ~std::uintptr_t{15};
        if (range.data == nullptr || last <= first) { continue; }
        const std::size_t bytes         = std::min<std::size_t>(last - first, std::size_t{1} << 30);
        prefetch.data[prefetch.ranges]  = reinterpret_cast<const void*>(first);
        prefetch.bytes[prefetch.ranges] = static_cast<std::uint32_t>(bytes);
        chunks += (bytes + detail::kPeerPrefetchChunk - 1) / detail::kPeerPrefetchChunk;
        ++prefetch.ranges;
    }
    if (prefetch.ranges == 0) { return; }
    constexpr int kThreads = 256;
    const auto blocks      = static_cast<int>(
        std::min<std::uint64_t>((chunks + kThreads - 1) / kThreads,
                                     static_cast<std::uint64_t>(detail::kPeerPrefetchMaxBlocks)));
    l2_prefetch_kernel<<<blocks, kThreads, 0, stream>>>(prefetch);
    CUDA_CHECK(cudaGetLastError());
}

} // namespace ninfer::ops
