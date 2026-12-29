#pragma once

// L2 prefetch hints for the tp 2 decode exchanges of the Mistral 5 forward.
//
// A captured tp 2 decode exchange waits on PCIe with its device's DRAM idle, and the GEMM after
// it streams weights that depend on nothing the exchange produces. Before the block's mixer and
// FFN exchanges (X0, X2) the forward names the leading rows of the weights that come next
// (execution/forward/prefetch.h); the exchange prefetches them into L2 from blocks of its own
// (ops::PeerMailbox::set_l2_prefetch). Hints change no result bit: they move no data the forward
// reads.

#include "core/device.h"
#include "core/weight.h"
#include "ninfer/ops/allreduce.h"
#include "ninfer/ops/peer_mailbox.h"

#include <array>
#include <cstddef>
#include <vector>

namespace ninfer::models::mistral5::execution {

// One rank's hint: at most PeerMailbox::kL2PrefetchRanges ranges.
using ExchangePrefetch = std::vector<ops::PeerL2Range>;

// Bytes of `w` one row occupies in the family's dense formats (BF16, its split planes with their
// row records, MXFP8 G32 in BlockScaleK32 with its scales); 0 otherwise.
[[nodiscard]] std::size_t prefetch_row_bytes(const Weight& w) noexcept;

// Appends the ranges holding the leading whole rows of `w` that fit `bytes`, one for each of its
// planes; returns their bytes (0 for another format).
std::size_t append_prefetch_prefix(const Weight& w, std::size_t bytes, ExchangePrefetch& out);

// Appends the leading whole rows that fit `bytes` of the plane at `w.qdata` alone (the high plane
// of split BF16 planes); returns their bytes.
std::size_t append_prefetch_codes(const Weight& w, std::size_t bytes, ExchangePrefetch& out);

// Half the L2 of `device` (0 for a device it cannot read).
[[nodiscard]] std::size_t half_l2_bytes(int device);

// The prefetch budget of the mailbox a captured exchange of `exchange_bytes` would take, 0 when
// there is none (eager, staged, prefetch off).
[[nodiscard]] std::size_t exchange_prefetch_budget(const ops::PeerEvents& events,
                                                   const ExecutionContext& execution,
                                                   std::size_t exchange_bytes);

// Hands `hint[r]` to that mailbox for rank r's next exchange. No-op without one.
void stage_exchange_prefetch(const ops::PeerEvents& events, const ExecutionContext& execution,
                             std::size_t exchange_bytes,
                             const std::array<ExchangePrefetch, 2>& hint);

} // namespace ninfer::models::mistral5::execution
