#pragma once

// The transports of the tp 2 Program's EAGER collectives (prefill), decided once at construction
// from the pair's peer access and from elastic indexer keys. Header-only and free of CUDA.
//
//   host_exchange  the pinned-host HostExchange carries every eager all-reduce: without peer
//                  access, and with elastic indexer keys: a prompt chunk's workspace is lent from
//                  the expert slots, then VMM memory, which a peer pull cannot read.
//   peer_lanes     ops::PeerLanes carry the split-phase sums over the direct peer copy: whenever
//                  there is no HostExchange.

namespace ninfer::models::mistral5::detail {

struct Tp2EagerTransport {
    bool host_exchange     = false;
    bool peer_lanes        = false;
    bool peer_lanes_direct = false;
};

[[nodiscard]] constexpr Tp2EagerTransport tp2_eager_transport(bool peer_access,
                                                              bool elastic_index) noexcept {
    Tp2EagerTransport t;
    t.host_exchange     = !peer_access || elastic_index;
    t.peer_lanes        = !t.host_exchange;
    t.peer_lanes_direct = !t.host_exchange;
    return t;
}

} // namespace ninfer::models::mistral5::detail
