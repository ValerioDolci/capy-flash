#pragma once

// The transports of the tp 2 Program's EAGER collectives (prefill), decided once at construction
// from the pair's peer access (this Program has no elastic KV). Header-only and free of CUDA.
//
//   host_exchange  the pinned-host HostExchange carries every eager all-reduce: without peer
//                  access.
//   peer_lanes     ops::PeerLanes carry the split-phase sums over the direct peer copy: with peer
//                  access (and so no HostExchange).

namespace ninfer::models::mistral5::detail {

struct Tp2EagerTransport {
    bool host_exchange     = false;
    bool peer_lanes        = false;
    bool peer_lanes_direct = false;
};

[[nodiscard]] constexpr Tp2EagerTransport tp2_eager_transport(bool peer_access) noexcept {
    Tp2EagerTransport t;
    t.host_exchange     = !peer_access;
    t.peer_lanes        = peer_access;
    t.peer_lanes_direct = peer_access;
    return t;
}

} // namespace ninfer::models::mistral5::detail
