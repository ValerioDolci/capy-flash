#pragma once

// ninfer::ops::detail - compile-time dispatch of the routed-expert Ops over kMoeGeometries
// (include/ninfer/ops/moe_geometry.h): a launch names its kernel instance by the index of the
// registered geometry it runs.

#include "ninfer/ops/moe_geometry.h"

#include <cstddef>
#include <type_traits>
#include <utility>

namespace ninfer::ops::detail {

// Calls launch(std::integral_constant<std::size_t, i>{}) for the first registered geometry i that
// satisfies `match` and returns true; returns false when none does.
template <class Match, class Launch>
bool visit_moe_geometry(Match&& match, Launch&& launch) {
    return [&]<std::size_t... I>(std::index_sequence<I...>) {
        return ((match(kMoeGeometries[I]) &&
                 (launch(std::integral_constant<std::size_t, I>{}), true)) ||
                ...);
    }(std::make_index_sequence<kMoeGeometries.size()>{});
}

} // namespace ninfer::ops::detail
