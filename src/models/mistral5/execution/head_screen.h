#pragma once

// The 2-bit screen of the output head for MTP verifications (EngineOptions head_screen).
//
// A verification reads the whole BF16 head for logits of which the sampler uses the first 20 of a
// column. With the screen each rank reads an eighth of its vocabulary rows' bytes, then the BF16
// weights of the rows that can lead (ops::head_f32_screened): those logits are head_f32's bits, the
// others read -inf. At tp 2 rank 1 hands its rows over as a short list in pinned memory instead of
// its half of the logits.
//
// Every other head call (prompt, proposals, a verification of more than kHeadScreenColumns
// columns) scores every row as without the screen. So does a round with penalties, a token mask or
// validation, whose choice can lie past the first 20: its host side raises `every`.

#include "core/arena.h"
#include "core/device.h"
#include "core/weight.h"
#include "ninfer/ops/m5_head_screen.h"

#include <array>
#include <cstddef>
#include <cstdint>
#include <memory>

namespace ninfer::models::mistral5::execution {

struct HeadScreenView {
    std::array<ops::HeadScreen, 2> rank; // the rank's vocabulary rows (tp 1: the first only)
    std::int32_t* every = nullptr;       // host-pinned: this round needs every logit
    void* exchange      = nullptr;       // host-pinned, tp 2: rank 1's rows
};

class HeadScreen {
public:
    // Screens of rank 0's output head `head0` and, at tp 2, rank 1's `head1`, both BF16 [rows, K]
    // and borrowed.
    HeadScreen(const Weight& head0, DeviceContext& rank0, const Weight* head1 = nullptr,
               DeviceContext* rank1 = nullptr);

    [[nodiscard]] const HeadScreenView& view() const noexcept { return view_; }

    // Whether the next round needs every logit (between rounds only).
    void set_every(bool every) noexcept { *view_.every = every ? 1 : 0; }

private:
    struct HostFree {
        void operator()(void* p) const noexcept { (void)cudaFreeHost(p); }
    };

    std::array<DeviceBuffer, 2> storage_;
    std::unique_ptr<void, HostFree> pinned_;
    HeadScreenView view_;
};

} // namespace ninfer::models::mistral5::execution
