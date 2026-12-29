#pragma once

// The output head of a generation Engine: every rank's vocabulary rows in split BF16 planes
// (ops/split_bf16.h) and their screen (ops/m5_head_screen.h).
//
// The planes are the head's only copy on the devices. A verification and a proposal read the
// screen, the upper 8 of the planes' 12 bits, for a bound of every logit, and both planes for the
// rows that the sampler or the argmax can read (TextContext::leading_logits). Those logits are
// ops::head_f32's bits, and no other row could be read: the others hold -inf. At tp 2 rank 1 hands
// its rows over as a short list in pinned memory instead of its half of the logits.
//
// Calls that need every logit score every row from the planes: a prompt's last column, the drafts'
// stated probabilities, more than `columns` columns. So does a round with penalties, a token mask
// or validation, whose choice can lie past the unadjusted leaders: its host side raises `every`.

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
    std::int32_t columns = 0;            // the most columns of a screened call
    std::int32_t* every  = nullptr;      // host-pinned: this round needs every logit
    void* exchange       = nullptr;      // host-pinned, tp 2: rank 1's rows
};

class HeadScreen {
public:
    // Screens of rank 0's output head `head0` and, at tp 2, rank 1's `head1`: split planes, which
    // must outlive the screen, for calls of up to `columns` columns (at most
    // ops::kHeadScreenColumns are screened).
    HeadScreen(std::int32_t columns, const Weight& head0, DeviceContext& rank0,
               const Weight* head1 = nullptr, DeviceContext* rank1 = nullptr);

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
