#pragma once

// The forward's construction and the operands every block uses: the bound Parameters'
// FFN kinds, the residual buffers, the per-rank Linear, the row copies and the teacher-forcing
// taps.
//
// Member definitions of TextForward (text_forward.h), included only by text_forward.cpp, which
// instantiates them for execution and for planning.

#include "models/qwen3_5/execution/text_forward.h"
#include "core/device.h"
#include "core/device_scope.h"
#include "ninfer/ops/copy_rows.h"
#include "models/qwen3_5/execution/tp2/exchange_prefetch.h"
#include "models/qwen3_5/execution/tp2/gdn_gating_overlap.h"
#include "ninfer/ops/l2_preload.h"
#include "ninfer/ops/linear.h"
#include "ninfer/ops/residual_add.h"
#include "ninfer/ops/residual_f32.h"

#include <algorithm>
#include <cstddef>
#include <optional>
#include <stdexcept>
#include <string>
#include <variant>

namespace ninfer::models::qwen3_5::execution {

template <class Arena>
TextForward<Arena>::TextForward(const TextConfig& config, std::array<Rank, 2> ranks, int width,
                                ForwardCollectives collectives, std::int32_t first,
                                std::int32_t last)
    : config_(config), r_(ranks), width_(width), tp_(collectives), first_(first), last_(last) {
    if (first_ <= 0 || last_ < first_) {
        throw std::invalid_argument("Text forward column interval is invalid");
    }
    if (width_ != 1 && width_ != 2) {
        throw std::invalid_argument("Text forward width must be 1 or 2");
    }
    if (r_[0].columns.replay_records != nullptr && r_[0].columns.prefill) {
        throw std::invalid_argument("Text forward speculative records require a decode window");
    }
    for (int r = 0; r < width_; ++r) {
        const Rank& rank = r_[static_cast<std::size_t>(r)];
        if (rank.config == nullptr || rank.parameters == nullptr || rank.work == nullptr ||
            !rank.parameters->qwen4 ||
            rank.parameters->qwen4->layers.size() != config_.layer_types.size()) {
            throw std::invalid_argument("Text forward rank " + std::to_string(r) +
                                        " has no Text forward Parameters");
        }
    }
    if constexpr (kExecute) {
        if (width_ == 2 &&
            (tp_.execution == nullptr || tp_.events == nullptr || tp_.execution->tp != 2)) {
            throw std::invalid_argument("Text forward at tp 2 has no collectives");
        }
    }
    for (std::size_t layer = 0; layer < config_.layer_types.size(); ++layer) {
        require_ffn(block_ffns(layer), "text/layers/" + std::to_string(layer));
    }
}

template <class Arena>
std::array<const Qwen4FfnParameters*, 2> TextForward<Arena>::block_ffns(std::size_t layer) const {
    return {&qwen4(0).layers[layer].ffn, width_ == 2 ? &qwen4(1).layers[layer].ffn : nullptr};
}

template <class Arena>
void TextForward<Arena>::require_ffn(std::array<const Qwen4FfnParameters*, 2> ffn,
                                     const std::string& name) const {
    int holders = 0;
    for (int r = 0; r < width_; ++r) {
        const auto* moe = std::get_if<Qwen4MoeParameters>(ffn[at(r)]);
        if ((moe != nullptr) != moe_ffn()) {
            throw std::invalid_argument(name + ": the FFN parameters differ from the config's "
                                               "FFN kind");
        }
        holders += moe != nullptr && moe->shared ? 1 : 0;
    }
    if (moe_ffn() && holders != 1) {
        throw std::invalid_argument(name + ": the shared expert must be held by exactly one rank");
    }
}

template <class Arena>
auto TextForward<Arena>::wide_buffers(RankTensors& wide_out, std::int32_t T) -> RankTensors {
    RankTensors out;
    if constexpr (kExecute) {
        for (int r = 0; r < width_; ++r) {
            Tensor& w = wide_out[at(r)];
            if (w.dtype != DType::BF16 || w.ne[0] != wide_rows() ||
                w.numel() != static_cast<std::int64_t>(wide_rows()) * T || !w.is_contiguous() ||
                w.data == nullptr) {
                throw std::invalid_argument(
                    "Qwen4Exp wide residual output must be BF16 [S*H,T] on every rank");
            }
            out[at(r)] = w.view({wide_rows(), T});
        }
    } else {
        (void)wide_out;
        (void)T;
    }
    return out;
}

template <class Arena>
Qwen4Taps* TextForward<Arena>::prompt_taps(std::int32_t layer) const {
    if constexpr (kExecute) {
        const ForwardRuntime* runtime = state(0).runtime;
        if (c(0).prefill && runtime != nullptr && runtime->taps != nullptr &&
            runtime->taps->wants(layer)) {
            return runtime->taps;
        }
    } else {
        (void)layer;
    }
    return nullptr;
}

template <class Arena>
void TextForward<Arena>::capture_taps(Qwen4Taps& taps, std::int32_t layer, const RankTensors& x) {
    std::optional<ScopedCurrentDevice> rank0;
    if (width_ == 2) { rank0.emplace(r_[0].device); }
    taps.capture(layer, x[0], c(0).first_position, s(0));
    if (width_ == 2) { taps.compare_ranks(layer, x[0], x[1], s(0), s(1)); }
}

template <class Arena>
void TextForward<Arena>::linear(int r, const Tensor& x, const LinearParameters& p, Tensor& out,
                                cudaStream_t stream) {
    if constexpr (kExecute) {
        ops::linear(x, p.weight, out, p.policy, work(r), stream);
    } else {
        (void)stream;
        reserve(
            ops::linear_workspace_capacity_bytes(p.weight.qtype, p.weight.n, p.weight.k, p.policy,
                                                 first_, last_) +
                ops::linear_optional_workspace_bytes(p.weight.qtype, p.weight.n, p.weight.k, last_),
            r);
    }
}

template <class Arena>
void TextForward<Arena>::lora_add(int r, const Tensor& x, const LoraParameters* p, Tensor& out) {
    if (p == nullptr || !p->present()) { return; }
    const std::int32_t T    = kExecute ? x.ne[1] : last_;
    const std::int32_t wide = std::min(T, kLoraSliceColumns);
    auto scope              = work(r).scope();
    Tensor u                = work(r).alloc(DType::BF16, {p->a.weight.n, wide});
    Tensor d                = work(r).alloc(DType::BF16, {p->b.weight.n, wide});
    if constexpr (kExecute) {
        for (std::int32_t first = 0; first < T; first += wide) {
            const std::int32_t n = std::min(wide, T - first);
            Tensor un = u.slice(1, 0, n), dn = d.slice(1, 0, n);
            Tensor target = out.slice(1, first, n);
            linear(r, x.slice(1, first, n), p->a, un);
            linear(r, un, p->b, dn);
            if (out.dtype == DType::FP32) {
                ops::residual_accumulate_f32(dn, target, s(r));
            } else {
                ops::residual_add(dn, target, s(r));
            }
        }
    } else {
        linear(r, x, p->a, u);
        linear(r, u, p->b, d);
    }
}

template <class Arena>
void TextForward<Arena>::copy_rows(const Tensor& source, std::int32_t row0, std::int32_t rows,
                                   const Tensor& destination, cudaStream_t stream) {
    if constexpr (kExecute) {
        const std::size_t element  = dtype_size(source.dtype);
        const std::int64_t columns = source.numel() / source.ne[0];
        // A kernel, not a memcpy node: cudaGraphExecUpdate can reject the 2-D memcpy.
        ops::copy_rows(
            destination.data,
            static_cast<const std::byte*>(source.data) + static_cast<std::size_t>(row0) * element,
            static_cast<std::size_t>(source.ne[0]) * element,
            static_cast<std::size_t>(rows) * element, static_cast<std::size_t>(columns), stream);
    }
}

template <class Arena>
Tensor TextForward<Arena>::split_rows(const Tensor& source, std::int32_t row0, std::int32_t rows,
                                      const Tensor& destination, cudaStream_t stream) {
    if constexpr (kExecute) {
        if (source.numel() / source.ne[0] == 1) {
            Tensor view = destination;
            view.data   = static_cast<std::byte*>(source.data) +
                        static_cast<std::size_t>(row0) * dtype_size(source.dtype);
            return view;
        }
    }
    copy_rows(source, row0, rows, destination, stream);
    return destination;
}

template <class Arena>
void TextForward<Arena>::split_parts(const Tensor& source, std::span<Tensor> parts,
                                     cudaStream_t stream) {
    if constexpr (kExecute) {
        const std::size_t element  = dtype_size(source.dtype);
        const std::int64_t columns = source.numel() / source.ne[0];
        std::array<ops::RowPart, ops::kMaxRowParts> blocks{};
        if (parts.size() > blocks.size()) {
            throw std::logic_error("Text forward: too many row blocks in one split");
        }
        std::size_t row0 = 0;
        for (std::size_t p = 0; p < parts.size(); ++p) {
            const auto rows = static_cast<std::size_t>(parts[p].ne[0]);
            if (columns == 1) {
                parts[p].data = static_cast<std::byte*>(source.data) + row0 * element;
            }
            blocks[p] = {parts[p].data, rows * element};
            row0 += rows;
        }
        if (columns == 1) { return; }
        ops::split_rows(std::span(blocks).first(parts.size()), source.data,
                        static_cast<std::size_t>(source.ne[0]) * element,
                        static_cast<std::size_t>(columns), stream);
    } else {
        (void)source, (void)parts, (void)stream;
    }
}

template <class Arena>
bool TextForward<Arena>::can_branch(std::initializer_list<const LinearParameters*> linears) const {
    if constexpr (kExecute) {
        const std::int32_t T = columns();
        if (width_ != 2 || tp_.gating == nullptr || c(0).prefill || T > kBranchMaxColumns) {
            return false;
        }
        // An adapter's products take scratch, on either stream.
        if (parameters(0).adapted || parameters(1).adapted) { return false; }
        return std::all_of(linears.begin(), linears.end(), [&](const LinearParameters* p) {
            const Weight& w = p->weight;
            return ops::linear_workspace_capacity_bytes(w.qtype, w.n, w.k, p->policy, T, T) == 0 &&
                   ops::linear_optional_workspace_bytes(w.qtype, w.n, w.k, T) == 0;
        });
    } else {
        (void)linears;
        return false;
    }
}

template <class Arena>
cudaStream_t TextForward<Arena>::follow_main(int r) {
    const std::size_t i = at(r);
    const ScopedCurrentDevice scope(r_[i].device);
    const cudaStream_t side = tp_.gating->side.dev[i]->stream;
    CUDA_CHECK(cudaEventRecord(tp_.gating->fork[i], s(r)));
    CUDA_CHECK(cudaStreamWaitEvent(side, tp_.gating->fork[i], 0));
    return side;
}

template <class Arena>
cudaStream_t TextForward<Arena>::fork_branch(int r) {
    const std::size_t i = at(r);
    if (branched_[i]) { throw std::logic_error("Text forward: rank has an open decode branch"); }
    const cudaStream_t side = follow_main(r);
    branched_[i]            = true;
    return side;
}

template <class Arena>
void TextForward<Arena>::close_branch(int r) {
    const std::size_t i = at(r);
    const ScopedCurrentDevice scope(r_[i].device);
    CUDA_CHECK(cudaEventRecord(tp_.gating->join[i], tp_.gating->side.dev[i]->stream));
    preloading_[i] = false;
}

template <class Arena>
void TextForward<Arena>::join_branch(int r) {
    const std::size_t i = at(r);
    if (!branched_[i]) { return; }
    const ScopedCurrentDevice scope(r_[i].device);
    CUDA_CHECK(cudaStreamWaitEvent(s(r), tp_.gating->join[i], 0));
    branched_[i] = false;
}

template <class Arena>
void TextForward<Arena>::preload(int r, const LinearParameters& p) {
    if constexpr (kExecute) {
        if (!has_hc() || !can_branch({})) { return; }
        // Loads in flight of kPreloadBlocks blocks: about half of DRAM bandwidth, which the narrow
        // kernels beside the preload leave unused.
        constexpr int kPreloadBlocks = 12;
        ExchangePrefetch rows;
        append_prefetch_rows(p.weight, 0, p.weight.n, rows, PrefetchFormats::HyperConnection);
        std::array<ops::L2PreloadRange, ops::kL2PreloadMaxRanges> ranges{};
        const std::size_t count = std::min(rows.size(), ranges.size());
        if (count == 0) { return; }
        for (std::size_t n = 0; n < count; ++n) { ranges[n] = {rows[n].data, rows[n].bytes}; }
        const ScopedCurrentDevice scope(r_[at(r)].device);
        ops::l2_preload(std::span<const ops::L2PreloadRange>(ranges.data(), count), kPreloadBlocks,
                        follow_main(r));
        preloading_[at(r)] = true;
    } else {
        (void)r, (void)p;
    }
}

template <class Arena>
void TextForward<Arena>::prefetch_next_layer(int r) {
    if constexpr (kExecute) {
        const std::size_t i = at(r);
        if (next_layer_[i].empty()) { return; }
        const ScopedCurrentDevice scope(r_[i].device);
        ops::l2_prefetch(next_layer_[i], follow_main(r));
        next_layer_[i].clear();
        preloading_[i] = true;
    } else {
        (void)r;
    }
}

template <class Arena>
void TextForward<Arena>::join_preloads() {
    for (int r = 0; r < width_; ++r) {
        const std::size_t i = at(r);
        if (!preloading_[i]) { continue; }
        const ScopedCurrentDevice scope(r_[i].device);
        CUDA_CHECK(cudaEventRecord(tp_.gating->join[i], tp_.gating->side.dev[i]->stream));
        CUDA_CHECK(cudaStreamWaitEvent(s(r), tp_.gating->join[i], 0));
        preloading_[i] = false;
    }
}

} // namespace ninfer::models::qwen3_5::execution
