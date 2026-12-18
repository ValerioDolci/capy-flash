// ninfer::ops - wide residual wrappers: validate the public contract, then launch.
#include "ninfer/ops/wide_residual.h"

#include "ops/common/validate.h"
#include "ops/wide_residual/launch.h"

#include <cmath>
#include <cstdint>
#include <stdexcept>
#include <string>
#include <vector>

namespace ninfer::ops {
namespace {

constexpr std::int32_t kMaxWidth = 16384;

void require(bool condition, const char* op, const std::string& message) {
    if (!condition) { throw std::invalid_argument(std::string(op) + ": " + message); }
}

bool is_shape(const Tensor& t, DType dtype, std::int32_t n0, std::int32_t n1 = 1,
              std::int32_t n2 = 1) {
    return t.dtype == dtype && t.data != nullptr && t.is_contiguous() && t.ne[0] == n0 &&
           t.ne[1] == n1 && t.ne[2] == n2 && t.ne[3] == 1;
}

bool aligned16(const Tensor& t) { return detail::aligned_to(t.data, 16); }

void require_streams(const Tensor& streams, const char* op) {
    require(streams.dtype == DType::FP32 && streams.data != nullptr && streams.is_contiguous() &&
                streams.ne[1] == 3 && streams.ne[3] == 1,
            op, "streams must be contiguous FP32 [H,3,T]");
    const std::int32_t width = streams.ne[0];
    require(width >= 8 && width <= kMaxWidth && width % 8 == 0, op,
            "H must be a multiple of 8 in [8, 16384]");
    require(streams.ne[2] >= 1, op, "T must be positive");
    require(aligned16(streams), op, "streams must be 16-byte aligned");
}

void require_logits(const Tensor& logits, const char* op, const char* name) {
    require(is_shape(logits, DType::FP32, 3), op,
            std::string(name) + " must be contiguous FP32 [3]");
}

} // namespace

void wide_residual_init(const Tensor& e, Tensor& streams, cudaStream_t stream) {
    constexpr const char* kOp = "wide_residual_init";
    require_streams(streams, kOp);
    const std::int32_t width  = streams.ne[0];
    const std::int32_t tokens = streams.ne[2];
    require(is_shape(e, DType::BF16, width, tokens), kOp, "e must be contiguous BF16 [H,T]");
    require(aligned16(e), kOp, "e must be 16-byte aligned");
    require(!detail::overlaps(e, streams), kOp, "streams must not overlap e");
    detail::wide_residual_init_launch(e, streams, stream);
}

void wide_residual_step(Tensor& streams, const Tensor* u0, const Tensor* u1, const WideWrite* write,
                        std::span<const WideRead> reads, float eps, cudaStream_t stream) {
    constexpr const char* kOp = "wide_residual_step";
    require_streams(streams, kOp);
    const std::int32_t width  = streams.ne[0];
    const std::int32_t tokens = streams.ne[2];
    require(std::isfinite(eps) && eps > 0.0F, kOp, "eps must be finite and positive");
    require(!reads.empty() && reads.size() <= detail::kWideResidualMaxReads, kOp,
            "there must be one or two reads");

    detail::WideResidualStepArgs args;
    args.streams = static_cast<float*>(streams.data);
    args.width   = width;
    args.tokens  = tokens;
    args.eps     = eps;
    args.reads   = static_cast<int>(reads.size());

    std::vector<const Tensor*> inputs;
    if (write == nullptr) {
        require(u0 == nullptr && u1 == nullptr, kOp, "u0 and u1 require a write");
    } else {
        require(u0 != nullptr, kOp, "a write requires u0");
        require_logits(write->write_logit, kOp, "write_logit");
        require_logits(write->retention_logit, kOp, "retention_logit");
        for (const Tensor* u : {u0, u1}) {
            if (u == nullptr) { continue; }
            require(is_shape(*u, DType::BF16, width, tokens) && aligned16(*u), kOp,
                    "u0 and u1 must be contiguous 16-byte aligned BF16 [H,T]");
            inputs.push_back(u);
        }
        inputs.push_back(&write->write_logit);
        inputs.push_back(&write->retention_logit);
        args.u0              = u0->data;
        args.u1              = u1 != nullptr ? u1->data : nullptr;
        args.write_logit     = static_cast<const float*>(write->write_logit.data);
        args.retention_logit = static_cast<const float*>(write->retention_logit.data);
    }
    for (std::size_t r = 0; r < reads.size(); ++r) {
        const WideRead& read = reads[r];
        require_logits(read.read_logit, kOp, "read_logit");
        require(is_shape(read.norm_weight, DType::BF16, width) && aligned16(read.norm_weight), kOp,
                "norm_weight must be contiguous 16-byte aligned BF16 [H]");
        require(is_shape(read.out, DType::BF16, width, tokens) && aligned16(read.out), kOp,
                "out must be contiguous 16-byte aligned BF16 [H,T]");
        inputs.push_back(&read.read_logit);
        inputs.push_back(&read.norm_weight);
        args.read_logit[r]  = static_cast<const float*>(read.read_logit.data);
        args.norm_weight[r] = read.norm_weight.data;
        args.out[r]         = read.out.data;
    }
    for (const Tensor* input : inputs) {
        require(!detail::overlaps(*input, streams), kOp, "inputs must not overlap streams");
    }
    for (std::size_t r = 0; r < reads.size(); ++r) {
        const Tensor& out = reads[r].out;
        require(!detail::overlaps(out, streams), kOp, "out must not overlap streams");
        for (const Tensor* input : inputs) {
            require(!detail::overlaps(out, *input), kOp, "out must not overlap an input");
        }
        for (std::size_t other = 0; other < r; ++other) {
            require(!detail::overlaps(out, reads[other].out), kOp, "outs must be disjoint");
        }
    }
    detail::wide_residual_step_launch(args, stream);
}

} // namespace ninfer::ops
