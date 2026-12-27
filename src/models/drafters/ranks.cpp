#include "models/drafters/ranks.h"

#include "core/device.h"
#include "core/settled_copy.h"
#include "ninfer/ops/linear.h"
#include "ninfer/ops/tp2/linear.h"

namespace ninfer::models::drafters {

Tensor Ranks::buffer(int r, DType dtype, std::initializer_list<std::int32_t> shape) {
    std::size_t elements = 1;
    for (const auto d : shape) { elements *= static_cast<std::size_t>(d); }
    const std::size_t bytes = elements * (dtype == DType::BF16 ? 2 : 4);
    Memory& own             = memory_[at(r)];
    own.buffers.push_back(std::make_unique<DeviceBuffer>(bytes));
    own.bytes += bytes;
    return Tensor(own.buffers.back()->p, dtype, shape);
}

void Ranks::reserve_workspace(int r, std::size_t bytes) {
    memory_[at(r)].work     = std::make_unique<WorkspaceArena>(bytes);
    memory_[at(r)].reserved = bytes;
}

void Ranks::reset() const {
    for (int r = 0; r < width_; ++r) { work(r).reset(); }
}

void Ranks::synchronize() const {
    each([&](int r) { CUDA_CHECK(cudaStreamSynchronize(stream(r))); });
}

void Ranks::write_word(const PerRank<Tensor>& word, std::int32_t value) const {
    each([&](int r) {
        CUDA_CHECK(cudaStreamSynchronize(stream(r)));
        copy_to_device(word[at(r)].data, &value, 4);
    });
}

void Ranks::project_rows(const PerRank<Tensor>& x, PerRank<const LinearParameters*> weight,
                         PerRank<Tensor>& out) const {
    if (width_ == 1) {
        const ScopedCurrentDevice scope(ranks_[0].device);
        ops::linear(x[0], weight[0]->weight, out[0], weight[0]->policy, work(0), stream(0));
        return;
    }
    PerRank<Tensor> staging;
    each([&](int r) {
        staging[at(r)] = work(r).alloc(DType::BF16, {out[at(r)].ne[0], out[at(r)].ne[1]});
    });
    ops::linear_row_parallel(x, {weight[0]->weight, weight[1]->weight}, out, staging,
                             weight[0]->policy, {&work(0), &work(1)}, *tp_.execution, *tp_.events);
}

void Ranks::sum(PerRank<Tensor>& values) const {
    if (width_ == 1) { return; }
    PerRank<Tensor> staging;
    each([&](int r) {
        const Tensor& v = values[at(r)];
        staging[at(r)]  = work(r).alloc(DType::FP32, {v.ne[0], v.ne[1], v.ne[2], v.ne[3]});
    });
    ops::allreduce_sum_f32(values, staging, nullptr, *tp_.execution, *tp_.events);
}

} // namespace ninfer::models::drafters
