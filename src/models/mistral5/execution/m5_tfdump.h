#pragma once

// Teacher-forcing dumps of the Mistral 5 forward in the tfdump/1 format (tools/ref_q4/tfdump.py)
// with the M5 taps, under one directory:
//
//   tokens.npy                    int64 [T]  the scored sequence
//   logits/pNNNNNN.npy            f32 [V]    output-head logits after consuming position N
//   hidden/LBB/pNNNNNN.npy        f32 [3*H]  the wide residual S after block BB, streams in order
//   hidden/final/pNNNNNN.npy      f32 [H]    x_final, the head's input
//   route/BBB.idx.npy, .w.npy     I32/f32 [R,k] the routed experts (ids increasing, weights in the
//                                 same order); route/rows.npy int64 [R]
//   topk/BBB.idx.npy              I32 [R,top_k] the indexer's selection (increasing, -1 after the
//                                 count); topk/rows.npy int64 [R]
//   taps/LBB/<name>.r<rank>.p<first>.npy  f32 [T, rows]  intermediates of the blocks chosen with
//                                 set_intermediates (ForwardTaps::intermediate), per call
//   meta.json
//
// A validation aid: the driver (tests/models/mistral5/m5_tf_driver.cpp) creates it; a Program
// wires it through its documented validation hooks. Each tap synchronizes its stream: eager runs
// only. flush() writes the stacked route/ and topk/ arrays.

#include "core/tensor.h"
#include "models/mistral5/execution/forward.h"

#include <cuda_runtime.h>

#include <cstdint>
#include <filesystem>
#include <map>
#include <memory>
#include <span>
#include <string>
#include <vector>

namespace ninfer::models::mistral5::execution {

class M5TfDump final : public ForwardTaps {
public:
    M5TfDump(std::filesystem::path directory, std::vector<bool> blocks);
    ~M5TfDump() override;

    [[nodiscard]] bool wants(std::int32_t block) const override;
    void hidden(std::int32_t block, const Tensor& streams, std::int32_t first_position,
                cudaStream_t stream) override;
    void route(std::int32_t block, const Tensor& ids, const Tensor& weights,
               std::int32_t first_position, cudaStream_t stream) override;
    void topk(std::int32_t block, const Tensor& selected, const Tensor& counts,
              std::int32_t first_position, cudaStream_t stream) override;
    void final_hidden(const Tensor& x, std::int32_t first_position, cudaStream_t stream) override;
    [[nodiscard]] bool wants_intermediates(std::int32_t block) const override;
    void intermediate(std::int32_t block, const char* name, int rank, const Tensor& tensor,
                      std::int32_t columns, std::int32_t first_position,
                      cudaStream_t stream) override;

    // The blocks whose intermediates are written under taps/ (none by default).
    void set_intermediates(std::vector<bool> blocks) { intermediates_ = std::move(blocks); }

    // The positions whose logits, hidden/LBB and hidden/final are written (empty: every one);
    // route/ and topk/ keep every row.
    void set_rows(std::vector<bool> rows) { rows_ = std::move(rows); }

    [[nodiscard]] bool wants_row(std::int32_t position) const;

    void write_tokens(std::span<const std::int32_t> tokens) const;
    // One position's logits FP32 [V] (host).
    void write_logits(std::span<const float> logits, std::int32_t position) const;
    // meta.json: producer ("capy-<commit>"), model, mode, prompt.
    void write_meta(const std::string& producer, const std::string& model, const std::string& mode,
                    const std::string& prompt) const;
    // Writes the stacked route/ and topk/ arrays gathered so far.
    void flush();

    [[nodiscard]] const std::filesystem::path& directory() const noexcept { return directory_; }

private:
    struct Rows {
        std::int32_t width = 0;
        std::vector<std::int64_t> positions;
        std::vector<std::int32_t> ids;
        std::vector<float> weights;
    };

    std::filesystem::path directory_;
    std::vector<bool> blocks_;
    std::vector<bool> intermediates_;
    std::vector<bool> rows_;
    std::map<std::int32_t, Rows> routes_;
    std::map<std::int32_t, Rows> selections_;
};

} // namespace ninfer::models::mistral5::execution
