#include "models/lora/parameters.h"

#include "core/device.h"
#include "core/device_scope.h"
#include "models/lora/lora.h"

#include <cstdint>
#include <limits>
#include <stdexcept>

namespace ninfer::models::lora {
namespace {

std::int32_t extent(std::uint64_t value) {
    if (value > std::uint64_t(std::numeric_limits<std::int32_t>::max())) {
        throw std::overflow_error("model dimension exceeds the Tensor integer domain");
    }
    return static_cast<std::int32_t>(value);
}

} // namespace

std::vector<std::vector<LoraParameters>> upload_lora(const Lora& lora, std::size_t rank,
                                                     std::size_t layer_count, const void* weights,
                                                     DeviceBuffer& storage) {
    const auto& layers = lora.ranks.at(rank);
    if (layers.size() != layer_count) {
        throw std::logic_error("the LoRA adapter is not sharded for this rank");
    }
    cudaPointerAttributes where{};
    CUDA_CHECK(cudaPointerGetAttributes(&where, weights));
    const ScopedCurrentDevice scope(where.device);
    // A rank can hold nothing: an adapter of one shared expert sits on the other one.
    if (const std::size_t bytes = lora.rank_bytes(rank)) { storage = DeviceBuffer(bytes); }
    std::size_t offset = 0;
    const auto upload  = [&](const LoraMatrix& matrix) {
        const std::size_t bytes = matrix.values.size() * sizeof(std::uint16_t);
        storage.copy_from_host(matrix.values.data(), bytes, offset);
        ops::SingleProjectionWeight out; // A16Only
        Weight& w       = out.weight;
        w.payload       = static_cast<const std::byte*>(storage.p) + offset;
        w.payload_bytes = bytes;
        w.qtype         = QType::BF16;
        w.layout        = QuantLayout::Contiguous;
        w.ndim          = 2;
        w.n = w.shape[0] = w.padded_shape[0] = extent(matrix.rows);
        w.k = w.shape[1] = w.padded_shape[1] = extent(matrix.columns);
        w.qdata                              = w.payload;
        offset += Lora::device_bytes(matrix);
        return out;
    };
    std::vector<std::vector<LoraParameters>> out(layers.size());
    for (std::size_t l = 0; l < layers.size(); ++l) {
        out[l].resize(layers[l].size());
        for (std::size_t g = 0; g < layers[l].size(); ++g) {
            const auto& group = layers[l][g];
            if (group.present()) { out[l][g] = {upload(group.a), upload(group.b)}; }
        }
    }
    return out;
}

} // namespace ninfer::models::lora
