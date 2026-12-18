#include "models/mistral5/execution/m5_tfdump.h"

#include "core/device.h"

#include <algorithm>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <numeric>
#include <sstream>
#include <stdexcept>
#include <string_view>

namespace ninfer::models::mistral5::execution {
namespace {

float bf16_to_float(std::uint16_t bits) {
    const std::uint32_t word = static_cast<std::uint32_t>(bits) << 16U;
    float value;
    std::memcpy(&value, &word, sizeof(value));
    return value;
}

// .npy v1.0, little-endian, C order.
void write_npy(const std::filesystem::path& path, std::string_view descr,
               std::span<const std::size_t> shape, const void* data, std::size_t element_bytes) {
    std::ostringstream header;
    header << "{'descr': '" << descr << "', 'fortran_order': False, 'shape': (";
    std::size_t count = 1;
    for (std::size_t i = 0; i < shape.size(); ++i) {
        header << shape[i] << (shape.size() == 1 ? ",)" : (i + 1 == shape.size() ? ")" : ", "));
        count *= shape[i];
    }
    header << ", }";
    std::string text           = header.str();
    const std::size_t unpadded = 10 + text.size() + 1;
    text.append((64 - unpadded % 64) % 64, ' ');
    text.push_back('\n');
    std::filesystem::create_directories(path.parent_path());
    std::ofstream out(path, std::ios::binary);
    if (!out) { throw std::runtime_error("tfdump: cannot write " + path.string()); }
    const char magic[] = {'\x93', 'N', 'U', 'M', 'P', 'Y', '\x01', '\x00'};
    out.write(magic, sizeof(magic));
    const auto length          = static_cast<std::uint16_t>(text.size());
    const char length_bytes[2] = {static_cast<char>(length & 0xFF), static_cast<char>(length >> 8)};
    out.write(length_bytes, 2);
    out.write(text.data(), static_cast<std::streamsize>(text.size()));
    out.write(static_cast<const char*>(data), static_cast<std::streamsize>(count * element_bytes));
    if (!out) { throw std::runtime_error("tfdump: short write " + path.string()); }
}

std::string position_name(std::int32_t position) {
    char name[32];
    std::snprintf(name, sizeof(name), "p%06d.npy", position);
    return name;
}

std::string block_name(const char* format, std::int32_t block) {
    char name[16];
    std::snprintf(name, sizeof(name), format, block);
    return name;
}

template <class T>
std::vector<T> download(const Tensor& tensor, cudaStream_t stream) {
    std::vector<T> out(static_cast<std::size_t>(tensor.numel()));
    if (!tensor.is_contiguous() || tensor.bytes() != out.size() * sizeof(T)) {
        throw std::invalid_argument("tfdump: taps take contiguous tensors of the expected type");
    }
    CUDA_CHECK(cudaMemcpyAsync(out.data(), tensor.data, tensor.bytes(), cudaMemcpyDefault, stream));
    CUDA_CHECK(cudaStreamSynchronize(stream));
    return out;
}

} // namespace

M5TfDump::M5TfDump(std::filesystem::path directory, std::vector<bool> blocks)
    : directory_(std::move(directory)), blocks_(std::move(blocks)) {
    std::filesystem::create_directories(directory_);
}

M5TfDump::~M5TfDump() = default;

bool M5TfDump::wants(std::int32_t block) const {
    return block >= 0 && static_cast<std::size_t>(block) < blocks_.size() &&
           blocks_[static_cast<std::size_t>(block)];
}

void M5TfDump::hidden(std::int32_t block, const Tensor& streams, std::int32_t first_position,
                      cudaStream_t stream) {
    if (streams.dtype != DType::FP32) { throw std::invalid_argument("tfdump: S is FP32"); }
    const auto host            = download<float>(streams, stream);
    const auto rows            = static_cast<std::size_t>(streams.ne[0]) * streams.ne[1];
    const auto columns         = host.size() / rows;
    const auto dir             = directory_ / "hidden" / block_name("L%02d", block);
    const std::size_t shape[1] = {rows};
    for (std::size_t c = 0; c < columns; ++c) {
        const auto position = first_position + static_cast<std::int32_t>(c);
        if (!wants_row(position)) { continue; }
        write_npy(dir / position_name(position), "<f4", shape, host.data() + c * rows,
                  sizeof(float));
    }
}

void M5TfDump::final_hidden(const Tensor& x, std::int32_t first_position, cudaStream_t stream) {
    if (x.dtype != DType::BF16) { throw std::invalid_argument("tfdump: x_final is BF16"); }
    const auto host    = download<std::uint16_t>(x, stream);
    const auto rows    = static_cast<std::size_t>(x.ne[0]);
    const auto columns = host.size() / rows;
    std::vector<float> column(rows);
    const std::size_t shape[1] = {rows};
    for (std::size_t c = 0; c < columns; ++c) {
        if (!wants_row(first_position + static_cast<std::int32_t>(c))) { continue; }
        for (std::size_t r = 0; r < rows; ++r) { column[r] = bf16_to_float(host[c * rows + r]); }
        write_npy(directory_ / "hidden" / "final" /
                      position_name(first_position + static_cast<std::int32_t>(c)),
                  "<f4", shape, column.data(), sizeof(float));
    }
}

bool M5TfDump::wants_intermediates(std::int32_t block) const {
    return block >= 0 && static_cast<std::size_t>(block) < intermediates_.size() &&
           intermediates_[static_cast<std::size_t>(block)];
}

void M5TfDump::intermediate(std::int32_t block, const char* name, int rank, const Tensor& tensor,
                            std::int32_t columns, std::int32_t first_position,
                            cudaStream_t stream) {
    std::vector<float> values;
    if (tensor.dtype == DType::BF16) {
        const auto host = download<std::uint16_t>(tensor, stream);
        values.resize(host.size());
        std::transform(host.begin(), host.end(), values.begin(), bf16_to_float);
    } else if (tensor.dtype == DType::FP32) {
        values = download<float>(tensor, stream);
    } else {
        throw std::invalid_argument("tfdump: intermediates are BF16 or FP32");
    }
    const auto count = static_cast<std::size_t>(columns);
    if (count == 0 || values.size() % count != 0) {
        throw std::invalid_argument("tfdump: intermediate columns do not divide the tensor");
    }
    const std::size_t shape[2] = {count, values.size() / count};
    char file[96];
    std::snprintf(file, sizeof(file), "%s.r%d.p%06d.npy", name, rank, first_position);
    write_npy(directory_ / "taps" / block_name("L%02d", block) / file, "<f4", shape, values.data(),
              sizeof(float));
}

void M5TfDump::route(std::int32_t block, const Tensor& ids, const Tensor& weights,
                     std::int32_t first_position, cudaStream_t stream) {
    const auto id = download<std::int32_t>(ids, stream);
    const auto w  = download<float>(weights, stream);
    const auto k  = static_cast<std::size_t>(ids.ne[0]);
    auto& rows    = routes_[block];
    rows.width    = static_cast<std::int32_t>(k);
    std::vector<std::size_t> order(k);
    for (std::size_t c = 0; c < id.size() / k; ++c) {
        std::iota(order.begin(), order.end(), 0);
        std::sort(order.begin(), order.end(),
                  [&](std::size_t a, std::size_t b) { return id[c * k + a] < id[c * k + b]; });
        rows.positions.push_back(first_position + static_cast<std::int64_t>(c));
        for (const auto j : order) {
            rows.ids.push_back(id[c * k + j]);
            rows.weights.push_back(w[c * k + j]);
        }
    }
}

void M5TfDump::topk(std::int32_t block, const Tensor& selected, const Tensor& counts,
                    std::int32_t first_position, cudaStream_t stream) {
    const auto chosen = download<std::int32_t>(selected, stream);
    const auto count  = download<std::int32_t>(counts, stream);
    const auto k      = static_cast<std::size_t>(selected.ne[0]);
    auto& rows        = selections_[block];
    rows.width        = static_cast<std::int32_t>(k);
    for (std::size_t c = 0; c < count.size(); ++c) {
        rows.positions.push_back(first_position + static_cast<std::int64_t>(c));
        for (std::size_t j = 0; j < k; ++j) {
            rows.ids.push_back(static_cast<std::int32_t>(j) < count[c] ? chosen[c * k + j] : -1);
        }
    }
}

void M5TfDump::write_tokens(std::span<const std::int32_t> tokens) const {
    std::vector<std::int64_t> wide(tokens.begin(), tokens.end());
    const std::size_t shape[1] = {wide.size()};
    write_npy(directory_ / "tokens.npy", "<i8", shape, wide.data(), sizeof(std::int64_t));
}

bool M5TfDump::wants_row(std::int32_t position) const {
    return rows_.empty() || (position >= 0 && static_cast<std::size_t>(position) < rows_.size() &&
                             rows_[static_cast<std::size_t>(position)]);
}

void M5TfDump::write_logits(std::span<const float> logits, std::int32_t position) const {
    if (!wants_row(position)) { return; }
    const std::size_t shape[1] = {logits.size()};
    write_npy(directory_ / "logits" / position_name(position), "<f4", shape, logits.data(),
              sizeof(float));
}

void M5TfDump::write_meta(const std::string& producer, const std::string& model,
                          const std::string& mode, const std::string& prompt) const {
    std::ofstream out(directory_ / "meta.json");
    out << "{\"format\": \"tfdump/1\", \"producer\": \"" << producer << "\", \"model\": \"" << model
        << "\", \"mode\": \"" << mode << "\", \"prompt\": \"" << prompt << "\"}\n";
    if (!out) { throw std::runtime_error("tfdump: cannot write meta.json"); }
}

void M5TfDump::flush() {
    for (const auto& [kind, table] :
         {std::pair{"route", &routes_}, std::pair{"topk", &selections_}}) {
        for (const auto& [block, rows] : *table) {
            const auto dir                  = directory_ / kind;
            const std::size_t shape[2]      = {rows.positions.size(),
                                               static_cast<std::size_t>(rows.width)};
            const std::size_t rows_shape[1] = {rows.positions.size()};
            write_npy(dir / block_name("%03d.idx.npy", block), "<i4", shape, rows.ids.data(),
                      sizeof(std::int32_t));
            if (!rows.weights.empty()) {
                write_npy(dir / block_name("%03d.w.npy", block), "<f4", shape, rows.weights.data(),
                          sizeof(float));
            }
            write_npy(dir / "rows.npy", "<i8", rows_shape, rows.positions.data(),
                      sizeof(std::int64_t));
        }
    }
}

} // namespace ninfer::models::mistral5::execution
