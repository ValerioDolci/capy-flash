#include "artifact/binder.h"
#include "artifact/fixture.h"
#include "artifact/views.h"
#include "core/device.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <cstring>
#include <iostream>
#include <map>
#include <memory>
#include <optional>
#include <span>

namespace ninfer::test {
void materialization_cuda_errors(DeviceContext& device);
}

namespace {

using namespace ninfer;
using namespace ninfer::artifact;
using namespace ninfer::test::artifact_fixture;

void materialization(DeviceContext& device) {
    Fixture fixture;
    fixture.write(true);
    std::optional<MaterializedArtifact> backing;
    ParameterReference row;
    ObjectHandle quantized;
    ObjectHandle divisors;
    ObjectHandle resource;
    const std::byte* original_host = nullptr;
    {
        Reader reader(fixture.entry);
        Binder binder(reader);
        (void)binder.parameter("matrix", {2, 130});
        row       = binder.parameter("row", {1, 130});
        quantized = reader.find("q5");
        divisors  = reader.find("divisors");
        (void)binder.parameter("values", {2}, Residency::Host, QType::FP32);
        binder.require_device(divisors);
        resource      = binder.resource("text", "tokenizer.json");
        original_host = binder.host_object(divisors).data();
        backing.emplace(materialize(reader, std::move(binder).finish(), device));
    }
    const auto& stats = backing->stats();
    require(stats.device_object_count == 2 && stats.h2d_bytes == 536 &&
                stats.device_capacity_bytes == 776 && stats.retained_host_bytes == 13,
            "resident parents were duplicated or file gaps were allocated");
    require(backing->host_bytes(divisors).data() == original_host,
            "retained Host bytes moved after creating borrowed resource views");
    require(backing->host_bytes(resource).size() == 5,
            "Host resource was lost after Reader destruction");
    const auto view   = bind_view(row, *backing);
    const auto native = native_weight(view);
    require(native.n == 1 && native.k == 130 &&
                native.payload == backing->device_parent(quantized).data,
            "row view no longer refers to its owning parent");
    std::vector<std::byte> downloaded(528);
    CUDA_CHECK(cudaMemcpy(downloaded.data(), backing->device_parent(quantized).data,
                          downloaded.size(), cudaMemcpyDeviceToHost));
    require(std::equal(downloaded.begin(), downloaded.end(), fixture.payload.begin() + 256),
            "cross-file upload changed encoded parent bytes");
    std::array<std::byte, 8> values{};
    CUDA_CHECK(cudaMemcpy(values.data(), backing->device_parent(divisors).data, values.size(),
                          cudaMemcpyDeviceToHost));
    require(std::equal(values.begin(), values.end(), backing->host_bytes(divisors).begin()),
            "Host/device demand did not retain identical bytes");
    std::array<std::byte, 1> code{};
    CUDA_CHECK(cudaMemcpy(code.data(), native.qdata, 1, cudaMemcpyDeviceToHost));
    require(code[0] == std::byte{0x52}, "native row pointer addressed a different row");
}

// A staged parent lies outside the weight arena until the loader puts another in its place: the
// views address the new one, the statistics count its bytes, the staging memory is free again.
void staged_parents(DeviceContext& device) {
    Fixture fixture;
    fixture.write(true);
    std::optional<MaterializedArtifact> backing;
    ParameterReference matrix;
    ObjectHandle quantized;
    ObjectHandle divisors;
    {
        Reader reader(fixture.entry);
        Binder binder(reader);
        matrix    = binder.parameter("matrix", {2, 130});
        quantized = matrix.binding.parts.at(0).object;
        divisors  = reader.find("divisors");
        binder.require_device(divisors);
        binder.stage_device(quantized);
        auto plan = std::move(binder).finish();
        require(plan.per_device_staged_bytes[0] == 528 && plan.device_capacity_bytes == 8,
                "a staged parent was planned in the weight arena");
        backing.emplace(materialize(reader, std::move(plan), device));
    }
    const auto staged = backing->staged_parents();
    require(staged.size() == 1 && staged[0] == quantized && backing->stats().h2d_bytes == 536 &&
                backing->stats().replicated_bytes[0] == 536,
            "the staged parent was not uploaded beside the others");
    const auto view           = bind_view(matrix, *backing);
    const WeightParent before = backing->device_parent(quantized);
    rejects([&] { backing->replace_staged_parents(0, nullptr, {}); },
            "a staged parent went without its replacement");
    WeightParent after   = before;
    auto storage         = std::make_unique<DeviceArena>(1024);
    after.data           = static_cast<const std::byte*>(storage->alloc_bytes(512).data);
    after.geometry.bytes = 512;
    {
        WeightParent other   = after;
        other.geometry.shape = {1, 260};
        rejects(
            [&] {
                backing->replace_staged_parents(0, std::make_unique<DeviceArena>(256),
                                                std::span<const WeightParent>(&other, 1));
            },
            "a replacement of another shape was taken");
    }
    backing->replace_staged_parents(0, std::move(storage),
                                    std::span<const WeightParent>(&after, 1));
    require(view.parts.at(0).parent->data == after.data &&
                view.parts.at(0).parent->geometry.bytes == 512,
            "a bound view does not reach the new parent");
    require(backing->staged_parents().empty() && backing->stats().replicated_bytes[0] == 520 &&
                backing->stats().device_capacity_bytes == 8 + 1024 &&
                backing->stats().per_device_capacity_bytes[0] == 8 + 1024,
            "the statistics still count the staged parent");
}

// A HostFile object is mapped, not read: one read-only segment per file it crosses, addressed by
// object offset, holding exactly the stored bytes; no device or host copy is made.
void file_mapping(DeviceContext& device) {
    Fixture fixture;
    fixture.write(true);
    std::optional<MaterializedArtifact> backing;
    ObjectHandle quantized;
    {
        Reader reader(fixture.entry);
        Binder binder(reader);
        const auto matrix = binder.parameter("matrix", {2, 130}, Residency::HostFile);
        quantized         = matrix.binding.parts.at(0).object;
        rejects([&] { (void)bind_view(matrix, MaterializedArtifact{}); },
                "a file-mapped parameter produced a parent view");
        backing.emplace(materialize(reader, std::move(binder).finish(), device));
    }
    const auto& stats = backing->stats();
    require(stats.mapped_file_bytes == 528 && stats.h2d_bytes == 0 && stats.read_bytes == 0 &&
                stats.device_object_count == 0,
            "a file-mapped object was read, uploaded or given device backing");
    const auto segments = backing->file_segments(quantized);
    // q5 spans payload [256, 784); the entry file holds payload [0, 500).
    require(segments.size() == 2 && segments[0].object_offset == 0 && segments[0].bytes == 244 &&
                segments[1].object_offset == 244 && segments[1].bytes == 284,
            "file mapping did not split at the continuation boundary");
    for (const auto& segment : segments) {
        require(std::equal(segment.data, segment.data + segment.bytes,
                           fixture.payload.begin() + 256 +
                               static_cast<std::ptrdiff_t>(segment.object_offset)),
                "mapped bytes differ from the stored object");
    }
    require(backing->file_geometry(quantized).format == QType::Q5_G64_FP16,
            "file-mapped tensor geometry lost");
}

// Blocks of a host-mapped parent held in another order (HostRearrangement): each one is written in
// its own place from its stored bytes, also where files end inside it, and the bytes outside them
// stay as stored. Kept host weights are adopted only by a plan that holds them in the same order.
void rearranged_host_parent(DeviceContext& device) {
    constexpr std::size_t kWide = 512, kNarrow = 96, kWides = 16, kNarrows = 8;
    constexpr std::size_t kGap     = 64; // after each run of blocks
    constexpr std::size_t kNarrow0 = kWides * kWide + kGap;
    constexpr std::size_t kBytes   = kNarrow0 + kNarrows * kNarrow + kGap;
    constexpr std::size_t kOffset  = 256;
    const HostRearrangement wide{.offset     = 0,
                                 .unit_bytes = kWide,
                                 .units      = kWides,
                                 .apply      = [](const std::byte* stored, std::byte* held) {
                                     std::reverse_copy(stored, stored + kWide, held);
                                 }};
    const HostRearrangement narrow{.offset     = kNarrow0,
                                   .unit_bytes = kNarrow,
                                   .units      = kNarrows,
                                   .apply      = [](const std::byte* stored, std::byte* held) {
                                       for (std::size_t i = 0; i < kNarrow; ++i) {
                                           held[i] = stored[(i + 1) % kNarrow] ^ std::byte{0x5A};
                                       }
                                   }};
    Fixture fixture;
    fixture.payload.resize(kOffset + kBytes);
    for (std::size_t i = kOffset; i < fixture.payload.size(); ++i) {
        fixture.payload[i] = std::byte((i * 17 + i / 256 * 5) % 251);
    }
    // Files end inside wide block 1 (twice), between two blocks and inside narrow block 3.
    const std::array<std::size_t, 5> ends = {700, 800, 8 * kWide, kNarrow0 + 3 * kNarrow + 50,
                                             kBytes};
    fixture.root["objects"].erase(fixture.root["objects"].begin() + 1,
                                  fixture.root["objects"].end());
    fixture.root["objects"].push_back({{"id", "bank"},
                                       {"kind", "tensor"},
                                       {"shape", {kBytes / 2}},
                                       {"format", "bf16"},
                                       {"layout", "contiguous_le_v1"},
                                       {"offset", kOffset},
                                       {"bytes", kBytes}});
    fixture.root["bindings"] = {{"bank", {{"object", "bank"}}}};
    fixture.root["uses"]     = Json::array();
    fixture.root["files"]    = Json::array();
    for (std::size_t i = 0; i < ends.size(); ++i) {
        fixture.root["files"].push_back(
            {{"path", i == 0 ? Json(nullptr) : Json("part-" + std::to_string(i) + ".bin")},
             {"payload_bytes", ends[i] - (i == 0 ? 0 : ends[i - 1]) + (i == 0 ? kOffset : 0)}});
    }
    fixture.write();
    Reader reader(fixture.entry);
    const auto plan = [&](std::vector<HostRearrangement> rearranged) {
        Binder binder(reader);
        binder.set_shard_resolver([](ObjectHandle, const WeightGeometry&) {
            return ShardPlacement{.axis = ShardAxis::HostMapped};
        });
        (void)binder.parameter("bank", {kBytes / 2});
        auto out                                 = std::move(binder).finish();
        out.host_mapped_objects.at(0).rearranged = std::move(rearranged);
        return out;
    };
    const std::vector<std::byte> stored(fixture.payload.begin() + kOffset, fixture.payload.end());
    auto turned = stored;
    for (std::size_t b = 0; b < kWides; ++b) {
        wide.apply(stored.data() + b * kWide, turned.data() + b * kWide);
    }
    for (std::size_t b = 0; b < kNarrows; ++b) {
        narrow.apply(stored.data() + kNarrow0 + b * kNarrow,
                     turned.data() + kNarrow0 + b * kNarrow);
    }
    const auto held = [&](const MaterializedArtifact& backing) {
        std::vector<std::byte> bytes(kBytes);
        CUDA_CHECK(cudaMemcpy(bytes.data(), backing.device_parent(reader.find("bank")).data,
                              bytes.size(), cudaMemcpyHostToHost));
        return bytes;
    };
    auto backing = materialize(reader, plan({wide, narrow}), device);
    require(held(backing) == turned, "rearranged host blocks differ from their definition");

    auto same          = plan({wide, narrow});
    same.retained_host = backing.release_host_weights();
    auto adopted       = materialize(reader, std::move(same), device);
    require(adopted.stats().host_mapped_retained && held(adopted) == turned,
            "kept host weights in the same order were not adopted");
    auto as_stored          = plan({});
    as_stored.retained_host = adopted.release_host_weights();
    const auto fresh        = materialize(reader, std::move(as_stored), device);
    require(!fresh.stats().host_mapped_retained && held(fresh) == stored,
            "kept host weights in another order were adopted");

    auto beyond  = narrow;
    beyond.units = kNarrows + 1;
    rejects([&] { (void)materialize(reader, plan({wide, beyond}), device); },
            "a rearrangement beyond the parent was accepted");
    rejects([&] { (void)materialize(reader, plan({narrow, wide}), device); },
            "rearrangements out of order were accepted");
}

void failure_and_host_only(DeviceContext& device) {
    Fixture fixture;
    fixture.write();
    {
        std::fstream part(fixture.directory / "weights-second.bin",
                          std::ios::binary | std::ios::in | std::ios::out);
        part.seekp(16);
        part.put(0);
    }
    {
        Reader reader(fixture.entry);
        Binder binder(reader);
        (void)binder.parameter("matrix", {2, 130});
        rejects([&] { (void)materialize(reader, std::move(binder).finish(), device); },
                "invalid required continuation was uploaded");
    }
    fixture.write();
    Reader reader(fixture.entry);
    Binder binder(reader);
    const auto resource = binder.resource("text", "tokenizer.json");
    auto backing        = materialize(reader, std::move(binder).finish(), device);
    require(backing.stats().device_capacity_bytes == 0 && backing.stats().h2d_bytes == 0 &&
                backing.host_bytes(resource).size() == 5,
            "Host-only demand allocated device weights");
    materialization(device);
}

// Words of the encoded objects of tests/artifact/writer_interop.py, which writes them through the
// Python codecs; offsets below come from the layout definitions, not from weight_geometry.
std::byte interop_code(std::uint64_t row, std::uint64_t index) {
    return std::byte((row * 7 + index * 3) % 0x7E);
}

std::byte interop_scale(std::uint64_t row, std::uint64_t group) {
    return std::byte((row * 5 + group * 11 + 100) % 0x7E);
}

void check_interop_encoded(const std::string& id, const WeightGeometry& geometry,
                           const std::vector<std::byte>& bytes) {
    if (id == "mxfp8") {
        // [48, 64]: 3072 code bytes, scale plane at 3072 (a multiple of 256), 48 x 2 scales.
        require(geometry.format == QType::MXFP8_E4M3FN_G32_UE8M0 &&
                    geometry.layout == QuantLayout::BlockScaleK32 && bytes.size() == 3072 + 96,
                "Python MXFP8 object has another format, layout or size");
        for (std::uint64_t n = 0; n < 48; ++n) {
            for (std::uint64_t k = 0; k < 64; ++k) {
                require(bytes[n * 64 + k] == interop_code(n, k), "Python MXFP8 code word moved");
            }
            for (std::uint64_t g = 0; g < 2; ++g) {
                require(bytes[3072 + n * 2 + g] == interop_scale(n, g),
                        "Python MXFP8 scale word moved");
            }
        }
    } else if (id == "nvfp4_rows") {
        // [6, 32]: rows of 16 code bytes then 2 scale bytes.
        require(geometry.format == QType::NVFP4_ROW_E4M3_G16 &&
                    geometry.layout == QuantLayout::RowInterleaved && bytes.size() == 6 * 18,
                "Python row-scaled NVFP4 object has another format, layout or size");
        for (std::uint64_t n = 0; n < 6; ++n) {
            for (std::uint64_t j = 0; j < 16; ++j) {
                require(bytes[n * 18 + j] == interop_code(n, j), "Python NVFP4 row code moved");
            }
            for (std::uint64_t g = 0; g < 2; ++g) {
                require(bytes[n * 18 + 16 + g] == interop_scale(n, g),
                        "Python NVFP4 row scale moved");
            }
        }
    }
}

void file_roundtrip(DeviceContext& device, const std::filesystem::path& path, bool writer_fixture) {
    std::optional<MaterializedArtifact> storage;
    std::map<std::size_t, std::vector<std::byte>> expected;
    std::vector<ParameterReference> parameters;
    {
        Reader reader(path);
        require(reader.file_bytes() < 32ULL * 1024 * 1024,
                "this complete-byte fixture check is limited to small artifacts");
        Binder binder(reader);
        for (const auto& [name, binding] : reader.directory().bindings) {
            auto shape = binding.whole_object
                             ? reader.directory().tensor(binding.parts.front().object).shape
                             : Shape{binding.elements};
            parameters.push_back(binder.parameter(name, std::move(shape)));
        }
        for (const auto& [key, use] : reader.directory().uses) {
            for (const auto& [name, auxiliary] : use.auxiliaries) {
                (void)binder.values(auxiliary);
            }
        }
        for (const auto& [name, component] : reader.directory().components) {
            for (const auto& [role, object] : component.resources) {
                (void)binder.resource(name, role);
            }
        }
        auto plan = std::move(binder).finish();
        for (const auto& placement : plan.device_objects) {
            auto bytes = reader.read_object(placement.object);
            if (writer_fixture && reader.directory().tensor(placement.object).id == "matrix") {
                require(bytes.size() == 130 * 130 * 2, "Python writer changed tensor dimensions");
                for (std::size_t i = 0; i < bytes.size(); ++i) {
                    require(bytes[i] == std::byte((i * 37 + 11) % 251),
                            "C++ reading differs from known Python writer input bytes");
                }
            }
            if (writer_fixture) {
                check_interop_encoded(reader.directory().tensor(placement.object).id,
                                      reader.geometry(placement.object), bytes);
            }
            expected.emplace(placement.object.index, std::move(bytes));
        }
        storage.emplace(materialize(reader, std::move(plan), device));
    }
    for (const auto& [index, bytes] : expected) {
        std::vector<std::byte> actual(bytes.size());
        CUDA_CHECK(cudaMemcpy(actual.data(), storage->device_parent({index}).data, actual.size(),
                              cudaMemcpyDeviceToHost));
        require(actual == bytes, "small artifact upload differs from source bytes");
    }
    for (const auto& parameter : parameters) {
        const auto view        = bind_view(parameter, *storage);
        std::uint64_t elements = 0;
        for (const auto& part : view.parts) {
            elements += part.end - part.begin;
            require(part.parent->data != nullptr, "resolved view lost its parent");
        }
        require(elements == weight_element_count(view.shape),
                "resolved view lost logical coverage");
    }
    std::cout << path.filename().string() << ": all bound parent bytes and logical views passed\n";
}

void staging_reuse(DeviceContext& device) {
    // More than one full staging ring, with distinct pages and a partial final block.
    constexpr std::size_t bytes = 5ULL * 64 * 1024 * 1024 + 1024;
    Fixture fixture;
    fixture.payload.clear();
    fixture.root    = {{"components", {{"text", {{"config", Json::object()}}}}},
                       {"objects", Json::array({{{"id", "large"},
                                                 {"kind", "tensor"},
                                                 {"shape", {bytes / 2}},
                                                 {"format", "bf16"},
                                                 {"layout", "contiguous_le_v1"},
                                                 {"offset", 0},
                                                 {"bytes", bytes}}})},
                       {"bindings", {{"large", {{"object", "large"}}}}},
                       {"uses", Json::array()},
                       {"files", Json::array({{{"path", nullptr}, {"payload_bytes", bytes}}})}};
    const auto text = fixture.root.dump();
    std::array<std::byte, 4096> header{};
    const std::array<unsigned char, 8> magic{'N', 'I', 'N', 'F', 'E', 'R', 0, 3};
    for (std::size_t i = 0; i < magic.size(); ++i) { header[i] = std::byte(magic[i]); }
    put_word(header, 8, text.size(), 8);
    std::memcpy(header.data() + 32, text.data(), text.size());
    std::ofstream file(fixture.entry, std::ios::binary | std::ios::trunc);
    file.exceptions(std::ios::badbit | std::ios::failbit);
    file.write(reinterpret_cast<const char*>(header.data()), header.size());
    std::array<std::byte, 4096> page{};
    for (std::size_t offset = 0; offset < bytes; offset += page.size()) {
        for (std::size_t i = 0; i < page.size(); ++i) {
            page[i] = std::byte(((offset + i) * 17 + (offset / 4096) * 13) % 251);
        }
        file.write(reinterpret_cast<const char*>(page.data()),
                   std::min(page.size(), bytes - offset));
    }
    file.close();
    Reader reader(fixture.entry);
    Binder binder(reader);
    (void)binder.parameter("large", {bytes / 2});
    auto backing     = materialize(reader, std::move(binder).finish(), device);
    const auto* base = backing.device_parent(reader.find("large")).data;
    std::vector<std::byte> chunk(1024 * 1024);
    for (std::size_t offset = 0; offset < bytes; offset += chunk.size()) {
        const auto count = std::min(chunk.size(), bytes - offset);
        CUDA_CHECK(cudaMemcpy(chunk.data(), base + offset, count, cudaMemcpyDeviceToHost));
        for (std::size_t i = 0; i < count; ++i) {
            const auto position = offset + i;
            require(chunk[i] == std::byte((position * 17 + (position / 4096) * 13) % 251),
                    "staging slot reuse overwrote an in-flight or later block");
        }
    }
}

} // namespace

int main(int argc, char** argv) {
    try {
        int count         = 0;
        const auto result = cudaGetDeviceCount(&count);
        if (result == cudaErrorNoDevice || result == cudaErrorInsufficientDriver ||
            (result == cudaSuccess && count == 0)) {
            return 77;
        }
        CUDA_CHECK(result);
        DeviceContext device;
        if (argc == 3 && (std::string_view(argv[1]) == "--artifact" ||
                          std::string_view(argv[1]) == "--writer-fixture")) {
            file_roundtrip(device, argv[2], std::string_view(argv[1]) == "--writer-fixture");
            return 0;
        }
        if (argc != 1) {
            throw std::invalid_argument("expected [--artifact|--writer-fixture PATH]");
        }
        materialization(device);
        staged_parents(device);
        file_mapping(device);
        rearranged_host_parent(device);
        failure_and_host_only(device);
        ninfer::test::materialization_cuda_errors(device);
        staging_reuse(device);
        std::cout << "artifact materialization checks passed\n";
        return 0;
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
