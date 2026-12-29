#include "artifact/materializer.h"

#include "artifact/framing.h"
#include "artifact/host_residency.h"
#include "artifact/reader.h"
#include "core/startup.h"
#include "core/byte_size.h"

#include <cuda_runtime.h>

#include <fcntl.h>
#include <sys/mman.h>
#include <unistd.h>

#include <algorithm>
#include <array>
#include <cstdio>
#include <cstring>
#include <memory>
#include <new>
#include <optional>
#include <atomic>
#include <bit>
#include <chrono>
#include <cstdint>
#include <cstdlib>
#include <cmath>
#include <exception>
#include <functional>
#include <future>
#include <limits>
#include <string>
#include <system_error>
#include <thread>
#include <tuple>
#include <vector>

namespace ninfer::artifact {
namespace {

// The host-mapped weights are one page-locked allocation (64.6 GiB for Qwen3.8-Flash-Next).
// Without enough free RAM the populate + registration stalls in reclaim and systemd-oomd kills the
// server or a neighbour. Refuse up front, with the numbers, unless NINFER_RAM_GUARD=0.
bool ram_guard_enabled() {
    const char* guard = std::getenv("NINFER_RAM_GUARD");
    return guard == nullptr || guard[0] != '0';
}

void require_host_memory(std::uint64_t bytes, const std::string& hint) {
#if defined(__linux__)
    if (!ram_guard_enabled()) { return; }
    const HostMemInfo memory = read_host_meminfo();
    if (memory.total == 0 || memory.available == 0) {
        return;
    } // unreadable: no guard rather than a false refusal
    constexpr std::uint64_t kGiB  = 1ULL << 30;
    const std::uint64_t total     = memory.total;
    const std::uint64_t available = memory.available;
    const std::uint64_t reserve   = std::max<std::uint64_t>(2 * kGiB, total / 20);
    if (available >= bytes + reserve) { return; }
    throw ArtifactError("not enough free RAM for the host-mapped weights: they need " +
                        gib_text(bytes) + " of page-locked memory plus a " + gib_text(reserve) +
                        " reserve, and " + gib_text(available) +
                        " is available (MemAvailable). Free memory (another model "
                        "still loaded?)" +
                        hint + " or set NINFER_RAM_GUARD=0 to start anyway");
#else
    (void)bytes, (void)hint;
#endif
}

// Pinned fallback: page-locked room left for the engine's other pinned buffers on the first
// split try after the whole allocation failed, and the step of each further try.
constexpr std::uint64_t kPinnedReserveBytes = 8ULL << 30;
constexpr std::uint64_t kPinnedStepBytes    = 4ULL << 30;

// The page-locked limit of the host-mapped parents: the plan's, else NINFER_HOST_PINNED_MAX_GIB
// (GiB, may be fractional), else 0 = none.
std::uint64_t host_pinned_limit(const MaterializationPlan& plan) {
    if (plan.host_pinned_limit_bytes != 0) { return plan.host_pinned_limit_bytes; }
    const char* env = std::getenv("NINFER_HOST_PINNED_MAX_GIB");
    if (env == nullptr || *env == 0) { return 0; }
    const auto bytes = parse_positive_gib(env);
    if (!bytes) {
        throw ArtifactError("NINFER_HOST_PINNED_MAX_GIB must be a number of GiB "
                            "representing at least 1 byte and less than 16 EiB");
    }
    return *bytes;
}

constexpr std::size_t kSlotBytes        = 64ULL * 1024 * 1024;
constexpr std::size_t kMaximumSlotCount = 4;

void check_cuda(cudaError_t status, const char* operation) {
    if (status != cudaSuccess) {
        throw ArtifactError(std::string(operation) + ": " + cudaGetErrorName(status) + ": " +
                            cudaGetErrorString(status));
    }
}

// Selects each upload device in turn and restores the caller's device. A single-device upload
// leaves the current device alone, as it always has.
class DeviceSelection {
public:
    explicit DeviceSelection(std::span<DeviceContext* const> devices) : devices_(devices) {
        if (devices_.size() > 1) {
            check_cuda(cudaGetDevice(&caller_), "query current device");
            active_ = true;
        }
    }

    ~DeviceSelection() {
        if (active_) { (void)cudaSetDevice(caller_); }
    }

    DeviceSelection(const DeviceSelection&)            = delete;
    DeviceSelection& operator=(const DeviceSelection&) = delete;

    [[nodiscard]] std::size_t size() const noexcept { return devices_.size(); }

    void select(std::size_t index) const {
        if (active_) {
            check_cuda(cudaSetDevice(devices_[index]->device), "select weight upload device");
        }
    }

private:
    std::span<DeviceContext* const> devices_;
    int caller_  = 0;
    bool active_ = false;
};

// A slot is refilled only after every device that read it has finished its copies. Each
// device's completion event is created on that device. Direct reads need a kPayloadAlignment
// destination, which a small page-locked allocation does not always get (the CUDA runtime may
// place it inside an earlier small pinned allocation's pages), so the slot aligns its own start.
class Slot {
public:
    Slot(std::size_t bytes, const DeviceSelection& selection)
        : buffer(bytes + kPayloadAlignment),
          data(static_cast<std::byte*>(buffer.data()) +
               (kPayloadAlignment -
                reinterpret_cast<std::uintptr_t>(buffer.data()) % kPayloadAlignment) %
                   kPayloadAlignment) {
        try {
            for (std::size_t i = 0; i < selection.size(); ++i) {
                selection.select(i);
                check_cuda(cudaEventCreateWithFlags(&events[i], cudaEventDisableTiming),
                           "create weight staging completion event");
            }
        } catch (...) {
            release();
            throw;
        }
    }

    ~Slot() { release(); }

    Slot(const Slot&)            = delete;
    Slot& operator=(const Slot&) = delete;

    void wait() {
        for (std::size_t i = 0; i < events.size(); ++i) {
            if (pending[i]) {
                check_cuda(cudaEventSynchronize(events[i]), "wait for weight staging transfer");
                pending[i] = false;
            }
        }
    }

    PinnedHostBuffer buffer;
    std::byte* data = nullptr; // kPayloadAlignment-aligned start inside `buffer`.
    std::array<cudaEvent_t, kMaximumDevices> events{};
    std::array<bool, kMaximumDevices> pending{};

private:
    void release() noexcept {
        for (std::size_t i = 0; i < events.size(); ++i) {
            if (pending[i]) { (void)cudaEventSynchronize(events[i]); }
            if (events[i]) { (void)cudaEventDestroy(events[i]); }
            events[i]  = nullptr;
            pending[i] = false;
        }
    }
};

// Also covers failure between a queued copy and its event record. Destruct before slots.
struct TransferCompletion {
    std::span<DeviceContext* const> devices;
    bool pending = true;

    ~TransferCompletion() {
        if (pending) {
            for (auto* device : devices) { (void)cudaStreamSynchronize(device->transfer_stream); }
        }
    }

    void finish() {
        for (auto* device : devices) {
            check_cuda(cudaStreamSynchronize(device->transfer_stream), "complete weight upload");
        }
        pending = false;
    }
};

struct CopyRange {
    std::size_t file       = 0;
    std::uint64_t begin    = 0;
    std::uint64_t end      = 0;
    std::byte* destination = nullptr;
    std::size_t device     = 0;
};

struct ReadSpan {
    std::size_t file    = 0;
    std::uint64_t begin = 0;
    std::uint64_t end   = 0;
};

float read_divisor(const Reader& reader, ObjectHandle handle, const WeightGeometry& geometry,
                   std::span<const std::byte> host, MaterializationStats& stats) {
    if (geometry.format != QType::NVFP4) { return 0.0F; }
    // A stacked plane keeps one word per source; every one is checked, none is the parent's.
    const auto count = static_cast<std::size_t>(geometry.divisor_count);
    std::vector<std::byte> words(4 * count);
    if (!host.empty()) {
        std::copy_n(host.data() + geometry.divisor_offset, words.size(), words.data());
    } else {
        const auto& object = reader.directory().tensor(handle);
        reader.read_into(checked_add(object.offset, geometry.divisor_offset, "weight divisor"),
                         words);
        stats.read_bytes = checked_add(stats.read_bytes, words.size(), "read bytes");
    }
    float first = 0.0F;
    for (std::size_t i = 0; i < count; ++i) {
        const auto value = std::bit_cast<float>(read_u32_le(words.data() + 4 * i));
        if (!std::isfinite(value) || value <= 0) {
            throw ArtifactError(reader.directory().tensor(handle).id +
                                ": invalid NVFP4 weight divisor");
        }
        if (i == 0) { first = value; }
    }
    return count == 1 ? first : 0.0F;
}

// Reads objects straight into host memory (the host-mapped Flash-Next expert banks, 65 GiB in
// ~100 objects, read as one batch so the streams never wait for each other) with direct reads:
// the page-locked copy is the only one kept, so the page cache would only add a copy and evict
// everything else. The objects are not 4 KiB-aligned in the files, so each 64 MiB piece is read
// (O_DIRECT) into its stream's aligned bounce buffer covering the piece and copied out; two
// streams keep an NVMe busy (more streams measured slower).
// Blocks held in another order (HostRearrangement) are written from the bounce buffer in place of
// the copy; one that a file boundary cuts is read as stored first.
// `progress(bytes read so far)` runs on the calling thread about every 250 ms.
struct HostRead {
    std::uint64_t offset; // logical payload offset
    std::span<std::byte> destination;
    std::span<const HostRearrangement> rearranged = {}; // offsets from `destination`
};

void parallel_read(const Reader& reader, std::span<const HostRead> reads,
                   const std::function<void(std::uint64_t)>& progress) {
    constexpr std::uint64_t kChunk = 64ULL << 20;
    constexpr std::size_t kStreams = 2;
    constexpr std::uint64_t kAlign = kPayloadAlignment;

    struct Piece {
        std::size_t file;
        std::uint64_t file_offset;
        std::span<std::byte> destination;
        const HostRearrangement* rearranged; // whole blocks of it, or null: as stored
    };

    struct CutBlock {
        const HostRearrangement* rearranged;
        std::byte* data;
    };

    std::vector<Piece> pieces;
    std::vector<CutBlock> cut;
    // Bytes [begin, end) of a segment's part of the destination, in pieces of at most kChunk.
    const auto add = [&](const ReadSegment& segment, std::span<std::byte> part, std::uint64_t begin,
                         std::uint64_t end, const HostRearrangement* rearranged) {
        const std::uint64_t unit  = rearranged != nullptr ? rearranged->unit_bytes : 1;
        const std::uint64_t chunk = std::max(kChunk / unit, std::uint64_t{1}) * unit;
        if (chunk > kChunk) { throw ArtifactError("host-mapped rearrangement: block too large"); }
        for (std::uint64_t at = begin; at < end; at += chunk) {
            pieces.push_back({segment.file_index, segment.file_offset + at,
                              part.subspan(static_cast<std::size_t>(at),
                                           static_cast<std::size_t>(std::min(chunk, end - at))),
                              rearranged});
        }
    };
    const auto add_range = [&](std::uint64_t offset, std::span<std::byte> destination,
                               const HostRearrangement* rearranged) {
        if (destination.empty()) { return; }
        for (const auto& segment : reader.segments(offset, destination.size())) {
            const auto part =
                destination.subspan(static_cast<std::size_t>(segment.destination_offset),
                                    static_cast<std::size_t>(segment.bytes));
            if (rearranged == nullptr) {
                add(segment, part, 0, segment.bytes, nullptr);
                continue;
            }
            // The segment's whole blocks, and the pieces of the blocks its ends cut.
            const std::uint64_t unit  = rearranged->unit_bytes;
            const std::uint64_t phase = segment.destination_offset % unit;
            const std::uint64_t head  = std::min((unit - phase) % unit, segment.bytes);
            const std::uint64_t whole = head + (segment.bytes - head) / unit * unit;
            add(segment, part, 0, head, nullptr);
            add(segment, part, head, whole, rearranged);
            add(segment, part, whole, segment.bytes, nullptr);
            if (phase != 0) {
                std::byte* const block = part.data() - phase;
                if (cut.empty() || cut.back().data != block) { cut.push_back({rearranged, block}); }
            }
        }
    };
    for (const auto& [offset, destination, rearranged] : reads) {
        std::uint64_t at = 0;
        for (const HostRearrangement& r : rearranged) {
            const std::uint64_t bytes = r.unit_bytes * r.units;
            add_range(offset + at,
                      destination.subspan(static_cast<std::size_t>(at),
                                          static_cast<std::size_t>(r.offset - at)),
                      nullptr);
            add_range(offset + r.offset,
                      destination.subspan(static_cast<std::size_t>(r.offset),
                                          static_cast<std::size_t>(bytes)),
                      &r);
            at = r.offset + bytes;
        }
        add_range(offset + at, destination.subspan(static_cast<std::size_t>(at)), nullptr);
    }
    std::atomic<std::uint64_t> read_bytes{0};

    // One bounce buffer per stream: the aligned range covering a piece is at most kChunk plus
    // one alignment unit at each end.
    struct Bounce {
        std::unique_ptr<std::byte, decltype(&std::free)> data{nullptr, &std::free};

        Bounce() {
            data.reset(static_cast<std::byte*>(std::aligned_alloc(kAlign, kChunk + 2 * kAlign)));
            if (!data) { throw std::bad_alloc(); }
        }
    };

    const auto read_piece = [&](const Piece& piece, Bounce& bounce) {
        const std::uint64_t begin  = piece.file_offset / kAlign * kAlign;
        const std::uint64_t head   = piece.file_offset - begin;
        const std::uint64_t needed = head + piece.destination.size();
        const std::uint64_t length = (needed + kAlign - 1) / kAlign * kAlign;
        std::uint64_t got          = 0;
        while (got < needed) {
            const auto received = reader.read_direct(
                piece.file, begin + got,
                {bounce.data.get() + got, static_cast<std::size_t>(length - got)});
            if (received == 0) { throw ArtifactError("direct read ended before the object"); }
            got += received;
        }
        const std::byte* const stored = bounce.data.get() + head;
        std::byte* const held         = piece.destination.data();
        if (piece.rearranged != nullptr) {
            const auto unit = static_cast<std::size_t>(piece.rearranged->unit_bytes);
            for (std::size_t at = 0; at < piece.destination.size(); at += unit) {
                piece.rearranged->apply(stored + at, held + at);
            }
        } else {
            std::memcpy(held, stored, piece.destination.size());
        }
        read_bytes.fetch_add(piece.destination.size(), std::memory_order_relaxed);
    };
    // The first read of each file opens its direct descriptor; do it before the streams share it.
    Bounce first;
    std::vector<bool> opened(reader.directory().files.size(), false);
    std::vector<const Piece*> rest;
    for (const auto& piece : pieces) {
        if (!opened[piece.file]) {
            opened[piece.file] = true;
            read_piece(piece, first);
        } else {
            rest.push_back(&piece);
        }
    }
    std::vector<std::future<void>> tasks;
    for (std::size_t stream = 0; stream < std::min(kStreams, rest.size()); ++stream) {
        tasks.push_back(std::async(std::launch::async, [&, stream] {
            Bounce bounce;
            for (std::size_t i = stream; i < rest.size(); i += kStreams) {
                read_piece(*rest[i], bounce);
            }
        }));
    }
    // Every task finishes before an error leaves this frame: they write into `destination`.
    std::exception_ptr failure;
    for (auto& task : tasks) {
        while (task.wait_for(std::chrono::milliseconds(250)) != std::future_status::ready) {
            progress(read_bytes.load(std::memory_order_relaxed));
        }
        try {
            task.get();
        } catch (...) {
            if (!failure) { failure = std::current_exception(); }
        }
    }
    if (failure) { std::rethrow_exception(failure); }
    for (const CutBlock& block : cut) {
        const std::vector<std::byte> stored(block.data, block.data + block.rearranged->unit_bytes);
        block.rearranged->apply(stored.data(), block.data);
    }
}

} // namespace

// Read-only shared mapping of one file range; the page cache owns residency.
class FileMapping {
public:
    FileMapping(const std::filesystem::path& path, std::uint64_t offset, std::uint64_t bytes,
                int advice) {
        const auto page    = static_cast<std::uint64_t>(::sysconf(_SC_PAGESIZE));
        const auto aligned = offset / page * page;
        length_            = static_cast<std::size_t>(offset - aligned + bytes);
        const int fd       = ::open(path.c_str(), O_RDONLY | O_CLOEXEC);
        if (fd < 0) { throw ArtifactError(path.string() + ": cannot open for mapping"); }
        base_ = ::mmap(nullptr, length_, PROT_READ, MAP_SHARED, fd, static_cast<off_t>(aligned));
        ::close(fd);
        if (base_ == MAP_FAILED) {
            base_ = nullptr;
            throw ArtifactError(path.string() + ": mmap failed");
        }
        (void)::madvise(base_, length_, advice);
        data_ = static_cast<const std::byte*>(base_) + (offset - aligned);
    }

    ~FileMapping() {
        if (base_ != nullptr) { ::munmap(base_, length_); }
    }

    FileMapping(const FileMapping&)            = delete;
    FileMapping& operator=(const FileMapping&) = delete;

    [[nodiscard]] const std::byte* data() const noexcept { return data_; }

private:
    void* base_            = nullptr;
    std::size_t length_    = 0;
    const std::byte* data_ = nullptr;
};

namespace {

// The file range of a load-only pageable parent the devices can copy from in place: stored whole,
// without padding, in one file, at an offset that keeps the parent's alignment in a mapping.
std::optional<ReadSegment> pageable_file_range(const Reader& reader,
                                               const HostMappedPlacement& placement) {
    const auto& descriptor = reader.directory().tensor(placement.object);
    if (placement.tail_bytes != 0 || descriptor.bytes != placement.bytes ||
        !placement.rearranged.empty()) {
        return std::nullopt;
    }
    const auto segments = reader.segments(descriptor.offset, descriptor.bytes);
    const auto page     = static_cast<std::uint64_t>(::sysconf(_SC_PAGESIZE));
    if (segments.size() != 1 || placement.alignment > page ||
        segments[0].file_offset % placement.alignment != 0) {
        return std::nullopt;
    }
    return segments[0];
}

// One piece of a mapped parent's file range, and the mapped address of its first byte.
struct PrefetchPiece {
    std::size_t file          = 0;
    std::uint64_t file_offset = 0;
    std::uint64_t bytes       = 0;
    const std::byte* mapped   = nullptr;
};

} // namespace

// The device copies of a mapped parent fault its pages in one readahead window at a time; on an
// artifact outside the page cache that reads far slower than the direct reads of the other parents.
// Four streams of large buffered reads fill the page cache ahead of the copies instead, skipping
// the pieces already resident. Best effort: a piece it does not read, the mapping reads on demand.
class PageCachePrefetch {
public:
    PageCachePrefetch(const Reader& reader, std::span<const PrefetchPiece> ranges) {
        const auto page     = static_cast<std::uintptr_t>(::sysconf(_SC_PAGESIZE));
        const auto resident = [&](const std::byte* at, std::uint64_t bytes) {
            const auto begin = reinterpret_cast<std::uintptr_t>(at) / page * page;
            const auto end   = reinterpret_cast<std::uintptr_t>(at) + bytes;
            std::vector<unsigned char> pages((end - begin + page - 1) / page);
            if (::mincore(reinterpret_cast<void*>(begin), end - begin, pages.data()) != 0) {
                return false;
            }
            return std::all_of(pages.begin(), pages.end(),
                               [](unsigned char flags) { return (flags & 1U) != 0; });
        };
        fds_.assign(reader.directory().files.size(), -1);
        for (const auto& range : ranges) {
            for (std::uint64_t at = 0; at < range.bytes; at += kPiece) {
                const PrefetchPiece piece{range.file, range.file_offset + at,
                                          std::min(kPiece, range.bytes - at), range.mapped + at};
                if (resident(piece.mapped, piece.bytes)) { continue; }
                int& fd = fds_[piece.file];
                if (fd < 0) {
                    fd = ::open(reader.file_path(piece.file).c_str(), O_RDONLY | O_CLOEXEC);
                }
                if (fd >= 0) { pieces_.push_back(piece); }
            }
        }
        try {
            for (std::size_t stream = 0; stream < std::min(kStreams, pieces_.size()); ++stream) {
                streams_.emplace_back([this, stream] { read_stream(stream); });
            }
        } catch (const std::system_error&) {
            // Fewer streams, or none: the mapping reads what they leave.
        }
    }

    ~PageCachePrefetch() {
        stop_.store(true, std::memory_order_relaxed);
        for (auto& stream : streams_) { stream.join(); }
        for (const int fd : fds_) {
            if (fd >= 0) { ::close(fd); }
        }
    }

    PageCachePrefetch(const PageCachePrefetch&)            = delete;
    PageCachePrefetch& operator=(const PageCachePrefetch&) = delete;

private:
    static constexpr std::uint64_t kPiece = 64ULL << 20;
    static constexpr std::size_t kStreams = 4;

    void read_stream(std::size_t stream) {
        const std::unique_ptr<std::byte[]> buffer(new (std::nothrow) std::byte[kPiece]);
        if (!buffer) { return; }
        for (std::size_t i = stream; i < pieces_.size(); i += kStreams) {
            const PrefetchPiece& piece = pieces_[i];
            for (std::uint64_t got = 0; got < piece.bytes;) {
                if (stop_.load(std::memory_order_relaxed)) { return; }
                const auto read = ::pread(fds_[piece.file], buffer.get(),
                                          static_cast<std::size_t>(piece.bytes - got),
                                          static_cast<off_t>(piece.file_offset + got));
                if (read <= 0) { break; }
                got += static_cast<std::uint64_t>(read);
            }
        }
    }

    std::atomic<bool> stop_{false};
    std::vector<int> fds_;
    std::vector<PrefetchPiece> pieces_;
    std::vector<std::thread> streams_;
};

MaterializedArtifact::MaterializedArtifact() = default;

bool RetainedHostWeights::matches(const MaterializationPlan& plan,
                                  const ArtifactId& artifact) const {
    if ((pinned == nullptr && pageable == nullptr) || artifact != artifact_id ||
        plan.device_count != device_count || plan.host_mapped_bytes != bytes ||
        plan.host_mapped_objects.size() != placements.size()) {
        return false;
    }
    for (std::size_t i = 0; i < placements.size(); ++i) {
        const HostMappedPlacement& a = placements[i];
        const HostMappedPlacement& b = plan.host_mapped_objects[i];
        if (a.object.index != b.object.index || a.offset != b.offset || a.bytes != b.bytes ||
            a.alignment != b.alignment || a.pageable_rank != b.pageable_rank ||
            a.tail_bytes != b.tail_bytes || a.spare_bytes != b.spare_bytes || b.tail_bytes != 0 ||
            a.rearranged != b.rearranged) {
            return false;
        }
    }
    return true;
}

std::uint64_t MaterializedArtifact::release_pageable_host_weights() {
    if (host_pageable_ == nullptr && pageable_file_mappings_.empty()) { return 0; }
    pageable_prefetch_.reset();
    std::uint64_t bytes = host_pageable_ != nullptr ? host_pageable_->size() : 0;
    if (!pageable_file_mappings_.empty()) { bytes += stats_.host_pageable_mapped_bytes; }
    host_pageable_.reset();
    pageable_file_mappings_.clear();
    host_record_.reset();
    return bytes;
}

std::shared_ptr<RetainedHostWeights> MaterializedArtifact::release_host_weights() {
    if (host_record_ == nullptr || host_tails_ != nullptr || !pageable_file_mappings_.empty() ||
        (host_mapped_ == nullptr && host_pageable_ == nullptr)) {
        return nullptr;
    }
    host_record_->pinned   = std::move(host_mapped_);
    host_record_->pageable = std::move(host_pageable_);
    return std::move(host_record_);
}

MaterializedArtifact::~MaterializedArtifact()                                          = default;
MaterializedArtifact::MaterializedArtifact(MaterializedArtifact&&) noexcept            = default;
MaterializedArtifact& MaterializedArtifact::operator=(MaterializedArtifact&&) noexcept = default;

std::span<const MappedObjectSegment>
MaterializedArtifact::file_segments(ObjectHandle handle) const {
    if (handle.index >= objects_.size() || objects_[handle.index].file.empty()) {
        throw ArtifactError("object has no file mapping");
    }
    return objects_[handle.index].file;
}

const WeightGeometry& MaterializedArtifact::file_geometry(ObjectHandle handle) const {
    if (handle.index >= objects_.size() || !objects_[handle.index].file_geometry) {
        throw ArtifactError("object has no mapped tensor geometry");
    }
    return *objects_[handle.index].file_geometry;
}

const WeightParent& MaterializedArtifact::device_parent(ObjectHandle handle, int device) const {
    if (!has_device(handle, device)) { throw ArtifactError("object has no device weight backing"); }
    return *objects_[handle.index].device[static_cast<std::size_t>(device)].parent;
}

const DeviceShard& MaterializedArtifact::device_shard(ObjectHandle handle, int device) const {
    if (!has_device(handle, device)) { throw ArtifactError("object has no device weight backing"); }
    return objects_[handle.index].device[static_cast<std::size_t>(device)].shard;
}

const WeightParent& MaterializedArtifact::host_parent(ObjectHandle handle) const {
    if (handle.index >= objects_.size() || !objects_[handle.index].host) {
        throw ArtifactError("object has no Host weight backing");
    }
    return *objects_[handle.index].host;
}

std::span<const std::byte> MaterializedArtifact::host_bytes(ObjectHandle handle) const {
    if (handle.index >= objects_.size() || objects_[handle.index].host_data.empty()) {
        throw ArtifactError("object has no retained Host bytes");
    }
    return objects_[handle.index].host_data;
}

bool MaterializedArtifact::has_device(ObjectHandle handle, int device) const noexcept {
    return device >= 0 && device < stats_.device_count && handle.index < objects_.size() &&
           objects_[handle.index].device[static_cast<std::size_t>(device)].parent.has_value();
}

std::uint64_t& MaterializedArtifact::placed_bytes(ShardAxis axis, std::size_t device) {
    if (is_sharded(axis)) { return stats_.sharded_bytes[device]; }
    return axis == ShardAxis::Replicated ? stats_.replicated_bytes[device]
                                         : stats_.local_bytes[device];
}

std::span<const ObjectHandle> MaterializedArtifact::staged_parents(int device) const {
    return staged_parents_.at(static_cast<std::size_t>(device));
}

void MaterializedArtifact::replace_staged_parents(int device, std::unique_ptr<DeviceArena> storage,
                                                  std::span<const WeightParent> parents) {
    const auto slot = static_cast<std::size_t>(device);
    auto& staged    = staged_parents_.at(slot);
    if (parents.size() != staged.size() || (!staged.empty() && storage == nullptr)) {
        throw ArtifactError("every staged parent needs its replacement");
    }
    for (std::size_t i = 0; i < staged.size(); ++i) {
        const auto& parent = device_parent(staged[i], device);
        if (parents[i].data == nullptr || parents[i].geometry.shape != parent.geometry.shape) {
            throw ArtifactError("a staged parent's replacement differs in shape");
        }
    }
    for (std::size_t i = 0; i < staged.size(); ++i) {
        auto& backing   = objects_[staged[i].index].device[slot];
        auto& placed    = placed_bytes(backing.shard.axis, slot);
        placed          = placed - backing.parent->geometry.bytes + parents[i].geometry.bytes;
        *backing.parent = parents[i];
    }
    if (storage != nullptr) {
        stats_.device_capacity_bytes += storage->capacity();
        stats_.per_device_capacity_bytes[slot] += storage->capacity();
    }
    staged.clear();
    staging_[slot].reset();
    replaced_[slot] = std::move(storage);
}

MaterializedArtifact materialize(const Reader& reader, MaterializationPlan&& plan,
                                 std::span<DeviceContext* const> devices,
                                 const StartupObserver* startup_observer) {
    if (plan.source != &reader || plan.object_count != reader.directory().objects.size()) {
        throw ArtifactError("materialization plan belongs to another load session");
    }
    if (plan.device_count < 1 || plan.device_count > static_cast<int>(kMaximumDevices) ||
        devices.size() != static_cast<std::size_t>(plan.device_count)) {
        throw ArtifactError("materialization devices differ from the plan device count");
    }
    const StartupObserver no_observer;
    const auto& observer = startup_observer ? *startup_observer : no_observer;
    std::uint64_t total  = 0;
    for (const auto& placement : plan.device_objects) {
        if (placement.copies.empty()) {
            total = checked_add(total, placement.bytes, "device payload bytes");
        }
        for (const auto& copy : placement.copies) {
            total = checked_add(total, copy.bytes, "device payload bytes");
        }
    }
    // Progress counts the host-mapped bytes too (64.6 GiB for Flash-Next, read before the uploads):
    // without them the percentage and the ETA would ignore most of the load.
    std::uint64_t host_total = 0;
    for (const auto& placement : plan.host_mapped_objects) {
        host_total = checked_add(host_total, reader.directory().tensor(placement.object).bytes,
                                 "host-mapped payload bytes");
    }
    const std::uint64_t all_total = checked_add(total, host_total, "weight payload bytes");
    StartupPhaseScope phase(observer, StartupPhase::WeightsMaterialize, StartupProgressUnit::Bytes,
                            all_total);
    DeviceSelection selection(devices);
    MaterializedArtifact out;
    out.objects_.resize(plan.object_count);
    out.stats_.device_count          = plan.device_count;
    out.stats_.file_bytes            = reader.file_bytes();
    out.stats_.read_bytes            = plan.prior_read_bytes;
    out.stats_.owned_value_bytes     = plan.owned_value_bytes;
    out.stats_.device_capacity_bytes = plan.device_capacity_bytes;
    out.stats_.host_object_count     = plan.host_objects.size();
    // A shard's plane alignment gaps are bytes no copy writes; they must read as zero, like the
    // padding of a stored parent. A device holding a shard therefore gets a ZeroFill::Yes arena,
    // zeroed before the constructor returns and so before any shard upload starts. Arenas without
    // shards (every arena at tp 1) are not zeroed.
    std::array<bool, kMaximumDevices> holds_shard{}, stages_shard{};
    for (const auto& placement : plan.device_objects) {
        if (is_sharded(placement.axis) && placement.device >= 0 &&
            placement.device < plan.device_count) {
            auto& holds = placement.staged ? stages_shard : holds_shard;
            holds[static_cast<std::size_t>(placement.device)] = true;
        }
    }
    const auto device_arena = [&](std::size_t device, std::uint64_t bytes, bool shard) {
        if (bytes > std::numeric_limits<std::size_t>::max()) {
            throw ArtifactError("device backing exceeds size_t");
        }
        if (bytes == 0) { return std::unique_ptr<DeviceArena>(); }
        selection.select(device);
        try {
            return std::make_unique<DeviceArena>(static_cast<std::size_t>(bytes),
                                                 shard ? ZeroFill::Yes : ZeroFill::No);
        } catch (const std::exception& error) {
            throw ArtifactError("device " + std::to_string(devices[device]->device) +
                                " weight arena of " + std::to_string(bytes) +
                                " bytes: " + error.what());
        }
    };
    std::uint64_t capacity = 0;
    for (std::size_t device = 0; device < devices.size(); ++device) {
        const auto bytes = plan.per_device_capacity_bytes[device];
        capacity         = checked_add(capacity, bytes, "device capacity");
        out.stats_.per_device_capacity_bytes[device] = bytes;
        out.arenas_[device] = device_arena(device, bytes, holds_shard[device]);
        out.staging_[device] =
            device_arena(device, plan.per_device_staged_bytes[device], stages_shard[device]);
    }
    if (capacity != plan.device_capacity_bytes) {
        throw ArtifactError("device capacity differs from its per-device sum");
    }
    for (auto& placement : plan.host_objects) {
        reader.validate_object(placement.object);
        auto& storage = out.objects_.at(placement.object.index);
        if (!storage.host_data.empty()) { throw ArtifactError("duplicate Host placement"); }
        const auto& object = reader.directory().object(placement.object);
        if (placement.data.empty()) {
            placement.data = reader.read_object(placement.object);
            out.stats_.read_bytes =
                checked_add(out.stats_.read_bytes, placement.data.size(), "Host read bytes");
        }
        if (placement.data.size() != object_bytes(object)) {
            throw ArtifactError("Host placement size differs from object");
        }
        storage.host_data = std::move(placement.data);
        out.stats_.retained_host_bytes =
            checked_add(out.stats_.retained_host_bytes, storage.host_data.size(), "retained bytes");
        if (std::holds_alternative<TensorObject>(object)) {
            const auto& geometry = reader.geometry(placement.object);
            const auto divisor =
                read_divisor(reader, placement.object, geometry, storage.host_data, out.stats_);
            storage.host = WeightParent{geometry, storage.host_data.data(), divisor};
        }
    }
    if (!plan.host_mapped_objects.empty()) {
        // One mapped page-locked allocation for every device: the parents' bytes are read into
        // it once and never uploaded, and each device's parent is that device's address of them.
        // Pinned fallback (artifact/host_residency.h): above the page-locked limit, or when
        // that allocation fails (Windows WDDM / WSL2 cap page-locked memory at about half the
        // RAM), the parents that allow it go to pageable memory instead.
        if (plan.host_mapped_bytes > std::numeric_limits<std::size_t>::max()) {
            throw ArtifactError("host-mapped backing exceeds size_t");
        }
        // Exclusive tier: the page-locked layout without the tails, plus the spare room.
        std::vector<HostMappedPlacement> compact = plan.host_mapped_objects;
        std::uint64_t host_mapped_total          = plan.host_mapped_bytes;
        std::uint64_t tail_total                 = 0;
        for (const auto& placement : compact) { tail_total += placement.tail_bytes; }
        if (tail_total != 0) {
            std::uint64_t compact_end = 0;
            for (auto& placement : compact) {
                placement.bytes += placement.spare_bytes - placement.tail_bytes;
                placement.offset = align_up(compact_end, placement.alignment, "exclusive offset");
                compact_end = checked_add(placement.offset, placement.bytes, "exclusive bytes");
            }
            host_mapped_total = compact_end;
            out.host_tails_   = std::make_unique<HostTails>();
            out.host_tails_->buffer =
                std::make_unique<PageableHostBuffer>(static_cast<std::size_t>(tail_total));
        }
        // An earlier Engine of this process left these exact parents page-locked (unload and
        // load): adopt them, with the residency it chose, instead of allocating and reading.
        std::shared_ptr<RetainedHostWeights> retained = std::move(plan.retained_host);
        const bool adopt =
            retained != nullptr && tail_total == 0 && retained->matches(plan, reader.artifact_id());
        const std::span<const HostMappedPlacement> placements(compact);
        // Load-only copies (plan.host_pageable_ranked): every ranked parent pageable, the rank 0
        // parents alone page-locked, whatever the limit.
        const bool ranked_pageable = !adopt && plan.host_pageable_ranked && tail_total == 0;
        HostResidency ranked;
        // The ranked parents stored whole in one artifact file are mapped from it instead of read:
        // the copy to the devices reads them through the page cache, which the kernel can reclaim,
        // and the pageable allocation holds only the others.
        std::vector<std::optional<ReadSegment>> in_file(placements.size());
        std::size_t file_objects = 0;
        if (ranked_pageable) {
            ranked                     = plan_host_residency(placements, host_mapped_total, 0);
            std::uint64_t pageable_end = 0;
            for (std::size_t i = 0; i < placements.size(); ++i) {
                if (ranked.pageable[i] == 0) { continue; }
                in_file[i] = pageable_file_range(reader, placements[i]);
                if (in_file[i]) {
                    ++file_objects;
                    out.stats_.host_pageable_mapped_bytes += placements[i].bytes;
                    continue;
                }
                ranked.offset[i] =
                    align_up(pageable_end, placements[i].alignment, "pageable offset");
                pageable_end = checked_add(ranked.offset[i], placements[i].bytes, "pageable bytes");
            }
            ranked.pageable_bytes = pageable_end;
        }
        // What is read into host memory or page-locked; mapped parents stay in the page cache.
        if (!adopt) {
            require_host_memory(ranked_pageable ? ranked.pinned_bytes + ranked.pageable_bytes
                                                : host_mapped_total,
                                plan.host_memory_hint);
        }
        const std::uint64_t pinned_weights =
            ranked_pageable ? ranked.pinned_bytes : host_mapped_total;
        std::uint64_t pinned_limit =
            adopt ? retained->host_pinned_limit_bytes : host_pinned_limit(plan);
        const std::uint64_t reserved = plan.host_pinned_reserved_bytes;
        if (!adopt && pinned_limit == 0 && ram_guard_enabled()) {
            // Without an explicit limit, keep the page-locked part outside free CMA memory.
            const HostMemInfo memory = read_host_meminfo();
            pinned_limit = cma_pinned_limit(memory.total, memory.available, memory.cma_free,
                                            pinned_weights, reserved, kPinnedReserveBytes);
            if (pinned_limit != 0) {
                std::fprintf(stderr,
                             "host-mapped weights: %s of the available RAM is CMA (CmaFree), which "
                             "cannot be page-locked; page-locked limit %s (the kernel option "
                             "kho=off, or cma=0, frees it; --host-pinned-max-gib sets the limit "
                             "by hand)\n",
                             gib_text(memory.cma_free).c_str(), gib_text(pinned_limit).c_str());
            }
        }
        if (!adopt && pinned_limit != 0 && reserved >= pinned_limit) {
            const auto mib = [](std::uint64_t bytes) {
                return std::to_string((bytes + (1ULL << 20) - 1) >> 20) + " MiB";
            };
            throw ArtifactError("host-mapped weights: the page-locked limit of " +
                                mib(pinned_limit) + " leaves nothing for them after the " +
                                mib(reserved) +
                                " of Host KV planes of --kv-ram-active; raise the limit "
                                "(--host-pinned-max-gib / NINFER_HOST_PINNED_MAX_GIB) or drop "
                                "--kv-ram-active");
        }
        // The weights' share of the limit (0 = none): what the Engine's later page-locked
        // buffers inside it leave.
        const std::uint64_t limit          = pinned_limit != 0 ? pinned_limit - reserved : 0;
        const bool may_split               = any_pageable_candidate(placements);
        out.stats_.host_pinned_limit_bytes = pinned_limit;
        HostResidency residency;
        bool placed_whole = false;
        if (ranked_pageable) {
            residency = ranked;
            if (limit != 0 && residency.pinned_bytes > limit) {
                throw ArtifactError(
                    "host-mapped weights: the parents that must stay page-locked need " +
                    gib_text(residency.pinned_bytes) + ", more than the " + gib_text(limit) +
                    " allowed (--host-pinned-max-gib / NINFER_HOST_PINNED_MAX_GIB, or free CMA "
                    "memory); drop --embedding-host or raise the limit");
            }
            if (residency.pinned_bytes != 0) {
                out.host_mapped_ = std::make_unique<PinnedHostBuffer>(
                    static_cast<std::size_t>(residency.pinned_bytes), HostMapping::Yes,
                    PinnedHostPages::Huge);
            }
            if (residency.pageable_bytes != 0) {
                out.host_pageable_ = std::make_unique<PageableHostBuffer>(
                    static_cast<std::size_t>(residency.pageable_bytes));
            }
            placed_whole = true;
        }
        if (adopt) {
            out.host_mapped_                    = std::move(retained->pinned);
            out.host_pageable_                  = std::move(retained->pageable);
            residency                           = retained->residency;
            out.stats_.host_pinned_alloc_failed = retained->host_pinned_alloc_failed;
            out.stats_.host_mapped_retained     = true;
            placed_whole                        = true;
        }
        // Even without pageable candidates, an explicit cap must hold. The residency planner
        // below reports mandatory pinned bytes above the budget and refuses before allocation.
        if (!adopt && !placed_whole && (limit == 0 || limit >= host_mapped_total)) {
            try {
                out.host_mapped_ =
                    std::make_unique<PinnedHostBuffer>(static_cast<std::size_t>(host_mapped_total),
                                                       HostMapping::Yes, PinnedHostPages::Huge);
                residency = plan_host_residency(placements, host_mapped_total, host_mapped_total);
                placed_whole = true;
            } catch (const std::exception& error) {
                if (!may_split) {
                    throw ArtifactError("host-mapped weight buffer of " +
                                        std::to_string(host_mapped_total) +
                                        " bytes: " + error.what());
                }
                out.stats_.host_pinned_alloc_failed = true;
                std::fprintf(stderr,
                             "host-mapped weights: the page-locked allocation of %s failed (%s); "
                             "keeping part of the expert banks in pageable memory\n",
                             gib_text(host_mapped_total).c_str(), error.what());
            }
        }
        if (!placed_whole && !adopt) {
            // The first try leaves room for the engine's other page-locked buffers (Host KV,
            // StateImages, mailboxes, the staging ring, the Host KV planes of --kv-ram-active)
            // unless the limit is explicit; every failed try steps down.
            const std::uint64_t reserve =
                std::min(host_mapped_total, kPinnedReserveBytes + reserved);
            std::uint64_t budget =
                limit != 0 && limit < host_mapped_total ? limit : host_mapped_total - reserve;
            for (;;) {
                residency = plan_host_residency(placements, host_mapped_total, budget);
                if (residency.required_pinned_bytes > budget) {
                    throw ArtifactError(
                        "host-mapped weights: the parents that must stay page-locked need " +
                        gib_text(residency.required_pinned_bytes) + " (" +
                        std::to_string(residency.required_pinned_bytes) +
                        " bytes), more than the " + gib_text(budget) + " (" +
                        std::to_string(budget) + " bytes)" +
                        " allowed (--host-pinned-max-gib / NINFER_HOST_PINNED_MAX_GIB, or what "
                        "the driver grants); drop --embedding-host or raise the limit");
                }
                try {
                    out.host_mapped_.reset();
                    if (residency.pinned_bytes != 0) {
                        out.host_mapped_ = std::make_unique<PinnedHostBuffer>(
                            static_cast<std::size_t>(residency.pinned_bytes), HostMapping::Yes,
                            PinnedHostPages::Huge);
                    }
                    break;
                } catch (const std::exception& error) {
                    const std::uint64_t next = residency.pinned_bytes > kPinnedStepBytes
                                                   ? residency.pinned_bytes - kPinnedStepBytes
                                                   : 0;
                    std::fprintf(stderr,
                                 "host-mapped weights: page-locked allocation of %s failed "
                                 "(%s)%s\n",
                                 gib_text(residency.pinned_bytes).c_str(), error.what(),
                                 next >= residency.required_pinned_bytes ? "; trying less" : "");
                    if (next < residency.required_pinned_bytes || residency.pinned_bytes == 0) {
                        throw ArtifactError("host-mapped weight buffer of " +
                                            std::to_string(residency.pinned_bytes) +
                                            " bytes: " + error.what());
                    }
                    budget = next;
                }
            }
            if (residency.pageable_bytes != 0) {
                out.host_pageable_ = std::make_unique<PageableHostBuffer>(
                    static_cast<std::size_t>(residency.pageable_bytes));
            }
            std::fprintf(stderr,
                         "host-mapped weights: %s page-locked (%zu of %zu parents), %s pageable "
                         "(%zu parents: the CPU reads them in place, device copies go through "
                         "pinned staging)%s\n",
                         gib_text(residency.pinned_bytes).c_str(),
                         placements.size() - residency.pageable_objects, placements.size(),
                         gib_text(residency.pageable_bytes).c_str(), residency.pageable_objects,
                         limit != 0 ? (", limit " + gib_text(limit)).c_str() : "");
        }
        auto* host = out.host_mapped_ ? static_cast<std::byte*>(out.host_mapped_->data()) : nullptr;
        auto* pageable =
            out.host_pageable_ ? static_cast<std::byte*>(out.host_pageable_->data()) : nullptr;
        reader.open_all(); // parallel_read below must not race a lazy continuation open
        std::array<const std::byte*, kMaximumDevices> mapped{};
        for (std::size_t device = 0; device < devices.size() && out.host_mapped_; ++device) {
            selection.select(device);
            mapped[device] = static_cast<const std::byte*>(out.host_mapped_->device_data());
        }
        // The placement's bytes in the allocation the residency gave it, or in its file mapping
        // (read-only: the loop below neither reads into nor zero-fills a mapped parent).
        std::vector<const std::byte*> mapped_from_file(plan.host_mapped_objects.size(), nullptr);
        const auto bytes_of = [&](std::size_t i) {
            const auto& placement = plan.host_mapped_objects[i];
            if (mapped_from_file[i] != nullptr) {
                return std::span(const_cast<std::byte*>(mapped_from_file[i]),
                                 static_cast<std::size_t>(placement.bytes));
            }
            std::byte* base = residency.pageable[i] != 0 ? pageable : host;
            return std::span(base + residency.offset[i],
                             static_cast<std::size_t>(placement.bytes - placement.tail_bytes));
        };
        std::uint64_t end = 0;
        std::vector<HostRead> reads;
        std::vector<PrefetchPiece> prefetch;
        reads.reserve(plan.host_mapped_objects.size() * 2);
        std::vector<const std::byte*> tail_of(plan.host_mapped_objects.size(), nullptr);
        std::size_t tail_used = 0;
        std::vector<bool> placed(out.objects_.size(), false);
        for (std::size_t i = 0; i < plan.host_mapped_objects.size(); ++i) {
            const auto& placement = plan.host_mapped_objects[i];
            reader.validate_object(placement.object);
            const auto& geometry   = reader.geometry(placement.object);
            const auto& descriptor = reader.directory().tensor(placement.object);
            const auto& object     = out.objects_.at(placement.object.index);
            if (placement.bytes != geometry.bytes || descriptor.bytes > placement.bytes ||
                !placement.alignment || placement.offset < end ||
                placement.offset % placement.alignment ||
                checked_add(placement.offset, placement.bytes, "host-mapped end") >
                    plan.host_mapped_bytes ||
                placed.at(placement.object.index) ||
                std::any_of(object.device.begin(), object.device.end(),
                            [](const auto& backing) { return backing.parent.has_value(); })) {
                throw ArtifactError("invalid or duplicate host-mapped placement");
            }
            placed[placement.object.index] = true;
            end                            = placement.offset + placement.bytes;
            if (in_file[i]) {
                const ReadSegment& segment = *in_file[i];
                auto mapping               = std::make_unique<FileMapping>(
                    reader.file_path(segment.file_index), segment.file_offset, segment.bytes,
                    MADV_SEQUENTIAL); // one pass, front to back
                mapped_from_file[i] = mapping->data();
                prefetch.push_back(
                    {segment.file_index, segment.file_offset, segment.bytes, mapping->data()});
                out.pageable_file_mappings_.push_back(std::move(mapping));
                continue;
            }
            std::uint64_t rearranged_end = 0;
            for (const HostRearrangement& r : placement.rearranged) {
                if (r.apply == nullptr || r.unit_bytes == 0 || r.offset < rearranged_end ||
                    placement.tail_bytes != 0) {
                    throw ArtifactError("invalid host-mapped rearrangement");
                }
                rearranged_end =
                    checked_add(r.offset, checked_mul(r.unit_bytes, r.units, "rearranged bytes"),
                                "rearranged end");
                if (rearranged_end > descriptor.bytes) {
                    throw ArtifactError("host-mapped rearrangement beyond the stored parent");
                }
            }
            const auto bytes = bytes_of(i);
            auto payload     = static_cast<std::size_t>(descriptor.bytes);
            if (placement.tail_bytes != 0) {
                // Exclusive tier: payload and parent are the same size in these formats.
                if (descriptor.bytes != placement.bytes) {
                    throw ArtifactError("exclusive tier: the expert bank's stored payload is "
                                        "shorter than its parent, so its tail cannot be split off");
                }
                payload = bytes.size();
                std::span<std::byte> tail(static_cast<std::byte*>(out.host_tails_->buffer->data()) +
                                              tail_used,
                                          static_cast<std::size_t>(placement.tail_bytes));
                reads.push_back({descriptor.offset + payload, tail});
                tail_of[i] = tail.data();
                tail_used += placement.tail_bytes;
            }
            if (adopt) { continue; } // the bytes are in place already
            reads.push_back({descriptor.offset, bytes.first(payload), placement.rearranged});
            // Padding after the stored payload reads as zero, as in a device arena.
            std::fill(bytes.begin() + static_cast<std::ptrdiff_t>(payload), bytes.end(),
                      std::byte{0});
            out.stats_.read_bytes =
                checked_add(out.stats_.read_bytes, descriptor.bytes, "host-mapped read bytes");
        }
        if (!prefetch.empty()) {
            out.pageable_prefetch_ = std::make_unique<PageCachePrefetch>(reader, prefetch);
        }
        if (!reads.empty()) {
            parallel_read(reader, reads,
                          [&](std::uint64_t read) { phase.progress(read, all_total); });
        }
        for (std::size_t i = 0; i < plan.host_mapped_objects.size(); ++i) {
            const auto& placement = plan.host_mapped_objects[i];
            const auto& geometry  = reader.geometry(placement.object);
            auto& object          = out.objects_.at(placement.object.index);
            const auto bytes      = bytes_of(i);
            const auto divisor =
                read_divisor(reader, placement.object, geometry, bytes, out.stats_);
            const bool in_pageable = residency.pageable[i] != 0;
            for (std::size_t device = 0; device < devices.size(); ++device) {
                auto& backing = object.device[device];
                // A pageable parent has one host address for every device (no device mapping:
                // only the CPU reads it in place, devices receive copies through pinned staging).
                const std::byte* base =
                    in_pageable ? bytes.data() : mapped[device] + residency.offset[i];
                backing.parent = WeightParent{geometry, base, divisor};
                if (tail_of[i] != nullptr) { out.host_tails_->parent_tail[base] = tail_of[i]; }
                backing.shard = {ShardAxis::HostMapped, {}, geometry.shape};
                if (!in_pageable) { // exclusive tier: without the tail, with the spare room
                    out.stats_.per_device_host_mapped_bytes[device] +=
                        placement.bytes + placement.spare_bytes - placement.tail_bytes;
                }
            }
        }
        out.stats_.host_mapped_bytes            = residency.pinned_bytes;
        out.stats_.host_pageable_bytes          = residency.pageable_bytes;
        out.stats_.host_pageable_objects        = residency.pageable_objects - file_objects;
        out.stats_.host_pageable_mapped_objects = file_objects;
        out.stats_.host_mapped_objects          = plan.host_mapped_objects.size();
        if (tail_total == 0) {
            // What release_host_weights() hands out with the bytes at an unload.
            out.host_record_                           = std::make_shared<RetainedHostWeights>();
            out.host_record_->placements               = plan.host_mapped_objects;
            out.host_record_->bytes                    = plan.host_mapped_bytes;
            out.host_record_->residency                = residency;
            out.host_record_->artifact_id              = reader.artifact_id();
            out.host_record_->device_count             = plan.device_count;
            out.host_record_->host_pinned_limit_bytes  = out.stats_.host_pinned_limit_bytes;
            out.host_record_->host_pinned_alloc_failed = out.stats_.host_pinned_alloc_failed;
        }
    }
    for (const auto handle : plan.file_objects) {
        reader.validate_object(handle);
        auto& storage      = out.objects_.at(handle.index);
        const auto& object = reader.directory().object(handle);
        if (!storage.file.empty()) { throw ArtifactError("duplicate file-mapped placement"); }
        for (const auto& segment : reader.segments(object_offset(object), object_bytes(object))) {
            // Lookups touch scattered rows; read-ahead would only evict other pages.
            auto mapping =
                std::make_unique<FileMapping>(reader.file_path(segment.file_index),
                                              segment.file_offset, segment.bytes, MADV_RANDOM);
            storage.file.push_back({segment.destination_offset, segment.bytes, mapping->data()});
            out.mappings_.push_back(std::move(mapping));
        }
        if (std::holds_alternative<TensorObject>(object)) {
            storage.file_geometry = reader.geometry(handle);
        }
        out.stats_.mapped_file_bytes =
            checked_add(out.stats_.mapped_file_bytes, object_bytes(object), "mapped bytes");
    }
    std::vector<CopyRange> ranges;
    const auto add_ranges = [&](const TensorObject& descriptor, std::uint64_t source,
                                std::uint64_t bytes, std::byte* destination, std::size_t device) {
        for (const auto& segment :
             reader.segments(checked_add(descriptor.offset, source, "copy source"), bytes)) {
            ranges.push_back({segment.file_index, segment.file_offset,
                              checked_add(segment.file_offset, segment.bytes, "copy range"),
                              destination + segment.destination_offset, device});
        }
    };
    for (const auto& placement : plan.device_objects) {
        if (placement.device < 0 || placement.device >= plan.device_count) {
            throw ArtifactError("device placement names a device outside the plan");
        }
        const auto device    = static_cast<std::size_t>(placement.device);
        const auto& geometry = reader.geometry(placement.object);
        auto& object         = out.objects_.at(placement.object.index);
        auto& backing        = object.device[device];
        auto& arena          = placement.staged ? out.staging_[device] : out.arenas_[device];
        const bool sharded   = is_sharded(placement.axis);
        std::optional<TensorSlice> slice;
        if (sharded) { slice = tensor_slice(geometry, placement.axis, placement.ranges); }
        const auto& resident = slice ? slice->geometry : geometry;
        if (backing.parent || !arena || resident.bytes != placement.bytes ||
            (slice ? slice->copies != placement.copies
                   : !placement.ranges.empty() || !placement.copies.empty())) {
            throw ArtifactError("invalid or duplicate device placement");
        }
        auto storage      = arena->alloc_bytes(static_cast<std::size_t>(placement.bytes),
                                               static_cast<std::size_t>(placement.alignment));
        const auto offset = static_cast<std::uint64_t>(static_cast<std::byte*>(storage.data) -
                                                       static_cast<std::byte*>(arena->base()));
        if (offset != placement.offset) {
            throw ArtifactError("device offset differs from materialization plan");
        }
        // One divisor read per parent, shared by every device that holds it.
        std::optional<float> divisor;
        if (object.host) { divisor = object.host->weight_scale_divisor; }
        for (const auto& other : object.device) {
            if (!divisor && other.parent) { divisor = other.parent->weight_scale_divisor; }
        }
        if (!divisor) {
            divisor = read_divisor(reader, placement.object, geometry, {}, out.stats_);
        }
        backing.parent =
            WeightParent{resident, static_cast<const std::byte*>(storage.data), *divisor};
        backing.shard = {placement.axis, placement.ranges, geometry.shape};
        if (placement.staged) { out.staged_parents_[device].push_back(placement.object); }
        out.placed_bytes(placement.axis, device) += placement.bytes;
        auto* destination      = static_cast<std::byte*>(storage.data);
        const auto& descriptor = reader.directory().tensor(placement.object);
        if (sharded) {
            for (const auto& copy : placement.copies) {
                add_ranges(descriptor, copy.source_offset, copy.bytes,
                           destination + copy.dest_offset, device);
            }
        } else {
            add_ranges(descriptor, 0, descriptor.bytes, destination, device);
        }
    }
    for (const auto& object : out.objects_) {
        if (std::any_of(object.device.begin(), object.device.end(),
                        [](const auto& backing) { return backing.parent.has_value(); })) {
            ++out.stats_.device_object_count;
        }
    }
    if (ranges.empty()) {
        phase.complete(host_total, all_total);
        return out;
    }
    // Every device byte is written once. Sources may repeat: each device reads its own copy of
    // a replicated parent, and all copies are cut from the staged chunk independently below.
    {
        std::vector<const CopyRange*> written;
        written.reserve(ranges.size());
        for (const auto& range : ranges) { written.push_back(&range); }
        std::sort(written.begin(), written.end(), [](const auto* a, const auto* b) {
            return std::tie(a->device, a->destination) < std::tie(b->device, b->destination);
        });
        for (std::size_t i = 1; i < written.size(); ++i) {
            const auto& previous = *written[i - 1];
            if (previous.device == written[i]->device &&
                previous.destination + (previous.end - previous.begin) > written[i]->destination) {
                throw ArtifactError("device destination ranges overlap");
            }
        }
    }
    std::sort(ranges.begin(), ranges.end(), [](const auto& a, const auto& b) {
        return std::tie(a.file, a.begin) < std::tie(b.file, b.begin);
    });
    std::vector<ReadSpan> spans;
    std::uint64_t aligned_bytes = 0;
    for (const auto& range : ranges) {
        const auto begin = range.begin / kPayloadAlignment * kPayloadAlignment;
        if (spans.empty() || spans.back().file != range.file ||
            begin > align_up(spans.back().end, kPayloadAlignment, "direct range")) {
            spans.push_back({range.file, begin, range.end});
        } else {
            spans.back().end = std::max(spans.back().end, range.end);
        }
    }
    for (const auto& span : spans) {
        aligned_bytes = checked_add(
            aligned_bytes, align_up(span.end - span.begin, kPayloadAlignment, "direct range bytes"),
            "direct bytes");
    }
    const auto slot_bytes =
        static_cast<std::size_t>(std::min<std::uint64_t>(kSlotBytes, aligned_bytes));
    const auto slot_count = static_cast<std::size_t>(
        std::min<std::uint64_t>(kMaximumSlotCount, 1 + (aligned_bytes - 1) / slot_bytes));
    std::vector<std::unique_ptr<Slot>> slots;
    out.stats_.peak_staging_bytes = slot_bytes * slot_count;
    StartupPhaseScope pin_phase(observer, StartupPhase::WeightsStagingPin,
                                StartupProgressUnit::Bytes, out.stats_.peak_staging_bytes);
    for (std::size_t i = 0; i < slot_count; ++i) {
        slots.push_back(std::make_unique<Slot>(slot_bytes, selection));
    }
    pin_phase.complete();
    TransferCompletion completion{devices};
    std::size_t next_slot = 0;
    // Ranges before `live` ended before the current chunk. Later ranges may start inside a
    // range that is still being copied, so each chunk scans from `live` to its end.
    std::size_t live     = 0;
    std::uint64_t copied = 0;
    const auto start     = std::chrono::steady_clock::now();
    for (const auto& span : spans) {
        for (auto source = span.begin; source < span.end; source += slot_bytes) {
            auto& slot = *slots[next_slot++ % slot_count];
            slot.wait();
            const auto remaining = span.end - source;
            const auto request   = static_cast<std::size_t>(std::min<std::uint64_t>(
                slot_bytes, align_up(remaining, kPayloadAlignment, "direct block bytes")));
            const auto received  = reader.read_direct(span.file, source, {slot.data, request});
            if (received < std::min<std::uint64_t>(request, remaining)) {
                throw ArtifactError("direct read ended before the required payload");
            }
            out.stats_.read_bytes = checked_add(out.stats_.read_bytes, received, "read bytes");
            const auto chunk_end  = checked_add(source, received, "read block end");
            while (live < ranges.size() &&
                   (ranges[live].file < span.file ||
                    (ranges[live].file == span.file && ranges[live].end <= source))) {
                ++live;
            }
            for (std::size_t device = 0; device < devices.size(); ++device) {
                bool fed = false;
                for (auto i = live; i < ranges.size() && ranges[i].file == span.file &&
                                    ranges[i].begin < chunk_end;
                     ++i) {
                    const auto& range = ranges[i];
                    const auto begin  = std::max(source, range.begin);
                    const auto end    = std::min(chunk_end, range.end);
                    if (range.device != device || begin >= end) { continue; }
                    if (!fed) { selection.select(device); }
                    check_cuda(
                        cudaMemcpyAsync(range.destination + (begin - range.begin),
                                        static_cast<const std::byte*>(slot.data) + (begin - source),
                                        static_cast<std::size_t>(end - begin),
                                        cudaMemcpyHostToDevice, devices[device]->transfer_stream),
                        "upload weight bytes");
                    copied = checked_add(copied, end - begin, "copied bytes");
                    out.stats_.per_device_h2d_bytes[device] += end - begin;
                    fed = true;
                }
                if (fed) {
                    check_cuda(
                        cudaEventRecord(slot.events[device], devices[device]->transfer_stream),
                        "record weight staging completion");
                    slot.pending[device] = true;
                }
            }
            phase.progress(host_total + copied, all_total);
        }
    }
    for (const auto& slot : slots) { slot->wait(); }
    completion.finish();
    if (copied != total) { throw ArtifactError("incomplete device upload"); }
    out.stats_.h2d_bytes = copied;
    out.stats_.upload_seconds =
        std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
    slots.clear();
    phase.complete(host_total + copied, all_total);
    return out;
}

MaterializedArtifact materialize(const Reader& reader, MaterializationPlan&& plan,
                                 DeviceContext& device, const StartupObserver* startup_observer) {
    if (plan.device_count != 1) {
        throw ArtifactError("a multi-device materialization plan requires an ExecutionContext");
    }
    DeviceContext* const devices[] = {&device};
    return materialize(reader, std::move(plan), devices, startup_observer);
}

MaterializedArtifact materialize(const Reader& reader, MaterializationPlan&& plan,
                                 ExecutionContext& execution,
                                 const StartupObserver* startup_observer) {
    if (plan.device_count != execution.tp) {
        throw ArtifactError("materialization plan device count differs from the tensor-parallel "
                            "degree");
    }
    std::array<DeviceContext*, kMaximumDevices> devices{};
    for (int i = 0; i < execution.tp; ++i) {
        devices[static_cast<std::size_t>(i)] = &*execution.dev[static_cast<std::size_t>(i)];
    }
    return materialize(
        reader, std::move(plan),
        std::span<DeviceContext* const>(devices.data(), static_cast<std::size_t>(execution.tp)),
        startup_observer);
}

} // namespace ninfer::artifact
