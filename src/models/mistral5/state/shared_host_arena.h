#pragma once

// SharedHostArena: one range of page-locked Host memory, mapped at the same address for several
// devices and the CPU, whose physical backing can shrink and grow at runtime without moving any
// address. It backs the Host K/V planes of active KV in RAM: at tp 2 the two
// ranks keep identical K/V, so both read and write one copy in RAM instead of one each.
//
// The arena reserves one virtual address range (CUDA virtual memory management:
// cuMemAddressReserve) and backs it with physical granules of page-locked memory of the first
// device's host NUMA node (cuMemCreate, CU_MEM_LOCATION_TYPE_HOST_NUMA; 2 MiB), each mapped for
// every device of the arena and for the CPU. Most of the range is fixed: it is backed at
// construction and stays backed. A few byte ranges are elastic: only a prefix of each, its
// `mapped` bytes, needs backing. A granule is backed exactly when it intersects a fixed byte or
// the mapped prefix of some elastic range, so a prefix change maps or releases whole granules and
// a granule shared by two neighbours stays backed while either needs it. Addresses never change:
// tensors, kernel parameters and CUDA Graphs that hold pointers into the arena stay valid; only
// the bytes of a released granule are gone (reading or writing them faults), and a newly backed
// granule reads zero (zeroed by a kernel, uva_fill_async: the runtime's memset rejects ranges that
// span several such allocations).
//
// The owner keeps every device access inside backed bytes: it shrinks a prefix only after the
// device work that could touch the released bytes has completed, and grows it before handing the
// bytes out. Not thread-safe; releasing granules drains every device of the arena; zeroing newly
// backed granules completes on the supplied stream (of the first device) before set_mapped
// returns.

#include "core/arena.h"
#include "core/elastic_arena.h" // ElasticRangeSpec

#include <cuda_runtime_api.h>

#include <cstddef>
#include <cstdint>
#include <span>
#include <vector>

namespace ninfer::models::mistral5 {

class SharedHostArena {
public:
    // Reserves `bytes` mapped for `devices` (one or two, distinct; the first gives the NUMA node
    // and runs the zeroing) and backs every granule that intersects a fixed byte (outside all
    // `ranges`) or a range's initial prefix. Ranges must not overlap.
    SharedHostArena(std::span<const int> devices, std::size_t bytes,
                    std::span<const ElasticRangeSpec> ranges);
    ~SharedHostArena();

    SharedHostArena(const SharedHostArena&)            = delete;
    SharedHostArena& operator=(const SharedHostArena&) = delete;

    [[nodiscard]] DeviceSpan span() const noexcept { return {base_, bytes_}; }

    [[nodiscard]] std::span<const int> devices() const noexcept { return devices_; }

    [[nodiscard]] std::size_t granule() const noexcept { return granule_; }

    [[nodiscard]] std::size_t range_count() const noexcept { return ranges_.size(); }

    [[nodiscard]] const ElasticRangeSpec& range(std::size_t index) const {
        return ranges_.at(index);
    }

    // Physical bytes backing the arena now (whole granules).
    [[nodiscard]] std::size_t physical_bytes() const noexcept { return backed_ * granule_; }

    // Applies prefix mapped[i] to range i (one entry per range, each <= its extent): releases the
    // granules no longer needed first (after every device of the arena drained), then backs (and
    // zeroes, on `stream`, completed before returning) the newly needed ones. Throws on a
    // mapping/allocation failure: growth is rolled back, completed shrinks remain, and backing
    // matches the reported prefixes min(previous, requested). Retained granules keep their data.
    void set_mapped(std::span<const std::size_t> mapped, cudaStream_t stream);

private:
    void needed(std::span<const std::size_t> mapped, std::vector<std::uint8_t>& out) const;
    void back(std::size_t granule_index);
    void release(std::size_t granule_index) noexcept;
    void zero(std::size_t first_granule, std::size_t granules, cudaStream_t stream);
    void synchronize_devices() const;

    std::vector<int> devices_;
    int host_node_        = 0; // the first device's host NUMA node
    std::size_t bytes_    = 0;
    std::size_t granule_  = 0;
    std::byte* base_      = nullptr;
    std::size_t reserved_ = 0; // bytes_ rounded up to granules
    std::vector<ElasticRangeSpec> ranges_;
    std::vector<std::uint8_t> fixed_;        // [granules] intersects a fixed byte
    std::vector<unsigned long long> handle_; // [granules] CUmemGenericAllocationHandle or 0
    std::size_t backed_ = 0;
    std::vector<std::uint8_t> scratch_;
};

} // namespace ninfer::models::mistral5
