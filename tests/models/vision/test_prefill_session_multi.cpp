// vision::PrefillSession in multi-item mode (enable_multi_item) on one GPU with a fake encoder that
// writes each merged token's own tag: chunks cut by the session, by the caller after it (shorter
// than the session's length, as a lend cap or a rewrite frontier does) and at every width, over
// images next to each other, larger than a chunk, tiny and carried across chunks. Every image row a
// chunk reads must find its own tag in Chunk::embeddings at its index in Chunk::token_positions,
// every item must be encoded once, and the handoff never holds more than its tokens. With two
// devices the same runs at tp 2 check the receiving rank's copy too. Skips (77) without a device.

#include "core/device.h"
#include "models/vision/prefill_session.h"
#include "models/vision/prompt_media.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <iostream>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

namespace v = ninfer::models::vision;

namespace {

constexpr std::int32_t kHidden       = 8;   // merged token width
constexpr std::uint32_t kMaxItem     = 64;  // merged tokens of the largest item
constexpr std::uint32_t kHandoff     = 160; // multi-item handoff tokens
constexpr std::size_t kPatchFeatures = 4;
constexpr std::size_t kGeneral       = 8192;  // bytes of the general prefix
constexpr std::size_t kEncodePeak    = 12288; // bytes of the fake encode region

int failures = 0;

void check(bool ok, const std::string& what) {
    if (!ok) {
        ++failures;
        std::cerr << "FAIL: " << what << "\n";
    }
}

void cuda(cudaError_t error, const char* what) {
    if (error != cudaSuccess) {
        throw std::runtime_error(std::string(what) + ": " + cudaGetErrorString(error));
    }
}

// The tag of item `item`'s merged token `row`: every element of the token holds it.
std::uint16_t tag(std::uint32_t item, std::size_t row) {
    return static_cast<std::uint16_t>(0x1000U * (item + 1U) + row);
}

struct Image {
    std::size_t begin;
    std::size_t tokens;
};

struct Rig {
    std::vector<std::unique_ptr<ninfer::DeviceContext>> devices;
    std::vector<void*> memory;
    std::vector<v::WorkspacePlan> plans;

    ~Rig() {
        for (void* p : memory) { cudaFree(p); }
    }
};

// One prefill of a `prompt`-token prompt over `images`, chunks of `width` tokens, the caller
// cutting `caller_cut` tokens off every chunk the session left longer than that.
void run(int ranks, std::size_t prompt, const std::vector<Image>& images, std::uint32_t width,
         std::uint32_t caller_cut, const std::string& name) {
    Rig rig;
    v::WorkspacePlan plan = v::plan_encoder_workspace(kHidden, kMaxItem, kGeneral, 0);
    v::complete_encoder_workspace(plan, kEncodePeak);
    v::reserve_multi_item_handoff(plan, kHandoff);
    rig.plans.push_back(plan);
    if (ranks == 2) { rig.plans.push_back(v::plan_receiver_workspace(plan)); }
    std::vector<v::Rank> bindings;
    for (int r = 0; r < ranks; ++r) {
        rig.devices.push_back(std::make_unique<ninfer::DeviceContext>(r));
        cuda(cudaSetDevice(r), "set device");
        void* p = nullptr;
        cuda(cudaMalloc(&p, rig.plans[static_cast<std::size_t>(r)].capacity_bytes), "workspace");
        cuda(cudaMemset(p, 0, rig.plans[static_cast<std::size_t>(r)].capacity_bytes), "clear");
        cuda(cudaDeviceSynchronize(), "clear sync"); // the session streams do not order after it
        rig.memory.push_back(p);
        bindings.push_back(
            v::Rank{rig.devices.back().get(),
                    ninfer::DeviceSpan{p, rig.plans[static_cast<std::size_t>(r)].capacity_bytes},
                    &rig.plans[static_cast<std::size_t>(r)]});
    }
    cuda(cudaSetDevice(0), "set device");

    std::vector<v::Item> items;
    std::vector<std::shared_ptr<const v::Payload>> payloads;
    std::vector<v::UseSpan> uses;
    for (std::size_t i = 0; i < images.size(); ++i) {
        v::Item item;
        item.patch_count = images[i].tokens * 4;
        item.token_spans = {v::TokenSpan{images[i].begin, images[i].tokens}};
        items.push_back(item);
        auto payload            = std::make_shared<v::Payload>();
        payload->patch_elements = item.patch_count * kPatchFeatures;
        payload->patches        = std::make_unique<std::uint16_t[]>(payload->patch_elements);
        payloads.push_back(payload);
        uses.push_back(v::UseSpan{static_cast<std::uint32_t>(images[i].begin),
                                  static_cast<std::uint32_t>(images[i].begin + images[i].tokens),
                                  static_cast<std::uint32_t>(i)});
    }
    std::vector<int> encodes(images.size(), 0);
    auto encode = [&](std::uint32_t item, std::span<const std::uint16_t>, ninfer::Tensor& output,
                      const v::Rank& rank) {
        ++encodes[item];
        const auto merged = static_cast<std::size_t>(output.ne[1]);
        std::vector<std::uint16_t> host(merged * kHidden);
        for (std::size_t row = 0; row < merged; ++row) {
            std::fill_n(host.begin() + static_cast<std::ptrdiff_t>(row * kHidden), kHidden,
                        tag(item, row));
        }
        cuda(cudaMemcpyAsync(output.data, host.data(), host.size() * 2, cudaMemcpyHostToDevice,
                             rank.device->stream),
             "encode");
        cuda(cudaStreamSynchronize(rank.device->stream), "encode sync");
    };
    std::size_t peak = 0;
    v::PrefillSession session(std::span<const v::Rank>(bindings.data(), bindings.size()), 0, items,
                              payloads, prompt, uses, kPatchFeatures, encode, peak);
    session.enable_multi_item(kHandoff);

    std::uint32_t begin = 0;
    while (begin < prompt) {
        const v::Chunk chunk = session.prepare_chunk(begin, width);
        std::uint32_t len    = static_cast<std::uint32_t>(chunk.length);
        if (len > caller_cut + 1 && caller_cut != 0) {
            len -= caller_cut;
        } // a cut after the session's
        if (chunk.item) {
            for (int r = 0; r < ranks; ++r) {
                const ninfer::Tensor& all = r == 0 ? chunk.embeddings : chunk.peer_embeddings;
                cuda(cudaSetDevice(r), "set device");
                cuda(cudaDeviceSynchronize(), "sync");
                std::vector<std::uint16_t> host(static_cast<std::size_t>(all.numel()));
                cuda(cudaMemcpy(host.data(), all.data, host.size() * 2, cudaMemcpyDeviceToHost),
                     "read");
                for (std::size_t i = 0; i < images.size(); ++i) {
                    for (std::size_t row = 0; row < images[i].tokens; ++row) {
                        const auto position = static_cast<std::int32_t>(images[i].begin + row);
                        if (position < static_cast<std::int32_t>(begin) ||
                            position >= static_cast<std::int32_t>(begin + len)) {
                            continue;
                        }
                        const auto at     = std::lower_bound(chunk.token_positions.begin(),
                                                             chunk.token_positions.end(), position);
                        const bool listed = at != chunk.token_positions.end() && *at == position;
                        check(listed,
                              name + ": position " + std::to_string(position) + " not listed");
                        if (!listed) { continue; }
                        const auto index =
                            static_cast<std::size_t>(at - chunk.token_positions.begin());
                        const std::uint16_t got = host[index * kHidden + (row % kHidden)];
                        check(got == tag(static_cast<std::uint32_t>(i), row),
                              name + " rank " + std::to_string(r) + ": position " +
                                  std::to_string(position) + " reads " + std::to_string(got) +
                                  ", expected " +
                                  std::to_string(tag(static_cast<std::uint32_t>(i), row)));
                    }
                }
            }
            cuda(cudaSetDevice(0), "set device");
        }
        session.release_encoded_payloads();
        begin += len;
    }
    session.retire_handoff();
    for (std::size_t i = 0; i < images.size(); ++i) {
        check(encodes[i] == 1, name + ": image " + std::to_string(i) + " encoded " +
                                   std::to_string(encodes[i]) + "x");
    }
    check(peak <= static_cast<std::size_t>(kHandoff) * kHidden * 2,
          name + ": handoff peak over its tokens");
}

} // namespace

int main() {
    int count = 0;
    if (cudaGetDeviceCount(&count) != cudaSuccess || count == 0) {
        std::cout << "SKIP: no CUDA device\n";
        return 77;
    }
    try {
        // Adjacent images, a large one, tiny ones next to a large one, one per chunk and several.
        const std::vector<Image> images{{10, 30},  {40, 64},  {104, 2}, {106, 64}, {200, 1},
                                        {201, 50}, {300, 64}, {370, 3}, {380, 40}};
        for (int ranks = 1; ranks <= std::min(count, 2); ++ranks) {
            for (const std::uint32_t width : {7U, 33U, 64U, 100U, 257U, 1000U}) {
                for (const std::uint32_t cut : {0U, 1U, 5U, 29U}) {
                    run(ranks, 480, images, width, cut,
                        "tp" + std::to_string(ranks) + " width " + std::to_string(width) + " cut " +
                            std::to_string(cut));
                }
            }
        }
    } catch (const std::exception& error) {
        std::cerr << "FAIL: " << error.what() << "\n";
        return 1;
    }
    if (failures != 0) {
        std::cerr << failures << " failure(s)\n";
        return 1;
    }
    std::cout << "OK vision prefill session multi-item\n";
    return 0;
}
