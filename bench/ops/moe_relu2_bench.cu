// Measures the relu² routed experts (moe_relu2.h) at kMoeM5Nano (H 768, I 4096, 512 experts,
// top-10, mxfp4) and, as the prefill reference in the same binary, moe_bank_capped_swiglu (nvfp4
// and mxfp8 A16) at H 768, F 4096, 512 experts, top-10.
//
//   bank    moe_bank_relu2 over one bank of all 512 experts (two banks alternate between calls).
//   swiglu  moe_bank_capped_swiglu over one bank of all 512 experts, --swiglu formats.
//   grouped moe_grouped_relu2 over a pool holding all 512 experts (slot table a permutation).
//   slots   moe_slots_relu2: a chain of --chain calls, each with its own slot table and U = --hits
//           resident experts on slots no other call reads (cold weights), every token routed to
//           --hits of them and to 10 - hits experts that are not resident.
// The relu² inputs are positive and every row of W1 has one sign, positive with probability
// --active: the neurons with a nonzero h are that share of an expert's, the same for every token.
// Routing (bank, swiglu, grouped): every token 10 distinct random experts of 512. One CUDA graph
// holds the calls; reported per call: median and minimum over --repeat graph launches, the bytes
// of the distinct experts read (swiglu: codes and scales of its three matrices), GB/s, and
// TFLOP/s = 2 * (multiply-adds of the routed positions) / median (relu²: 2 I H per position;
// swiglu: 3 F H). One JSON object per line.
#include "ninfer/ops/moe_bank.h"
#include "ninfer/ops/moe_relu2.h"

#include "core/device.h"
#include "core/weight_view.h"
#include "ninfer_bench_common.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <array>
#include <cstdio>
#include <cstdlib>
#include <memory>
#include <numeric>
#include <random>
#include <set>
#include <stdexcept>
#include <string>
#include <vector>

using namespace ninfer;

namespace {

constexpr int kH = ops::kMoeM5Nano.hidden, kI = ops::kMoeM5Nano.intermediate;
constexpr int kE = ops::kMoeM5Nano.experts, kK = ops::kMoeM5Nano.top_k;
constexpr double kExpertBytes = static_cast<double>(ops::kMoeM5Nano.expert_bytes());

struct Options {
    std::vector<std::string> ops{"bank", "swiglu", "grouped", "slots"};
    std::vector<std::string> swiglu{"nvfp4", "mxfp8"};
    std::vector<int> tokens{1, 8, 64, 512, 4096};
    std::vector<int> slot_tokens{1, 2, 4, 8};
    std::vector<int> hits{5, 10};
    int chain = 64, wide_calls = 4, warmup = 3, repeat = 20;
    double active   = 0.15; // Mistral 5 Nano: 0.13 to 0.17 per column, 0.14 to 0.18 in a round
    double peak_gbs = 855.0;
};

std::vector<std::string> split(const std::string& text) {
    std::vector<std::string> out;
    std::size_t start = 0;
    while (start < text.size()) {
        const auto end = text.find(',', start);
        out.push_back(text.substr(start, end - start));
        if (end == std::string::npos) break;
        start = end + 1;
    }
    return out;
}

std::vector<int> ints(const std::string& text) {
    std::vector<int> out;
    for (const auto& s : split(text)) out.push_back(std::stoi(s));
    return out;
}

Options parse(int argc, char** argv) {
    Options o;
    for (int i = 1; i < argc; ++i) {
        const std::string arg = argv[i];
        if (arg == "--help") {
            std::puts("usage: ninfer_moe_relu2_bench [--op bank,swiglu,grouped,slots] "
                      "[--swiglu nvfp4,mxfp8] [--tokens 1,8,64,512,4096] [--slot-tokens 1,2,4,8] "
                      "[--hits 5,10] [--chain 64] [--wide-calls 4] [--warmup 3] [--repeat 20] "
                      "[--active 0.15] [--peak-gbs 855]");
            std::exit(0);
        }
        if (++i >= argc) throw std::invalid_argument("missing option value");
        const std::string v = argv[i];
        if (arg == "--op") {
            o.ops = split(v);
        } else if (arg == "--swiglu") {
            o.swiglu = split(v);
        } else if (arg == "--tokens") {
            o.tokens = ints(v);
        } else if (arg == "--slot-tokens") {
            o.slot_tokens = ints(v);
        } else if (arg == "--hits") {
            o.hits = ints(v);
        } else if (arg == "--chain") {
            o.chain = std::stoi(v);
        } else if (arg == "--wide-calls") {
            o.wide_calls = std::stoi(v);
        } else if (arg == "--warmup") {
            o.warmup = std::stoi(v);
        } else if (arg == "--repeat") {
            o.repeat = std::stoi(v);
        } else if (arg == "--active") {
            o.active = std::stod(v);
        } else if (arg == "--peak-gbs") {
            o.peak_gbs = std::stod(v);
        } else {
            throw std::invalid_argument("unknown option: " + arg);
        }
    }
    return o;
}

bool has(const std::vector<std::string>& list, const char* name) {
    return std::find(list.begin(), list.end(), name) != list.end();
}

// Random code bytes, scale words in [118, 122] (weights of magnitude about 2^-7).
void fill_mxfp4(std::uint8_t* codes, std::size_t code_bytes, std::uint8_t* scales,
                std::size_t scale_bytes, std::uint64_t seed) {
    CUDA_CHECK(bench::fixture::fill_values(reinterpret_cast<__nv_bfloat16*>(codes), code_bytes / 2,
                                           seed, -3.0F, 3.0F));
    std::vector<std::uint8_t> words(scale_bytes);
    std::mt19937 rng(static_cast<unsigned>(seed));
    for (auto& w : words) w = static_cast<std::uint8_t>(118 + rng() % 5);
    CUDA_CHECK(cudaMemcpy(scales, words.data(), scale_bytes, cudaMemcpyHostToDevice));
}

// The signs of W1: every code of a row (kH / 8 words) negative, or none with probability `active`.
__global__ void sign_rows(std::uint32_t* codes, std::int64_t rows, float active,
                          std::uint32_t seed) {
    const std::int64_t row = static_cast<std::int64_t>(blockIdx.x) * blockDim.y + threadIdx.y;
    if (row >= rows) { return; }
    std::uint32_t r = (static_cast<std::uint32_t>(row) + seed) * 2654435761U;
    r               = (r ^ (r >> 15)) * 2246822519U;
    r ^= r >> 13;
    const bool on = static_cast<float>(r >> 8) * 0x1p-24F < active;
    for (int i = static_cast<int>(threadIdx.x); i < kH / 8; i += static_cast<int>(blockDim.x)) {
        std::uint32_t& word = codes[row * (kH / 8) + i];
        word                = (word & 0x77777777U) | (on ? 0U : 0x88888888U);
    }
}

void set_active(void* up_codes, std::int64_t experts, double active, std::uint32_t seed) {
    const std::int64_t rows = experts * kI;
    sign_rows<<<static_cast<unsigned>((rows + 7) / 8), dim3(32, 8)>>>(
        static_cast<std::uint32_t*>(up_codes), rows, static_cast<float>(active), seed);
    CUDA_CHECK(cudaGetLastError());
}

struct Parent {
    DeviceBuffer data;
    WeightParent parent;
    WeightView view;
};

std::unique_ptr<Parent> make_parent(const std::string& format, std::uint64_t rows,
                                    std::uint64_t cols, std::uint64_t divisors,
                                    std::uint64_t seed) {
    auto p           = std::make_unique<Parent>();
    const bool nvfp4 = format == "nvfp4", mxfp8 = format == "mxfp8", mxfp4 = format == "mxfp4";
    const std::array<std::uint64_t, 2> shape{rows, cols};
    p->parent.geometry =
        mxfp4   ? weight_geometry(QType::MXFP4_E2M1_G32_UE8M0, QuantLayout::BlockScaleK32, shape)
        : mxfp8 ? weight_geometry(QType::MXFP8_E4M3FN_G32_UE8M0, QuantLayout::BlockScaleK32, shape)
                : weight_geometry(QType::NVFP4, QuantLayout::BlockScaleK16M128x4, shape, divisors);
    const auto& g = p->parent.geometry;
    p->data       = DeviceBuffer(g.bytes);
    auto* base    = static_cast<std::uint8_t*>(p->data.p);
    if (mxfp4) {
        fill_mxfp4(base, g.scale_offset, base + g.scale_offset, g.scale_bytes, seed);
    } else if (mxfp8) {
        CUDA_CHECK(bench::fixture::fill_values(reinterpret_cast<__nv_bfloat16*>(base),
                                               g.scale_offset / 2, seed, -0.5F, 0.5F));
        CUDA_CHECK(cudaMemset(base + g.scale_offset, 120, g.scale_bytes));
    } else if (nvfp4) {
        CUDA_CHECK(bench::fixture::fill_values(reinterpret_cast<__nv_bfloat16*>(base),
                                               g.scale_offset / 2, seed, -3.0F, 3.0F));
        CUDA_CHECK(cudaMemset(base + g.scale_offset, 0x38, g.scale_bytes));
        const std::vector<float> words(divisors, 1024.0F);
        CUDA_CHECK(cudaMemcpy(base + g.divisor_offset, words.data(), divisors * 4,
                              cudaMemcpyHostToDevice));
    } else {
        throw std::invalid_argument("bad format " + format);
    }
    CUDA_CHECK(cudaDeviceSynchronize());
    p->parent.data = static_cast<const std::byte*>(p->data.p);
    p->view.shape  = g.shape;
    p->view.parts  = {{&p->parent, 0, g.elements}};
    return p;
}

// Every token 10 distinct random experts of 512; returns the distinct experts of the call.
int route(std::vector<int>& ids, int tokens, std::mt19937& rng) {
    ids.assign(static_cast<std::size_t>(tokens) * kK, -1);
    std::vector<int> all(kE);
    std::iota(all.begin(), all.end(), 0);
    std::set<int> used;
    for (int t = 0; t < tokens; ++t) {
        for (int j = 0; j < kK; ++j) {
            std::swap(all[j], all[j + rng() % (kE - j)]);
            ids[static_cast<std::size_t>(t) * kK + j] = all[j];
            used.insert(all[j]);
        }
    }
    return static_cast<int>(used.size());
}

struct Calls {
    std::vector<DeviceBuffer> ids;
    double distinct = 0;
};

Calls routed_calls(int tokens, int calls) {
    std::mt19937 rng(7U + static_cast<unsigned>(tokens));
    Calls c;
    for (int i = 0; i < calls; ++i) {
        std::vector<int> h;
        c.distinct += route(h, tokens, rng);
        c.ids.emplace_back(h.size() * sizeof(int));
        c.ids.back().copy_from_host(h.data(), h.size() * sizeof(int));
    }
    c.distinct /= calls;
    return c;
}

struct Inputs {
    DeviceBuffer x, w, out;
};

Inputs make_inputs(int max_t, float lowest) {
    Inputs in;
    in.x   = bench::make_bf16(static_cast<std::size_t>(max_t) * kH, 43U, lowest, 1.7F);
    in.w   = bench::make_f32(static_cast<std::size_t>(max_t) * kK, 44U, 0.1F, 0.6F);
    in.out = DeviceBuffer(static_cast<std::size_t>(max_t) * kH * sizeof(float));
    return in;
}

void report(const char* op, const char* format, int T, int calls, double distinct, double positions,
            double flop_per_position, const bench::ColdTiming& t, const Options& o,
            double expert_bytes = kExpertBytes) {
    const double median = t.median_us / calls, best = t.min_us / calls;
    const double bytes = distinct * expert_bytes;
    const double flop  = positions * flop_per_position;
    std::printf("{\"op\":\"%s\",\"format\":\"%s\",\"T\":%d,\"U\":%.2f,\"MB\":%.2f,"
                "\"us_median\":%.2f,\"us_min\":%.2f,\"GBps\":%.1f,\"TFLOPs\":%.2f,"
                "\"floor_us\":%.2f,\"chain_budget_us\":%.2f}\n",
                op, format, T, distinct, bytes / 1e6, median, best, bytes / median / 1e3,
                flop / median / 1e6, bytes / o.peak_gbs / 1e3, bytes / 684.0 / 1e3 + 0.40);
    std::fflush(stdout);
}

void run_bank(const Options& o, cudaStream_t stream) {
    std::vector<std::unique_ptr<Parent>> up, down;
    for (int b = 0; b < 2; ++b) {
        up.push_back(make_parent("mxfp4", static_cast<std::uint64_t>(kE) * kI, kH, 1, 500U + b));
        down.push_back(make_parent("mxfp4", static_cast<std::uint64_t>(kE) * kH, kI, 1, 600U + b));
        set_active(up.back()->data.p, kE, o.active, 900U + static_cast<unsigned>(b));
    }
    const int max_t = *std::max_element(o.tokens.begin(), o.tokens.end());
    Inputs in       = make_inputs(max_t, 0.0F);
    WorkspaceArena workspace(ops::moe_bank_relu2_workspace_bytes(kK, kI, max_t));
    for (const int T : o.tokens) {
        const int calls = T > 8 ? o.wide_calls : o.chain;
        Calls c         = routed_calls(T, calls);
        bench::TimedGraph graph;
        graph.capture(stream, [&](cudaStream_t s) {
            for (int i = 0; i < calls; ++i) {
                Tensor tx(in.x.p, DType::BF16, {kH, T});
                Tensor ti(c.ids[i].p, DType::I32, {kK, T});
                Tensor tw(in.w.p, DType::FP32, {kK, T});
                Tensor to(in.out.p, DType::FP32, {kH, T});
                const ops::MoeBankRelu2 bank{up[i % 2]->view, down[i % 2]->view, 0};
                ops::moe_bank_relu2(tx, ti, tw, bank, ops::MoeBankOutput::Store, to, workspace, s);
            }
        });
        const auto t = bench::measure_graph(graph, stream, o.warmup, o.repeat);
        report("bank", "mxfp4", T, calls, c.distinct, static_cast<double>(T) * kK, 4.0 * kI * kH, t,
               o);
    }
}

void run_swiglu(const Options& o, cudaStream_t stream) {
    const int max_t = *std::max_element(o.tokens.begin(), o.tokens.end());
    Inputs in       = make_inputs(max_t, -1.7F);
    WorkspaceArena workspace(ops::moe_bank_capped_swiglu_workspace_bytes(kK, kI, kH, max_t));
    for (const auto& format : o.swiglu) {
        const auto E = static_cast<std::uint64_t>(kE);
        auto gate_up = make_parent(format, E * 2 * kI, kH, E, 700U);
        auto down    = make_parent(format, E * kH, kI, E, 701U);
        for (const int T : o.tokens) {
            if (T <= 8) continue; // the reference of the wide calls
            const int calls = o.wide_calls;
            Calls c         = routed_calls(T, calls);
            bench::TimedGraph graph;
            graph.capture(stream, [&](cudaStream_t s) {
                for (int i = 0; i < calls; ++i) {
                    Tensor tx(in.x.p, DType::BF16, {kH, T});
                    Tensor ti(c.ids[i].p, DType::I32, {kK, T});
                    Tensor tw(in.w.p, DType::FP32, {kK, T});
                    Tensor to(in.out.p, DType::FP32, {kH, T});
                    const ops::MoeBank mb{gate_up->view, down->view, 0};
                    ops::moe_bank_capped_swiglu(tx, ti, tw, mb, {4.0F, 25.0F},
                                                ops::MoeBankOutput::Store, to, workspace, s);
                }
            });
            const auto t = bench::measure_graph(graph, stream, o.warmup, o.repeat);
            report("swiglu", format.c_str(), T, calls, c.distinct, static_cast<double>(T) * kK,
                   6.0 * kI * kH, t, o, 3.0 * kI * kH * (format == "nvfp4" ? 0.5625 : 1.03125));
        }
    }
}

// A pool of `slots` experts, one buffer per plane, random codes and scales.
struct Pool {
    std::array<DeviceBuffer, 4> planes;
    ops::Relu2SlotPool pool;
};

std::unique_ptr<Pool> make_pool(int slots, double active) {
    const auto& g = ops::kMoeM5Nano;
    auto p        = std::make_unique<Pool>();
    const std::array<std::int64_t, 4> bytes{g.up_code_bytes(), g.up_scale_bytes(),
                                            g.down_code_bytes(), g.down_scale_bytes()};
    for (int q = 0; q < 4; ++q) {
        p->planes[q] = DeviceBuffer(static_cast<std::size_t>(bytes[q]) * slots);
    }
    fill_mxfp4(static_cast<std::uint8_t*>(p->planes[0].p), p->planes[0].bytes,
               static_cast<std::uint8_t*>(p->planes[1].p), p->planes[1].bytes, 800U);
    fill_mxfp4(static_cast<std::uint8_t*>(p->planes[2].p), p->planes[2].bytes,
               static_cast<std::uint8_t*>(p->planes[3].p), p->planes[3].bytes, 801U);
    set_active(p->planes[0].p, slots, active, 902U);
    CUDA_CHECK(cudaDeviceSynchronize());
    p->pool = ops::Relu2SlotPool{{p->planes[0].p, bytes[0]},
                                 {p->planes[1].p, bytes[1]},
                                 {p->planes[2].p, bytes[2]},
                                 {p->planes[3].p, bytes[3]},
                                 slots};
    return p;
}

void run_grouped(const Options& o, cudaStream_t stream) {
    auto pool = make_pool(kE, o.active);
    std::vector<int> table(kE);
    std::iota(table.begin(), table.end(), 0);
    std::shuffle(table.begin(), table.end(), std::mt19937(5U));
    DeviceBuffer table_device(kE * sizeof(int));
    table_device.copy_from_host(table.data(), kE * sizeof(int));
    const ops::Relu2SlotsLayer layer{ops::kMoeM5Nano, Tensor(table_device.p, DType::I32, {kE})};
    const int max_t = *std::max_element(o.tokens.begin(), o.tokens.end());
    Inputs in       = make_inputs(max_t, 0.0F);
    WorkspaceArena workspace(ops::moe_grouped_relu2_workspace_bytes(ops::kMoeM5Nano, max_t));
    for (const int T : o.tokens) {
        const int calls = T > 8 ? o.wide_calls : o.chain;
        Calls c         = routed_calls(T, calls);
        bench::TimedGraph graph;
        graph.capture(stream, [&](cudaStream_t s) {
            for (int i = 0; i < calls; ++i) {
                Tensor tx(in.x.p, DType::BF16, {kH, T});
                Tensor ti(c.ids[i].p, DType::I32, {kK, T});
                Tensor tw(in.w.p, DType::FP32, {kK, T});
                Tensor to(in.out.p, DType::FP32, {kH, T});
                ops::moe_grouped_relu2(tx, ti, tw, layer, pool->pool, to, workspace, s);
            }
        });
        const auto t = bench::measure_graph(graph, stream, o.warmup, o.repeat);
        report("grouped", "mxfp4", T, calls, c.distinct, static_cast<double>(T) * kK, 4.0 * kI * kH,
               t, o);
    }
}

void run_slots(const Options& o, cudaStream_t stream) {
    const int max_hits = *std::max_element(o.hits.begin(), o.hits.end());
    auto pool          = make_pool(o.chain * max_hits, o.active);
    const int max_t    = *std::max_element(o.slot_tokens.begin(), o.slot_tokens.end());
    Inputs in          = make_inputs(max_t, 0.0F);
    WorkspaceArena workspace(ops::moe_slots_relu2_workspace_bytes(ops::kMoeM5Nano, max_t));
    for (const int hits : o.hits) {
        for (const int T : o.slot_tokens) {
            // Call i: resident experts e_0..e_{hits-1} on slots i * hits.., every token routed to
            // all of them (in a random order) and to 10 - hits experts that are not resident.
            std::mt19937 rng(11U + static_cast<unsigned>(T * 100 + hits));
            std::vector<DeviceBuffer> ids, tables;
            for (int i = 0; i < o.chain; ++i) {
                std::vector<int> all(kE);
                std::iota(all.begin(), all.end(), 0);
                std::shuffle(all.begin(), all.end(), rng);
                std::vector<int> table(kE, -1);
                for (int j = 0; j < hits; ++j) table[all[j]] = i * hits + j;
                std::vector<int> h(static_cast<std::size_t>(T) * kK);
                for (int t = 0; t < T; ++t) {
                    std::vector<int> row(all.begin(), all.begin() + kK);
                    std::shuffle(row.begin(), row.end(), rng);
                    std::copy(row.begin(), row.end(),
                              h.begin() + static_cast<std::ptrdiff_t>(t) * kK);
                }
                ids.emplace_back(h.size() * sizeof(int));
                ids.back().copy_from_host(h.data(), h.size() * sizeof(int));
                tables.emplace_back(kE * sizeof(int));
                tables.back().copy_from_host(table.data(), kE * sizeof(int));
            }
            bench::TimedGraph graph;
            graph.capture(stream, [&](cudaStream_t s) {
                for (int i = 0; i < o.chain; ++i) {
                    Tensor tx(in.x.p, DType::BF16, {kH, T});
                    Tensor ti(ids[i].p, DType::I32, {kK, T});
                    Tensor tw(in.w.p, DType::FP32, {kK, T});
                    Tensor to(in.out.p, DType::FP32, {kH, T});
                    const ops::Relu2SlotsLayer layer{ops::kMoeM5Nano,
                                                     Tensor(tables[i].p, DType::I32, {kE})};
                    ops::moe_slots_relu2(tx, ti, tw, layer, pool->pool, ops::MoeSlotsOutput::Store,
                                         to, workspace, s);
                }
            });
            const auto t = bench::measure_graph(graph, stream, o.warmup, o.repeat);
            report("slots", "mxfp4", T, o.chain, hits, static_cast<double>(T) * hits, 4.0 * kI * kH,
                   t, o);
        }
    }
}

} // namespace

int main(int argc, char** argv) {
    try {
        const Options o = parse(argc, argv);
        cudaDeviceProp prop{};
        CUDA_CHECK(cudaGetDeviceProperties(&prop, 0));
        cudaStream_t stream = nullptr;
        CUDA_CHECK(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
        std::printf("{\"device\":\"%s\",\"sms\":%d,\"H\":%d,\"I\":%d,\"E\":%d,\"top_k\":%d,"
                    "\"chain\":%d,\"wide_calls\":%d,\"repeat\":%d,\"active\":%.2f,"
                    "\"peak_gbs\":%.0f}\n",
                    prop.name, prop.multiProcessorCount, kH, kI, kE, kK, o.chain, o.wide_calls,
                    o.repeat, o.active, o.peak_gbs);
        if (has(o.ops, "slots")) run_slots(o, stream);
        if (has(o.ops, "bank")) run_bank(o, stream);
        if (has(o.ops, "grouped")) run_grouped(o, stream);
        if (has(o.ops, "swiglu")) run_swiglu(o, stream);
        CUDA_CHECK(cudaStreamDestroy(stream));
        return 0;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "ninfer_moe_relu2_bench: %s\n", e.what());
        return 1;
    }
}
