// Replays a reference's DFlash2 rounds through the Glimmer drafter (models/glimmer/draft/dflash2.h)
// and compares its candidates and drafts, for tools/ref_gl/dflash2_ref.py: the reference directory
// holds rounds.safetensors (features BF16 [S, 5H] of every sequence position from the reference's
// target; per round anchor_pos, anchor_id, candidate_ids [K, 16], unary [K, 16], scores
// [K, 16, 16] by predecessor and candidate, drafts [K], target_next [K] (the target's argmax after
// each draft prefix) and accepted) and meta.json (draft_tokens_K). The
// drafter's context is the reference's features, so the comparison isolates the drafter: before
// round i the positions up to its anchor become context (append), then the drafter proposes K
// drafts at the anchor. Reported: the columns whose 16 candidates are the reference's as a set, the
// largest unary difference on shared candidates, the rounds whose drafts are the reference's, and
// for every other round the reference's score margin (best minus second of the predecessor's row)
// at the first different draft, and the drafts the reference's target accepts of the drafter's.
//
// With --dump the drafter's stages (draft/dflash2.h DraftTap) of the rounds at the listed anchors,
// and the contexts of every append, go to one safetensors file (--dump-out).
//
// With --screen the candidates come through the screen of the output head, as the Engine's do where
// its memory has room for it.
//
// It fails when the ranks disagree, or with --least-accepted when fewer drafts per round than that
// share of the reference's are accepted.
//
// Usage: ninfer_glimmer_drafter_replay --artifact PATH --reference DIR [--tp 1|2] [--json OUT]
//        [--screen] [--least-accepted SHARE] [--dump ANCHOR,... --dump-out FILE]
// Without an artifact or reference it skips (77).

#include "core/settled_copy.h"
#include "artifact/reader.h"
#include "core/device.h"
#include "core/device_scope.h"
#include "models/glimmer/draft/dflash2.h"
#include "models/glimmer/draft/parameters.h"
#include "models/glimmer/execution/parameters.h"
#include "models/glimmer/load.h"
#include "ninfer/ops/allreduce.h"
#include "ninfer/ops/sampling.h"

#include <nlohmann/json.hpp>

#include <cuda_runtime.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <map>
#include <memory>
#include <numeric>
#include <optional>
#include <set>
#include <sstream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

namespace {

using namespace ninfer;
namespace gl = ninfer::models::glimmer;

// One tensor of a safetensors file: dtype, shape and bytes.
struct Stored {
    std::string dtype;
    std::vector<std::int64_t> shape;
    std::vector<std::uint8_t> bytes;
};

std::map<std::string, Stored> read_safetensors(const std::filesystem::path& path) {
    std::ifstream stream(path, std::ios::binary);
    if (!stream) { throw std::runtime_error("cannot read " + path.string()); }
    std::uint64_t length = 0;
    stream.read(reinterpret_cast<char*>(&length), 8);
    std::string header(length, '\0');
    stream.read(header.data(), std::streamsize(length));
    const auto json = nlohmann::json::parse(header);
    std::vector<std::uint8_t> data((std::istreambuf_iterator<char>(stream)), {});
    std::map<std::string, Stored> out;
    for (const auto& [name, entry] : json.items()) {
        if (name == "__metadata__") { continue; }
        const auto offsets = entry.at("data_offsets").get<std::vector<std::size_t>>();
        if (offsets.size() != 2 || offsets[1] > data.size() || offsets[0] > offsets[1]) {
            throw std::runtime_error(name + ": data offsets outside the file");
        }
        out[name] = {
            entry.at("dtype").get<std::string>(),
            entry.at("shape").get<std::vector<std::int64_t>>(),
            {data.begin() + std::ptrdiff_t(offsets[0]), data.begin() + std::ptrdiff_t(offsets[1])}};
    }
    return out;
}

const Stored& tensor(const std::map<std::string, Stored>& file, const std::string& name,
                     const std::string& dtype, std::size_t rank) {
    const auto found = file.find(name);
    if (found == file.end() || found->second.dtype != dtype || found->second.shape.size() != rank) {
        throw std::runtime_error("reference: " + name + " is not " + dtype + " of rank " +
                                 std::to_string(rank));
    }
    return found->second;
}

template <class T>
std::vector<T> values(const Stored& stored) {
    std::vector<T> out(stored.bytes.size() / sizeof(T));
    std::memcpy(out.data(), stored.bytes.data(), out.size() * sizeof(T));
    return out;
}

// The drafter's stages (draft/dflash2.h DraftTap) as BF16 rows, one row per column: the contexts of
// every append ("context", "context_normed" [positions, H]) and, for the dumped rounds,
// "r<anchor>/"
// + ("L<l>/" within a layer) + stage, with "logits/rank<r>" per rank.
class DumpTap final : public gl::draft::DraftTap {
public:
    struct Value {
        std::vector<std::int64_t> shape;
        std::vector<std::uint16_t> words;
    };

    void capture(std::string_view stage, std::int32_t layer, int rank, const Tensor& value,
                 cudaStream_t stream) override {
        CUDA_CHECK(cudaStreamSynchronize(stream));
        const auto inner = std::int64_t(value.ne[0]), rows = std::int64_t(value.ne[1]);
        std::vector<std::uint16_t> words(std::size_t(inner * rows));
        CUDA_CHECK(cudaMemcpy(words.data(), value.data, words.size() * 2, cudaMemcpyDeviceToHost));
        std::string name(stage);
        if (stage == "context" || stage == "context_normed") {
            Value& all = values[name];
            all.shape  = {(all.shape.empty() ? 0 : all.shape[0]) + rows, inner};
            all.words.insert(all.words.end(), words.begin(), words.end());
            return;
        }
        if (prefix.empty()) { return; }
        if (stage == "logits") { name += "/rank" + std::to_string(rank); }
        if (layer >= 0) { name = "L" + std::to_string(layer) + "/" + name; }
        values[prefix + name] = {{rows, inner}, std::move(words)};
    }

    // Writes every value as one safetensors file.
    void write(const std::filesystem::path& path) const {
        nlohmann::json header = nlohmann::json::object();
        std::size_t offset    = 0;
        for (const auto& [name, value] : values) {
            const std::size_t bytes = value.words.size() * 2;
            header[name]            = {{"dtype", "BF16"},
                                       {"shape", value.shape},
                                       {"data_offsets", {offset, offset + bytes}}};
            offset += bytes;
        }
        std::string text = header.dump();
        text.append((8 - text.size() % 8) % 8, ' ');
        std::ofstream out(path, std::ios::binary);
        const std::uint64_t length = text.size();
        out.write(reinterpret_cast<const char*>(&length), 8);
        out.write(text.data(), std::streamsize(text.size()));
        for (const auto& [name, value] : values) {
            out.write(reinterpret_cast<const char*>(value.words.data()),
                      std::streamsize(value.words.size() * 2));
        }
    }

    std::string prefix; // "r<anchor>/" while a dumped round proposes, empty otherwise
    std::map<std::string, Value> values;
};

int run(const std::filesystem::path& artifact, const std::filesystem::path& reference, int tp,
        const std::filesystem::path& json_out, bool head_screen, double least_accepted,
        const std::vector<std::int64_t>& dump_anchors, const std::filesystem::path& dump_out) {
    int devices = 0;
    if (cudaGetDeviceCount(&devices) != cudaSuccess || devices < tp) {
        std::cout << "SKIP: needs " << tp << " CUDA devices\n";
        return 77;
    }
    std::ifstream meta_stream(reference / "meta.json");
    if (!meta_stream) { throw std::runtime_error("cannot read meta.json"); }
    const auto meta    = nlohmann::json::parse(meta_stream);
    const auto K       = meta.at("draft_tokens_K").get<std::int32_t>();
    const auto file    = read_safetensors(reference / "rounds.safetensors");
    const auto& stored = tensor(file, "features", "BF16", 2);
    const auto S = std::size_t(stored.shape[0]), F = std::size_t(stored.shape[1]);
    const auto anchor_pos   = values<std::int64_t>(tensor(file, "anchor_pos", "I64", 1));
    const auto anchor_id    = values<std::int64_t>(tensor(file, "anchor_id", "I64", 1));
    const auto ref_ids      = values<std::int64_t>(tensor(file, "candidate_ids", "I64", 3));
    const auto ref_unary    = values<float>(tensor(file, "unary", "F32", 3));
    const auto ref_scores   = values<float>(tensor(file, "scores", "F32", 4));
    const auto ref_drafts   = values<std::int64_t>(tensor(file, "drafts", "I64", 2));
    const auto ref_next     = values<std::int64_t>(tensor(file, "target_next", "I64", 2));
    const auto ref_taken    = values<std::int64_t>(tensor(file, "accepted", "I64", 1));
    const std::size_t R     = anchor_pos.size();
    constexpr std::size_t C = 16;
    if (ref_drafts.size() != R * std::size_t(K) || ref_next.size() != R * std::size_t(K) ||
        ref_taken.size() != R || ref_ids.size() != R * std::size_t(K) * C ||
        ref_scores.size() != R * std::size_t(K) * C * C) {
        throw std::runtime_error("reference: round tensors do not match K");
    }

    artifact::Reader reader(artifact);
    auto plan = gl::plan_load(
        reader, models::LoadOptions{.speculative = SpeculativeBackend::DFlash2, .tp = tp});
    std::vector<int> ids;
    for (int device = 0; device < tp; ++device) { ids.push_back(device); }
    ExecutionContext execution(ids);
    auto model = gl::materialize_model(std::move(plan), execution);
    if (!model->weights().dflash2) { throw std::runtime_error("the artifact has no drafter"); }
    const auto& logical = model->weights().dflash2->config;
    if (F != logical.feature_width() || K < 1 || std::uint32_t(K) > logical.proposals()) {
        throw std::runtime_error("reference: features or K do not match the drafter");
    }
    const auto rank_config = gl::draft::shard_dflash2_config(logical, tp);
    std::array<std::unique_ptr<const gl::execution::Parameters>, 2> target;
    std::array<std::unique_ptr<gl::draft::DFlash2Parameters>, 2> parameters;
    std::array<gl::draft::DFlash2Rank, 2> ranks{};
    for (int r = 0; r < tp; ++r) {
        const ScopedCurrentDevice scope(execution.dev[std::size_t(r)]->device);
        target[std::size_t(r)] = std::make_unique<const gl::execution::Parameters>(*model, r);
        parameters[std::size_t(r)] =
            std::make_unique<gl::draft::DFlash2Parameters>(*model, r, rank_config);
        ranks[std::size_t(r)] = {
            &rank_config, parameters[std::size_t(r)].get(), target[std::size_t(r)].get(),
            execution.dev[std::size_t(r)]->stream, execution.dev[std::size_t(r)]->device};
    }
    std::optional<ops::PeerEvents> events;
    if (tp == 2) {
        (void)ops::enable_peer_access(execution);
        events.emplace(execution);
    }
    // The widest append: the prompt, or the columns between two anchors.
    std::int64_t widest = anchor_pos.empty() ? 1 : anchor_pos[0];
    for (std::size_t i = 1; i < R; ++i) {
        widest = std::max(widest, anchor_pos[i] - anchor_pos[i - 1]);
    }
    const auto max_width = std::int32_t(std::max<std::int64_t>(widest, logical.block_size));
    gl::draft::DFlash2Drafter drafter(logical, ranks, tp, {&execution, events ? &*events : nullptr},
                                      max_width, 1, 0, head_screen);
    DumpTap dump;
    if (!dump_out.empty()) { drafter.set_tap(&dump); }

    // Every rank's anchor, frontier, pending columns and drafts, and the greedy draw of the
    // reference's drafts.
    std::array<std::unique_ptr<DeviceBuffer>, 2> scalars, configs;
    const ops::SamplingConfig greedy_config;
    gl::draft::DFlash2Round round{.rows = 1, .proposals = std::int32_t(K), .width = 1};
    std::array<Tensor, 2>& drafts = round.drafts;
    for (int r = 0; r < tp; ++r) {
        const ScopedCurrentDevice scope(execution.dev[std::size_t(r)]->device);
        scalars[std::size_t(r)]        = std::make_unique<DeviceBuffer>(4 * 20);
        auto* base                     = static_cast<std::int32_t*>(scalars[std::size_t(r)]->p);
        round.anchor[std::size_t(r)]   = Tensor(base, DType::I32, {1});
        round.frontier[std::size_t(r)] = Tensor(base + 1, DType::I32, {1});
        round.pending[std::size_t(r)]  = Tensor(base + 2, DType::I32, {1});
        drafts[std::size_t(r)]         = Tensor(base + 4, DType::I32, {16});
        configs[std::size_t(r)]        = std::make_unique<DeviceBuffer>(sizeof(greedy_config));
        CUDA_CHECK(ninfer::try_copy_to_device(configs[std::size_t(r)]->p, &greedy_config,
                                              sizeof(greedy_config)));
        round.draw[std::size_t(r)] =
            static_cast<const ops::SamplingConfig*>(configs[std::size_t(r)]->p);
    }
    const auto synchronize = [&] {
        for (int r = 0; r < tp; ++r) {
            const ScopedCurrentDevice scope(execution.dev[std::size_t(r)]->device);
            CUDA_CHECK(cudaStreamSynchronize(execution.dev[std::size_t(r)]->stream));
        }
    };
    std::size_t columns = 0, same_sets = 0, same_rounds = 0, same_accepted = 0, rank_mismatch = 0;
    std::uint64_t accepted  = 0;
    double unary_difference = 0;
    std::vector<double> margins;
    nlohmann::json rounds = nlohmann::json::array();
    std::int64_t context  = 0;
    for (std::size_t i = 0; i < R; ++i) {
        // The positions before the anchor become context.
        while (context < anchor_pos[i]) {
            const auto width =
                std::int32_t(std::min<std::int64_t>(max_width, anchor_pos[i] - context));
            if (std::size_t(context + width) > S) {
                throw std::runtime_error("reference: an anchor past the features");
            }
            for (int r = 0; r < tp; ++r) {
                const ScopedCurrentDevice scope(execution.dev[std::size_t(r)]->device);
                const auto* sink = drafter.sink(r, width);
                CUDA_CHECK(ninfer::try_copy_to_device(
                    sink->features.data, stored.bytes.data() + std::size_t(context) * F * 2,
                    std::size_t(width) * F * 2));
            }
            drafter.append(0, std::int32_t(context), width);
            context += width;
        }
        // Every feature is context: nothing is pending.
        const std::array<std::int32_t, 3> words{std::int32_t(anchor_id[i]),
                                                std::int32_t(anchor_pos[i]), 0};
        for (int r = 0; r < tp; ++r) {
            const ScopedCurrentDevice scope(execution.dev[std::size_t(r)]->device);
            CUDA_CHECK(ninfer::try_copy_to_device(scalars[std::size_t(r)]->p, words.data(),
                                                  sizeof(words)));
        }
        const bool dumped = std::find(dump_anchors.begin(), dump_anchors.end(), anchor_pos[i]) !=
                            dump_anchors.end();
        dump.prefix = dumped ? "r" + std::to_string(anchor_pos[i]) + "/" : std::string();
        drafter.propose(round);
        synchronize();
        dump.prefix.clear();
        const auto columns_of_round = static_cast<std::size_t>(K);
        std::vector<std::int32_t> ours(columns_of_round), peer(columns_of_round);
        std::vector<std::int32_t> candidate_ids(C * columns_of_round);
        std::vector<float> unary(C * columns_of_round);
        {
            const ScopedCurrentDevice scope(execution.dev[0]->device);
            CUDA_CHECK(
                cudaMemcpy(ours.data(), drafts[0].data, ours.size() * 4, cudaMemcpyDeviceToHost));
            const auto merged = drafter.candidates(0, K);
            CUDA_CHECK(cudaMemcpy(candidate_ids.data(), merged[0].data, candidate_ids.size() * 4,
                                  cudaMemcpyDeviceToHost));
            CUDA_CHECK(
                cudaMemcpy(unary.data(), merged[1].data, unary.size() * 4, cudaMemcpyDeviceToHost));
        }
        if (tp == 2) {
            const ScopedCurrentDevice scope(execution.dev[1]->device);
            CUDA_CHECK(
                cudaMemcpy(peer.data(), drafts[1].data, peer.size() * 4, cudaMemcpyDeviceToHost));
            rank_mismatch += peer != ours ? 1 : 0;
        }
        nlohmann::json steps = nlohmann::json::array();
        for (std::int32_t j = 0; j < K; ++j) {
            const std::size_t base = (i * std::size_t(K) + std::size_t(j)) * C;
            std::map<std::int64_t, float> reference_unary;
            for (std::size_t c = 0; c < C; ++c) {
                reference_unary[ref_ids[base + c]] = ref_unary[base + c];
            }
            std::set<std::int64_t> mine;
            for (std::size_t c = 0; c < C; ++c) {
                // Candidate rank is the fastest axis of the drafter's [16, K].
                const std::size_t at  = std::size_t(j) * C + c;
                const std::int64_t id = candidate_ids[at];
                mine.insert(id);
                if (const auto found = reference_unary.find(id); found != reference_unary.end()) {
                    unary_difference = std::max(
                        unary_difference, std::abs(double(unary[at]) - double(found->second)));
                }
            }
            std::set<std::int64_t> theirs;
            for (const auto& [id, value] : reference_unary) { theirs.insert(id); }
            const bool same = mine == theirs;
            same_sets += same ? 1 : 0;
            ++columns;
            std::vector<std::int64_t> listed;
            std::vector<float> scored;
            for (std::size_t c = 0; c < C; ++c) {
                listed.push_back(candidate_ids[std::size_t(j) * C + c]);
                scored.push_back(unary[std::size_t(j) * C + c]);
            }
            steps.push_back({{"same", same}, {"ids", listed}, {"unary", scored}});
        }
        std::int32_t first = K;
        for (std::int32_t j = 0; j < K; ++j) {
            if (ours[std::size_t(j)] != ref_drafts[i * std::size_t(K) + std::size_t(j)]) {
                first = j;
                break;
            }
        }
        // The drafts the reference's target would accept (its argmax after the same prefix).
        std::int64_t taken = 0;
        while (taken < K &&
               ours[std::size_t(taken)] == ref_next[i * std::size_t(K) + std::size_t(taken)]) {
            ++taken;
        }
        accepted += std::uint64_t(taken);
        same_accepted += taken == ref_taken[i] ? 1 : 0;
        double margin = -1;
        if (first == K) {
            ++same_rounds;
        } else {
            // The reference's row of the predecessor at the first different draft.
            std::size_t previous = 0;
            if (first > 0) {
                const std::size_t base = (i * std::size_t(K) + std::size_t(first - 1)) * C;
                const auto chosen      = ref_drafts[i * std::size_t(K) + std::size_t(first - 1)];
                for (std::size_t c = 0; c < C; ++c) {
                    if (ref_ids[base + c] == chosen) { previous = c; }
                }
            }
            const std::size_t row = ((i * std::size_t(K) + std::size_t(first)) * C + previous) * C;
            std::vector<float> scores(ref_scores.begin() + std::ptrdiff_t(row),
                                      ref_scores.begin() + std::ptrdiff_t(row + C));
            std::sort(scores.begin(), scores.end(), std::greater<>());
            margin = double(scores[0]) - double(scores[1]);
            margins.push_back(margin);
        }
        rounds.push_back(
            {{"anchor_pos", anchor_pos[i]},
             {"drafts", ours},
             {"reference", std::vector<std::int64_t>(
                               ref_drafts.begin() + std::ptrdiff_t(i * std::size_t(K)),
                               ref_drafts.begin() + std::ptrdiff_t((i + 1) * std::size_t(K)))},
             {"first_difference", first},
             {"accepted", taken},
             {"reference_accepted", ref_taken[i]},
             {"reference_margin", margin},
             {"same_sets", steps}});
    }
    std::sort(margins.begin(), margins.end());
    std::printf("%zu rounds of K %d: candidate sets equal in %zu / %zu columns (%.2f %%), largest "
                "unary difference %.3g\n",
                R, K, same_sets, columns, 100.0 * double(same_sets) / double(columns),
                unary_difference);
    std::printf("drafts equal in %zu / %zu rounds (%.2f %%); ranks disagree in %zu rounds\n",
                same_rounds, R, 100.0 * double(same_rounds) / double(R), rank_mismatch);
    std::printf("against the reference's target: %.3f accepted drafts per round, the reference's "
                "count in %zu / %zu rounds\n",
                double(accepted) / double(R), same_accepted, R);
    if (!margins.empty()) {
        std::printf("reference score margins at the first different draft: min %.4g, median "
                    "%.4g, max %.4g\n",
                    margins.front(), margins[margins.size() / 2], margins.back());
    }
    if (!json_out.empty()) {
        std::ofstream(json_out) << nlohmann::json{{"rounds", rounds},
                                                  {"columns", columns},
                                                  {"same_sets", same_sets},
                                                  {"same_rounds", same_rounds},
                                                  {"same_accepted", same_accepted},
                                                  {"unary_difference", unary_difference},
                                                  {"rank_mismatch", rank_mismatch}}
                                       .dump(1)
                                << '\n';
    }
    if (!dump_out.empty()) { dump.write(dump_out); }
    const auto wanted =
        double(std::accumulate(ref_taken.begin(), ref_taken.end(), std::int64_t{0}));
    if (double(accepted) < least_accepted * wanted) {
        std::cerr << "FAIL: " << accepted << " drafts accepted of the reference's " << wanted
                  << '\n';
        return 1;
    }
    return rank_mismatch == 0 ? 0 : 1;
}

} // namespace

int main(int argc, char** argv) {
    try {
        std::filesystem::path artifact, reference, json, dump_out;
        std::vector<std::int64_t> dump_anchors;
        int tp                = 2;
        bool head_screen      = false;
        double least_accepted = 0.0;
        for (int i = 1; i < argc; ++i) {
            const std::string arg(argv[i]);
            if (arg == "--artifact" && i + 1 < argc) {
                artifact = argv[++i];
            } else if (arg == "--reference" && i + 1 < argc) {
                reference = argv[++i];
            } else if (arg == "--tp" && i + 1 < argc) {
                tp = std::stoi(argv[++i]);
            } else if (arg == "--json" && i + 1 < argc) {
                json = argv[++i];
            } else if (arg == "--screen") {
                head_screen = true;
            } else if (arg == "--least-accepted" && i + 1 < argc) {
                least_accepted = std::stod(argv[++i]);
            } else if (arg == "--dump" && i + 1 < argc) {
                std::stringstream list(argv[++i]);
                for (std::string item; std::getline(list, item, ',');) {
                    dump_anchors.push_back(std::stoll(item));
                }
            } else if (arg == "--dump-out" && i + 1 < argc) {
                dump_out = argv[++i];
            } else {
                std::cerr << "usage: --artifact PATH --reference DIR [--tp 1|2] [--json OUT] "
                             "[--screen] [--least-accepted SHARE] "
                             "[--dump ANCHOR,... --dump-out FILE]\n";
                return 2;
            }
        }
        if (artifact.empty() || reference.empty()) {
            std::cout << "SKIP: supply --artifact and --reference\n";
            return 77;
        }
        return run(artifact, reference, tp, json, head_screen, least_accepted, dump_anchors,
                   dump_out);
    } catch (const std::exception& error) {
        std::cerr << "FAIL: " << error.what() << '\n';
        return 1;
    }
}
