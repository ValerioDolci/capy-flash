// Inkling 2 vision tower driver below the Engine (execution/vision.h). Loads the artifact with its
// tower at --tp 1 or 2 (devices 0 and 1), the tower on --vision-rank (0 by default).
//
// Modes:
//   dump  encodes every --image PAYLOAD:ROWSxCOLUMNS:DIRECTORY, PAYLOAD the image's patch rows
//         (raw BF16 [P, 3 patch²] in the image processor's order) and ROWS x COLUMNS its grid in
//         patches, and writes the tower's stages to DIRECTORY as raw BF16, row-major
//         [rows, width]: embed.bf16 and pre_norm.bf16 [1 + P, Hv] (the class token first),
//         block<i>.bf16 for every 1-based block i of --blocks, and merged.bf16 [P / m², H]; prints
//         the tower's workspace plan of each image. The stages are compared off line with the
//         reference's (the check of the tower's numerics).
//   session  the Vision prefill through the Program's execution (program/execution.h): a prompt
//         of 200 tokens with three images of random patch rows (16, 36 and 64 merged tokens, the
//         second right after the first), prefilled with the images' session in chunks. Every
//         chunk's encoded payloads are released once it ran. At tp 1 the state and the soft-capped
//         logits after the prompt (ProgramExecution::snapshot) are the same bytes in chunks of 16
//         and of 8 tokens, which cut the images in other places; at tp 2 they are the same bytes
//         with the tower on rank 0 and on rank 1. Without the images they differ.
//   splice   the image rows in the forward (execution/forward.h ForwardImage): the tower's merged
//         embeddings of one image of random patch rows, a copy on every rank, at columns
//         [8, 24) of a 48-token call. The normed embeddings of that call ("embed") hold exactly
//         those rows there and elsewhere the bytes of the same call without the image; at tp 2 the
//         two ranks hold the same bytes; the last visit's output changes.
// Exit 77 without the artifact or the CUDA devices.

#include "artifact/reader.h"
#include "core/arena.h"
#include "core/device.h"
#include "core/device_scope.h"
#include "core/layout.h"
#include "models/inkling2/execution/forward.h"
#include "models/inkling2/execution/parameters.h"
#include "models/inkling2/execution/tp.h"
#include "models/inkling2/execution/vision.h"
#include "models/inkling2/load.h"
#include "models/inkling2/program/execution.h"
#include "models/inkling2/program/program_impl.h"
#include "models/inkling2/program/vision_control.h"
#include "models/inkling2/state/visit_state.h"
#include "models/vision/prefill_plan.h"
#include "ninfer/ops/allreduce.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <array>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <memory>
#include <optional>
#include <random>
#include <set>
#include <span>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

using namespace ninfer;
namespace ink  = ninfer::models::inkling2;
namespace exec = ninfer::models::inkling2::execution;
namespace vis  = ninfer::models::vision;
namespace fs   = std::filesystem;

[[nodiscard]] std::size_t at(int r) { return static_cast<std::size_t>(r); }

struct Image {
    fs::path payload;
    std::int32_t rows    = 0;
    std::int32_t columns = 0;
    fs::path out;
};

struct Options {
    std::string mode = "dump";
    fs::path artifact;
    int tp          = 1;
    int vision_rank = 0;
    std::vector<Image> images;
    std::set<std::int32_t> blocks;
};

// Writes every requested stage as raw bytes under the output directory.
class StageFiles final : public exec::VisionTap {
public:
    StageFiles(fs::path directory, std::set<std::int32_t> blocks)
        : directory_(std::move(directory)), blocks_(std::move(blocks)) {}

    void capture(std::string_view stage, std::int32_t block, const Tensor& value,
                 cudaStream_t stream) override {
        std::string name(stage);
        if (stage == "block") {
            if (!blocks_.contains(block + 1)) { return; }
            name += std::to_string(block + 1);
        }
        CUDA_CHECK(cudaStreamSynchronize(stream));
        std::vector<char> bytes(value.bytes());
        CUDA_CHECK(cudaMemcpy(bytes.data(), value.data, bytes.size(), cudaMemcpyDeviceToHost));
        std::ofstream file(directory_ / (name + ".bf16"), std::ios::binary);
        file.write(bytes.data(), static_cast<std::streamsize>(bytes.size()));
        if (!file) { throw std::runtime_error("cannot write stage " + name); }
    }

private:
    fs::path directory_;
    std::set<std::int32_t> blocks_;
};

std::vector<std::uint16_t> read_payload(const fs::path& path) {
    std::ifstream file(path, std::ios::binary | std::ios::ate);
    if (!file) { throw std::runtime_error("cannot read " + path.string()); }
    const auto bytes = static_cast<std::size_t>(file.tellg());
    std::vector<std::uint16_t> out(bytes / 2);
    file.seekg(0);
    file.read(reinterpret_cast<char*>(out.data()), static_cast<std::streamsize>(out.size() * 2));
    return out;
}

std::unique_ptr<ink::Model> load_model(const Options& options, ExecutionContext& execution,
                                       int vision_rank) {
    artifact::Reader reader(options.artifact);
    return ink::materialize_model(
        ink::plan_load(
            reader,
            models::LoadOptions{.vision = true, .tp = options.tp, .vision_rank = vision_rank}),
        execution);
}

int dump(const Options& options) {
    std::vector<int> devices;
    for (int device = 0; device < options.tp; ++device) { devices.push_back(device); }
    ExecutionContext execution(devices);
    const auto model            = load_model(options, execution, options.vision_rank);
    const DeviceContext& device = *execution.dev[static_cast<std::size_t>(options.vision_rank)];
    const ScopedCurrentDevice current(device.device);
    const exec::Parameters parameters(*model, options.vision_rank);
    const ink::VisionConfig& config = model->config().vision.value();
    for (const Image& image : options.images) {
        const ink::VisionItemControl control = ink::build_vision_control(
            {1, image.rows, image.columns}, config.merge_size, config.position_grid);
        const std::vector<std::uint16_t> patches = read_payload(image.payload);
        const auto merged =
            static_cast<std::uint32_t>(control.patches / (config.merge_size * config.merge_size));
        // No forward shares this workspace: the smallest general prefix.
        const vis::WorkspacePlan plan =
            exec::plan_vision_workspace(config, merged, vis::kWorkspaceAlignment);
        DeviceBuffer backing(plan.capacity_bytes);
        const DeviceSpan workspace{backing.p, backing.bytes};
        Tensor output = vis::bind_handoff(workspace, plan, merged);
        fs::create_directories(image.out);
        StageFiles files(image.out, options.blocks);
        exec::encode_image(config, *parameters.vision, control, patches, output, workspace, plan,
                           device.stream, &files);
        CUDA_CHECK(cudaStreamSynchronize(device.stream));
        std::printf("%s: %d patches, %u merged; encode peak %zu, handoff at %zu (%zu), workspace "
                    "%zu bytes\n",
                    image.out.string().c_str(), control.patches, merged, plan.encode_peak_bytes,
                    plan.handoff_offset_bytes, plan.handoff_capacity_bytes, plan.capacity_bytes);
    }
    return 0;
}

int failures = 0;

void fail(const std::string& what) {
    std::cerr << "FAIL: " << what << '\n';
    ++failures;
}

// `patches` rows of `features` BF16 values drawn uniformly from [-1, 1).
std::shared_ptr<const vis::Payload> random_payload(std::size_t patches, std::size_t features,
                                                   std::uint32_t seed) {
    auto out            = std::make_shared<vis::Payload>();
    out->patch_elements = patches * features;
    out->patches        = std::make_unique<std::uint16_t[]>(out->patch_elements);
    std::mt19937 engine(seed);
    std::uniform_real_distribution<float> level(-1.0F, 1.0F);
    for (std::size_t i = 0; i < out->patch_elements; ++i) {
        const float value = level(engine);
        std::uint32_t word;
        std::memcpy(&word, &value, sizeof(word));
        out->patches[i] = static_cast<std::uint16_t>(word >> 16);
    }
    return out;
}

// A prompt's tokens and its images (one span each, in prompt order) with their patch rows.
struct ImagePrompt {
    std::vector<TokenId> tokens;
    std::vector<vis::Item> items;
    std::vector<std::shared_ptr<const vis::Payload>> payloads;
};

ImagePrompt image_prompt(std::size_t features) {
    // {first row, side in patches}: 16, 36 and 64 rows; the second follows the first directly.
    constexpr std::array<std::array<std::int32_t, 2>, 3> kImages{{{20, 8}, {36, 12}, {120, 16}}};
    ImagePrompt out;
    for (std::uint32_t i = 0; i < 200; ++i) {
        out.tokens.push_back(TokenId((i * 37U + 11U) % 997U));
    }
    std::size_t patch_begin = 0;
    for (const auto& [first, side] : kImages) {
        vis::Item item;
        item.grid              = {1, side, side};
        item.patch_begin       = patch_begin;
        item.patch_count       = static_cast<std::size_t>(side) * side;
        item.content_digest[0] = static_cast<std::uint8_t>(side);
        item.token_spans.push_back({static_cast<std::size_t>(first), item.patch_count / 4});
        out.payloads.push_back(
            random_payload(item.patch_count, features, static_cast<std::uint32_t>(first)));
        patch_begin += item.patch_count;
        out.items.push_back(std::move(item));
    }
    return out;
}

struct Prefilled {
    std::vector<std::uint8_t> snapshot;
    TokenId first = 0;
};

// The prompt through lane 0 in chunks of at most `chunk` tokens, with its images or as text.
Prefilled prefill(ink::detail::ProgramExecution& execution, const ImagePrompt& prompt,
                  std::uint32_t chunk, bool images) {
    ResolvedSamplingParameters sampling;
    sampling.temperature = 0.8F;
    sampling.seed        = 7;
    execution.reset(0);
    std::vector<std::shared_ptr<const vis::Payload>> payloads = prompt.payloads;
    std::unique_ptr<vis::PrefillSession> session;
    if (images) {
        session = execution.start_vision(prompt.items, payloads, prompt.tokens.size(),
                                         vis::suffix_uses(prompt.items, 0, false));
    }
    const auto size = static_cast<std::uint32_t>(prompt.tokens.size());
    std::optional<TokenId> first;
    for (std::uint32_t begin = 0; begin < size;) {
        std::optional<vis::Chunk> rows;
        std::uint32_t length = std::min(chunk, size - begin);
        if (session) {
            rows   = session->prepare_chunk(begin, chunk);
            length = static_cast<std::uint32_t>(rows->length);
        }
        first = execution.prefill(0, std::span<const TokenId>(prompt.tokens).subspan(begin, length),
                                  begin, begin + length == size ? &sampling : nullptr,
                                  rows ? &*rows : nullptr);
        if (session) {
            session->release_encoded_payloads();
            if (rows->item && payloads[*rows->item]) {
                fail("item " + std::to_string(*rows->item) + " keeps its payload after its chunk");
            }
        }
        begin += length;
    }
    if (images && std::any_of(payloads.begin(), payloads.end(), [](const auto& p) { return p; })) {
        fail("a payload outlives the prefill");
    }
    if (!first) { throw std::logic_error("the prefill chose no token"); }
    return {execution.snapshot(0), *first};
}

int session(const Options& options) {
    std::vector<int> devices;
    for (int device = 0; device < options.tp; ++device) { devices.push_back(device); }
    ExecutionContext execution(devices);
    if (options.tp == 2) { execution.peer_access = ops::enable_peer_access(execution); }
    const auto check_same = [](const Prefilled& a, const Prefilled& b, const std::string& what) {
        if (a.snapshot != b.snapshot || a.first != b.first) { fail(what + ": state differs"); }
    };
    std::optional<Prefilled> reference;
    std::optional<Prefilled> text;
    for (int rank = 0; rank < options.tp; ++rank) {
        const auto model = load_model(options, execution, rank);
        const exec::Parameters parameters(*model, 0);
        std::unique_ptr<const exec::Parameters> peer;
        if (options.tp == 2) { peer = std::make_unique<const exec::Parameters>(*model, 1); }
        EngineOptions engine;
        engine.tp                    = options.tp;
        engine.devices               = devices;
        engine.max_context           = 256;
        engine.max_concurrency       = 1;
        engine.prefill_chunk         = 16;
        engine.context_cache.enabled = false;
        engine.use_cuda_graph        = false;
        engine.enable_vision         = true;
        engine.vision_device         = devices[static_cast<std::size_t>(rank)];
        const auto layout = ink::detail::plan_sequence_layout(parameters, peer.get(), engine);
        auto program =
            ink::detail::make_program_execution(parameters, peer.get(), layout, execution);
        const ImagePrompt prompt = image_prompt(model->config().vision->patch_features());
        const Prefilled sixteen  = prefill(*program, prompt, 16, true);
        if (options.tp == 1) {
            check_same(sixteen, prefill(*program, prompt, 8, true), "chunks of 16 and of 8");
        }
        if (!text) { text = prefill(*program, prompt, 16, false); }
        if (sixteen.snapshot == text->snapshot) { fail("the images change nothing"); }
        if (reference) {
            check_same(*reference, sixteen, "the tower on rank 0 and on rank 1");
        } else {
            reference = sixteen;
        }
        std::printf(
            "tower on rank %d: first token %d; image workspace %zu bytes (handoff at %zu)\n", rank,
            sixteen.first, layout.rank_workspace_bytes(rank),
            layout.vision[static_cast<std::size_t>(rank)]->handoff_offset_bytes);
    }
    if (failures != 0) { return 1; }
    std::cout << "PASS\n";
    return 0;
}

// Keeps rank 0's copy of the normed embeddings and of the last visit's output, and checks that the
// ranks agree on the embeddings.
class SpliceTap final : public exec::ForwardTap {
public:
    explicit SpliceTap(std::int32_t last_visit) : last_visit_(last_visit) {}

    bool wants(std::int32_t visit, std::string_view part) const override {
        return (visit == kHeadTap && part == "embed") || (visit == last_visit_ && part.empty());
    }

    void capture(std::int32_t visit, std::string_view, const Tensor& value, std::int32_t,
                 cudaStream_t stream) override {
        (visit == kHeadTap ? embed : output) = bytes(value, stream);
    }

    void compare_ranks(std::int32_t visit, std::string_view, const Tensor& rank0,
                       const Tensor& rank1, cudaStream_t stream0, cudaStream_t stream1) override {
        if (visit == kHeadTap && bytes(rank0, stream0) != bytes(rank1, stream1)) {
            fail("the ranks' embeddings differ");
        }
    }

    static std::vector<std::uint8_t> bytes(const Tensor& value, cudaStream_t stream) {
        CUDA_CHECK(cudaStreamSynchronize(stream));
        std::vector<std::uint8_t> out(value.bytes());
        CUDA_CHECK(cudaMemcpy(out.data(), value.data, out.size(), cudaMemcpyDeviceToHost));
        return out;
    }

    std::vector<std::uint8_t> embed, output;

private:
    std::int32_t last_visit_;
};

int splice(const Options& options) {
    constexpr std::int32_t kTokens = 48;
    constexpr std::int32_t kColumn = 8;
    constexpr std::int32_t kSide   = 8; // patches: 16 merged rows
    const int tp                   = options.tp;
    std::vector<int> devices;
    for (int device = 0; device < tp; ++device) { devices.push_back(device); }
    ExecutionContext execution(devices);
    std::optional<ops::PeerEvents> events;
    std::optional<ops::HostExchange> exchange;
    const bool peer = tp == 2 && (execution.peer_access = ops::enable_peer_access(execution));
    if (tp == 2) { events.emplace(execution); }
    const auto model                  = load_model(options, execution, 0);
    const ink::TextConfig& config     = model->config().text;
    const ink::VisionConfig& tower    = model->config().vision.value();
    const ink::TextConfig rank_config = tp == 2 ? exec::shard_text_config(config, 2) : config;
    const auto H                      = static_cast<std::int32_t>(config.hidden_size);
    std::array<std::unique_ptr<exec::Parameters>, 2> parameters;
    for (int r = 0; r < tp; ++r) {
        const ScopedCurrentDevice scope(r);
        parameters[at(r)] = std::make_unique<exec::Parameters>(*model, r);
    }
    if (tp == 2 && !peer) {
        exchange.emplace(
            execution,
            exec::host_exchange_capacity(H, parameters[1]->text.output_head.weight.n, kTokens, 1),
            std::size_t(1) << 20);
        events->attach_host_exchange(&*exchange);
    }
    std::array<exec::ForwardRank<WorkspaceArena>, 2> ranks{};
    for (int r = 0; r < tp; ++r) {
        ranks[at(r)] = {.config = &rank_config, .parameters = parameters[at(r)].get(), .device = r};
    }
    const std::size_t workspace = exec::forward_workspace_bytes(config, ranks, tp, kTokens, 1);

    // The image: the tower's merged embeddings on rank 0, copied to rank 1.
    const ink::VisionItemControl control =
        ink::build_vision_control({1, kSide, kSide}, tower.merge_size, tower.position_grid);
    const auto merged = static_cast<std::uint32_t>(kSide * kSide / 4);
    const auto payload =
        random_payload(static_cast<std::size_t>(control.patches), tower.patch_features(), 5);
    const vis::WorkspacePlan plan =
        exec::plan_vision_workspace(tower, merged, vis::kWorkspaceAlignment);
    const DeviceContext& encoder = *execution.dev[0];
    DeviceBuffer encode_workspace(plan.capacity_bytes);
    Tensor handoff = vis::bind_handoff({encode_workspace.p, encode_workspace.bytes}, plan, merged);
    exec::encode_image(tower, *parameters[0]->vision, control, payload->span(), handoff,
                       {encode_workspace.p, encode_workspace.bytes}, plan, encoder.stream);
    CUDA_CHECK(cudaStreamSynchronize(encoder.stream));
    const std::vector<std::uint8_t> rows = SpliceTap::bytes(handoff, encoder.stream);
    std::array<std::unique_ptr<DeviceBuffer>, 2> copies;
    std::array<exec::ForwardImage, 2> images{};

    std::array<std::unique_ptr<DeviceBuffer>, 2> backing, ids, positions;
    std::array<std::unique_ptr<ink::VisitState>, 2> state;
    std::array<std::unique_ptr<WorkspaceArena>, 2> work;
    std::array<Tensor, 2> id_tensors, position_tensors;
    std::vector<std::int32_t> id_values(kTokens), position_values(kTokens);
    for (std::int32_t t = 0; t < kTokens; ++t) {
        id_values[std::size_t(t)]       = (t * 37 + 11) % 997;
        position_values[std::size_t(t)] = t;
    }
    for (int r = 0; r < tp; ++r) {
        const ScopedCurrentDevice scope(r);
        LayoutBuilder builder;
        const ink::VisitStateLayout layout = ink::plan_visit_state(builder, rank_config, 64);
        backing[at(r)]                     = std::make_unique<DeviceBuffer>(layout.bytes);
        state[at(r)]                       = std::make_unique<ink::VisitState>(
            DeviceSpan{backing[at(r)]->p, backing[at(r)]->bytes}, layout);
        work[at(r)]      = std::make_unique<WorkspaceArena>(workspace);
        ids[at(r)]       = std::make_unique<DeviceBuffer>(kTokens * 4);
        positions[at(r)] = std::make_unique<DeviceBuffer>(kTokens * 4);
        ids[at(r)]->copy_from_host(id_values.data(), kTokens * 4);
        positions[at(r)]->copy_from_host(position_values.data(), kTokens * 4);
        id_tensors[at(r)]       = Tensor(ids[at(r)]->p, DType::I32, {kTokens});
        position_tensors[at(r)] = Tensor(positions[at(r)]->p, DType::I32, {kTokens});
        copies[at(r)]           = std::make_unique<DeviceBuffer>(handoff.bytes());
        CUDA_CHECK(::ninfer::memcpy_device_async(copies[at(r)]->p, handoff.data, handoff.bytes(),
                                                 execution.dev[at(r)]->stream));
        CUDA_CHECK(cudaStreamSynchronize(execution.dev[at(r)]->stream));
        images[at(r)] = {
            kColumn, Tensor(copies[at(r)]->p, DType::BF16, {H, static_cast<std::int32_t>(merged)})};
        ranks[at(r)].work      = work[at(r)].get();
        ranks[at(r)].stream    = execution.dev[at(r)]->stream;
        ranks[at(r)].state     = state[at(r)].get();
        ranks[at(r)].positions = &position_tensors[at(r)];
    }
    const ScopedCurrentDevice scope(0);
    const auto V = static_cast<std::int32_t>(config.unpadded_vocab_size);
    DeviceBuffer logits_memory(std::size_t(V) * 2);
    Tensor logits(logits_memory.p, DType::BF16, {V, 1});
    const auto run = [&](bool image) {
        for (int r = 0; r < tp; ++r) {
            const ScopedCurrentDevice rank(r);
            state[at(r)]->reset(execution.dev[at(r)]->stream);
            ranks[at(r)].image = image ? &images[at(r)] : nullptr;
        }
        SpliceTap tap(static_cast<std::int32_t>(config.visits.size()) - 1);
        exec::Forward<WorkspaceArena> forward(
            config, ranks, tp, {&execution, events ? &*events : nullptr}, kTokens, 1);
        forward.run(id_tensors, exec::ForwardColumns{kTokens, 0, 1},
                    exec::ForwardLogits{&logits, nullptr}, &tap);
        for (int r = 0; r < tp; ++r) {
            CUDA_CHECK(cudaStreamSynchronize(execution.dev[at(r)]->stream));
        }
        return tap;
    };
    const SpliceTap text     = run(false);
    const SpliceTap image    = run(true);
    const std::size_t column = std::size_t(H) * 2;
    const std::size_t first  = column * kColumn;
    if (image.embed.size() != text.embed.size() || image.embed.size() < first + rows.size()) {
        fail("embedding sizes");
    } else {
        if (!std::equal(rows.begin(), rows.end(), image.embed.begin() + std::ptrdiff_t(first))) {
            fail("the image's columns are not its merged embeddings");
        }
        if (!std::equal(text.embed.begin(), text.embed.begin() + std::ptrdiff_t(first),
                        image.embed.begin()) ||
            !std::equal(text.embed.begin() + std::ptrdiff_t(first + rows.size()), text.embed.end(),
                        image.embed.begin() + std::ptrdiff_t(first + rows.size()))) {
            fail("the columns outside the image differ from the text call's");
        }
    }
    if (image.output == text.output) { fail("the image changes no visit output"); }
    if (failures != 0) { return 1; }
    std::cout << "PASS\n";
    return 0;
}

Options parse(int argc, char** argv) {
    Options out;
    for (int i = 1; i < argc; ++i) {
        const std::string arg = argv[i];
        const auto value      = [&]() -> std::string {
            if (i + 1 >= argc) { throw std::invalid_argument(arg + " needs a value"); }
            return argv[++i];
        };
        if (arg == "--mode") {
            out.mode = value();
        } else if (arg == "--artifact") {
            out.artifact = value();
        } else if (arg == "--tp") {
            out.tp = std::stoi(value());
        } else if (arg == "--vision-rank") {
            out.vision_rank = std::stoi(value());
        } else if (arg == "--image") {
            const std::string spec = value();
            const auto first       = spec.find(':');
            const auto second      = spec.find(':', first + 1);
            Image image;
            if (first == std::string::npos || second == std::string::npos ||
                std::sscanf(spec.substr(first + 1, second - first - 1).c_str(), "%dx%d",
                            &image.rows, &image.columns) != 2) {
                throw std::invalid_argument("--image is PAYLOAD:ROWSxCOLUMNS:DIRECTORY");
            }
            image.payload = spec.substr(0, first);
            image.out     = spec.substr(second + 1);
            out.images.push_back(std::move(image));
        } else if (arg == "--blocks") {
            std::stringstream list(value());
            for (std::string item; std::getline(list, item, ',');) {
                out.blocks.insert(std::stoi(item));
            }
        } else {
            throw std::invalid_argument("unknown argument " + arg);
        }
    }
    return out;
}

} // namespace

int main(int argc, char** argv) {
    try {
        const Options options = parse(argc, argv);
        int devices           = 0;
        if (options.tp != 1 && options.tp != 2) { throw std::invalid_argument("--tp is 1 or 2"); }
        if (options.vision_rank < 0 || options.vision_rank >= options.tp) {
            throw std::invalid_argument("--vision-rank names no rank");
        }
        if (options.artifact.empty() || cudaGetDeviceCount(&devices) != cudaSuccess ||
            devices < options.tp) {
            std::cout << "SKIP: needs --artifact and " << options.tp << " CUDA devices\n";
            return 77;
        }
        if (options.mode == "dump") { return dump(options); }
        if (options.mode == "session") { return session(options); }
        if (options.mode == "splice") { return splice(options); }
        throw std::invalid_argument("unknown --mode " + options.mode);
    } catch (const std::exception& error) {
        std::cerr << "FAIL: " << error.what() << '\n';
        return 1;
    }
}
