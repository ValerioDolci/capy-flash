// Compare the same Inkling 2 calls under the configured-off and direct peer policies. Each
// policy runs in a fresh process: enabling peer access affects the CUDA primary contexts.
#include "artifact/reader.h"
#include "models/inkling2/execution/parameters.h"
#include "models/inkling2/load.h"
#include "models/inkling2/program/execution.h"
#include "models/inkling2/program/program_impl.h"
#include "models/require_peer_access.h"
#include "models/transport_test_util.h"
#include "ninfer/engine.h"

#include <array>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

namespace {

using namespace ninfer;
namespace ink       = ninfer::models::inkling2;
namespace transport = ninfer::test::transport;

constexpr std::array kProgramWidths{767U, 768U, 2048U, 4096U};
constexpr std::uint32_t kEngineChunk      = 2048;
constexpr std::uint32_t kOutputTokens     = 24;
constexpr std::string_view kDirectEager   = "direct peer copies";
constexpr std::string_view kHostEager     = "pinned host exchange";
constexpr std::string_view kDirectOverlap = "direct peer lanes + halves";
constexpr std::string_view kHostOverlap   = "pinned host lanes + halves";

void require(bool condition, std::string_view message) {
    if (!condition) { throw std::runtime_error(std::string(message)); }
}

std::vector<TokenId> prompt_ids(std::uint32_t length, std::uint32_t offset = 0) {
    std::vector<TokenId> ids(length);
    for (std::uint32_t i = 0; i < length; ++i) {
        ids[i] = static_cast<TokenId>((i * 37U + 11U + offset) % 997U);
    }
    return ids;
}

void write_snapshot(const std::filesystem::path& out, const std::string& label,
                    const ink::detail::ProgramExecution& program) {
    const auto bytes = program.snapshot(0);
    require(!bytes.empty(), "empty Program snapshot");
    std::ofstream dump(out / label, std::ios::binary);
    dump.write(reinterpret_cast<const char*>(bytes.data()),
               static_cast<std::streamsize>(bytes.size()));
    require(bool(dump), "cannot write Program snapshot");
}

int run_program(const std::filesystem::path& artifact, const std::filesystem::path& out,
                ExecutionContext& execution, bool direct) {
    artifact::Reader reader(artifact);
    auto plan  = ink::plan_load(reader, models::LoadOptions{.tp = 2});
    auto model = ink::materialize_model(std::move(plan), execution);
    const ink::execution::Parameters rank0(*model, 0), rank1(*model, 1);
    EngineOptions options;
    options.tp                    = 2;
    options.max_context           = kProgramWidths.back() + 128;
    options.prefill_chunk         = kProgramWidths.back();
    options.context_cache.enabled = false;
    const auto layout             = ink::detail::plan_sequence_layout(rank0, &rank1, options);
    auto program      = ink::detail::make_program_execution(rank0, &rank1, layout, execution);
    const auto status = program->tp_transport();
    require(status.eager_transport == (direct ? kDirectEager : kHostEager) &&
                status.prefill_overlap == (direct ? kDirectOverlap : kHostOverlap) &&
                status.transport == "mailbox" && status.slot_bytes > 0,
            "unexpected Program transports");
    ResolvedSamplingParameters sampling;
    sampling.temperature = 0.8F;
    sampling.seed        = 7;
    std::ofstream ids(out / "program-tokens");
    for (const auto width : kProgramWidths) {
        program->reset(0);
        models::PromptEnd end;
        const auto first =
            program->prefill(0, prompt_ids(width), 0, &sampling, nullptr, nullptr, &end);
        require(first.has_value() && !end.logits.empty() && end.frontier == width,
                "prefill did not write the prompt-end logits");
        write_snapshot(out, "prefill-" + std::to_string(width), *program);
        std::vector<TokenId> continuation{*first};
        for (std::uint32_t step = 0; step < 3; ++step) {
            const std::array input{continuation.back()};
            continuation.push_back(program->decode(0, input, width + step, sampling, continuation));
        }
        write_snapshot(out, "decode-" + std::to_string(width), *program);
        for (const TokenId token : continuation) { ids << token << ' '; }
        ids << '\n';
    }
    require(bool(ids), "cannot write Program tokens");
    return 0;
}

RequestOptions request(bool reuse) {
    RequestOptions options;
    options.execution.sampling.temperature    = 0;
    options.execution.requested_output_tokens = kOutputTokens;
    options.execution.allow_prefix_reuse      = reuse;
    options.stop.include_model_defaults       = false;
    return options;
}

void write_result(std::ostream& out, const GenerationResult& result, SpeculativeBackend backend) {
    require(result.generated_token_ids.size() == kOutputTokens, "truncated Engine generation");
    out << result.prompt.prompt_tokens << ' ' << result.reused_prompt_tokens << ' '
        << static_cast<int>(result.prefix_reuse_path) << ' '
        << static_cast<int>(result.finish_reason) << '\n';
    for (const TokenId token : result.generated_token_ids) { out << token << ' '; }
    out << '\n';
    const auto& spec = result.speculative;
    if (backend == SpeculativeBackend::None) { return; }
    std::cout << "backend " << static_cast<int>(backend) << ": " << spec.rounds << " rounds, "
              << spec.accepted_tokens << " accepted drafts\n";
    // Auto chooses from measured step costs, so its counts are observations rather than
    // invariants. Each fixed drafter must verify proposals with identical acceptance.
    if (backend == SpeculativeBackend::Auto) { return; }
    require(spec.backend == backend && spec.rounds > 0 && spec.drafted_tokens > 0,
            "the fixed drafter did not verify proposals");
    out << spec.rounds << ' ' << spec.drafted_tokens << ' ' << spec.accepted_tokens << '\n';
    for (const auto length : spec.accepted_lengths) { out << static_cast<int>(length) << ' '; }
    out << '\n';
}

PreparedPrompt vision_prompt(const Engine& engine) {
    std::string prefix, suffix;
    for (int i = 0; i < 430; ++i) { prefix += " alpha beta"; }
    for (int i = 0; i < 1100; ++i) { suffix += " green blue"; }
    // One deterministic RGB image. Alternating text tokens make the placeholder run
    // distinguishable regardless of the artifact's image token ID.
    constexpr int kSide      = 640;
    const std::string header = "P6\n640 640\n255\n";
    MessagePart image;
    image.kind             = MessagePartKind::Media;
    image.media.kind       = MediaKind::Image;
    image.media.media_type = "image/x-portable-pixmap";
    image.media.bytes.assign(header.begin(), header.end());
    for (int i = 0; i < kSide * kSide * 3; ++i) {
        image.media.bytes.push_back(static_cast<std::uint8_t>(i * 53 + i / kSide));
    }
    PromptInput input;
    input.messages.push_back(
        ChatMessage{.role  = ChatRole::User,
                    .parts = {MessagePart{.text = std::move(prefix)}, std::move(image),
                              MessagePart{.text = " Describe the image. " + suffix}}});
    auto prompt       = engine.prepare(std::move(input));
    const auto tokens = prompt.token_ids();
    const auto stats  = prompt.preparation_stats();
    require(stats.media_items == 1 && stats.vision_tokens > 1 && tokens.size() >= kEngineChunk,
            "expected one image in a full prefill chunk");
    std::size_t begin = 0, length = 0;
    for (std::size_t i = 0; i < tokens.size();) {
        std::size_t end = i + 1;
        while (end < tokens.size() && tokens[end] == tokens[i]) { ++end; }
        if (end - i > length) {
            begin  = i;
            length = end - i;
        }
        i = end;
    }
    require(length == stats.vision_tokens && begin < kEngineChunk / 2 &&
                begin + length > kEngineChunk / 2 && begin + length <= kEngineChunk,
            "image rows do not cross the half boundary of the first call");
    std::cout << "image rows [" << begin << ", " << begin + length << "), half boundary "
              << kEngineChunk / 2 << '\n';
    return prompt;
}

int run_engine(const std::filesystem::path& artifact, const std::filesystem::path& out,
               std::string_view mode, bool direct) {
    const bool vision  = mode == "vision";
    const bool batch   = mode == "batch";
    const auto backend = mode == "mtp"       ? SpeculativeBackend::Mtp
                         : mode == "dflash2" ? SpeculativeBackend::DFlash2
                         : mode == "auto"    ? SpeculativeBackend::Auto
                                             : SpeculativeBackend::None;
    const artifact::Reader reader(artifact);
    const auto& components = reader.directory().components;
    if ((vision && !components.contains("vision")) ||
        ((backend == SpeculativeBackend::Mtp || backend == SpeculativeBackend::Auto) &&
         !components.contains("mtp")) ||
        ((backend == SpeculativeBackend::DFlash2 || backend == SpeculativeBackend::Auto) &&
         !components.contains("dflash2"))) {
        std::cout << "SKIP: artifact lacks the component for " << mode << '\n';
        return 77;
    }
    EngineOptions options;
    options.artifact_path         = artifact;
    options.tp                    = 2;
    options.devices               = {0, 1};
    options.allow_peer_access     = direct;
    options.max_context           = 8192;
    options.kv_capacity           = KvCapacityPolicy::explicit_capacity(batch ? 16384 : 8192);
    options.max_concurrency       = batch ? 2 : 1;
    options.prefill_chunk         = kEngineChunk;
    options.context_cache.enabled = !batch;
    options.use_cuda_graph        = true;
    options.enable_vision         = vision;
    if (vision) { options.vision_device = 1; }
    if (backend != SpeculativeBackend::None) {
        options.speculative.backend      = backend;
        options.speculative.draft_tokens = 3;
    }
    Engine engine(options);
    const auto status = engine.load_summary();
    require(status.peer_access == direct && status.peer_access_disabled != direct &&
                status.tp_eager_transport == (direct ? kDirectEager : kHostEager) &&
                status.tp_prefill_overlap == (direct ? kDirectOverlap : kHostOverlap) &&
                status.tp_transport == "mailbox",
            "unexpected Engine transports: " + status.tp_eager_transport + ", " +
                status.tp_prefill_overlap + ", " + status.tp_transport);
    std::ofstream dump(out / "engine-results");
    if (batch) {
        auto first  = engine.submit(engine.prepare_tokens(prompt_ids(2560)), request(false));
        auto second = engine.submit(engine.prepare_tokens(prompt_ids(2560, 1)), request(false));
        write_result(dump, first.wait(), backend);
        write_result(dump, second.wait(), backend);
        const auto runtime = engine.runtime_stats();
        require(runtime.decode_row_rounds > runtime.decode_rounds,
                "concurrent requests did not share a decode batch");
    } else if (vision) {
        const auto result = engine.generate(vision_prompt(engine), request(false));
        require(result.prompt.has_media, "Engine did not prefill any image");
        write_result(dump, result, backend);
    } else {
        const auto ids = prompt_ids(2560);
        const auto cold =
            engine
                .submit(engine.prepare_tokens(ids), request(true), OutputConsumerMode::Aggregate,
                        GenerationObservationOptions{.accepted_length_steps = kOutputTokens})
                .wait();
        require(cold.reused_prompt_tokens == 0, "expected cold prefill");
        write_result(dump, cold, backend);
        if (mode == "text") {
            const auto reused = engine.generate(engine.prepare_tokens(ids), request(true));
            require(reused.reused_prompt_tokens != 0, "expected a resumed prompt");
            require(reused.generated_token_ids == cold.generated_token_ids,
                    "resumed prompt changed the generated tokens");
            write_result(dump, reused, backend);
        }
    }
    require(bool(dump), "cannot write Engine results");
    return 0;
}

} // namespace

int main(int argc, char** argv) {
    try {
        if (argc < 3 || std::string_view(argv[1]) != "--artifact") {
            std::cout
                << "SKIP: supply --artifact PATH [program|text|vision|batch|mtp|dflash2|auto]\n";
            return 77;
        }
        const std::filesystem::path artifact = argv[2];
        const std::string mode               = argc > 3 ? argv[3] : "program";
        const bool program                   = mode == "program";
        require(program || mode == "text" || mode == "vision" || mode == "batch" || mode == "mtp" ||
                    mode == "dflash2" || mode == "auto",
                "unknown transport test mode");
        if (argc == 6) {
            const std::filesystem::path out = argv[4];
            const bool direct               = std::string_view(argv[5]) == "direct";
            require(direct || std::string_view(argv[5]) == "host", "unknown transport arm");
            int devices = 0;
            if (cudaGetDeviceCount(&devices) != cudaSuccess || devices < 2) {
                std::cout << "SKIP: needs two CUDA devices\n";
                return 77;
            }
            if (program || direct) {
                ExecutionContext execution(std::vector<int>{0, 1});
                if (direct) {
                    if (const int skip = ninfer::test::require_direct_peer_access(execution)) {
                        return skip;
                    }
                }
                if (program) { return run_program(artifact, out, execution, direct); }
            }
            return run_engine(artifact, out, mode, direct);
        }
        require(argc == 4, "expected --artifact PATH MODE");
        transport::ScratchDirectory host("inkling-host"), peer("inkling-peer");
        const auto self = std::filesystem::absolute(argv[0]);
        const int host_status =
            transport::run_process(self, {"--artifact", artifact, mode, host.path, "host"});
        if (host_status != 0) { return host_status; }
        const int peer_status =
            transport::run_process(self, {"--artifact", artifact, mode, peer.path, "direct"});
        if (peer_status != 0) { return peer_status; }
        const auto compare = [&](const std::string& name) {
            return transport::compare_dumps(host.path / name, peer.path / name, name);
        };
        if (!program) { return compare("engine-results"); }
        int failures = compare("program-tokens");
        for (const auto width : kProgramWidths) {
            failures += compare("prefill-" + std::to_string(width));
            failures += compare("decode-" + std::to_string(width));
        }
        return failures == 0 ? 0 : 1;
    } catch (const std::exception& error) {
        std::cerr << "FAIL: " << error.what() << '\n';
        return 1;
    }
}
