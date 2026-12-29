#include "serve/http_server.h"

#include "serve/anthropic_messages.h"
#include "serve/http_transport.h"
#include "serve/metrics.h"
#include "serve/openai_common.h"
#include "serve/request_log.h"
#include "serve/request_validation.h"
#include "product/speculative_options.h"

#include <nlohmann/json.hpp>

#include <atomic>
#include <charconv>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <exception>
#include <memory>
#include <mutex>
#include <optional>
#include <stdexcept>
#include <string>
#include <string_view>
#include <system_error>
#include <utility>
#include <vector>

namespace ninfer::serve {
namespace {

bool is_anthropic_path(std::string_view path) { return path.starts_with("/v1/messages"); }

bool is_openai_path(std::string_view path) {
    return path.starts_with("/v1/") && !is_anthropic_path(path);
}

void ensure_openai_request_id(const httplib::Request& request, httplib::Response& response) {
    if (is_openai_path(request.path) && !response.has_header("x-request-id")) {
        response.set_header("x-request-id", new_openai_request_id());
    }
}

// An error raised outside a protocol handler, in the shape of the API the path belongs to.
void write_route_error(const httplib::Request& request, httplib::Response& response,
                       const ApiError& error) {
    if (is_anthropic_path(request.path)) {
        write_anthropic_error(response, error, new_anthropic_request_id());
    } else {
        write_openai_error(response, error);
    }
}

ThroughputReport make_throughput_report(const ninfer::RuntimeStats& previous,
                                        const ninfer::RuntimeStats& current,
                                        double interval_seconds) {
    return ThroughputReport{
        .interval_seconds = interval_seconds,
        .computed_prefill_tokens =
            current.computed_prefill_tokens - previous.computed_prefill_tokens,
        .committed_decode_tokens =
            current.committed_decode_tokens - previous.committed_decode_tokens,
        .decode_rounds     = current.decode_rounds - previous.decode_rounds,
        .decode_row_rounds = current.decode_row_rounds - previous.decode_row_rounds,
        .previous          = previous,
        .current           = current,
    };
}

bool report_has_activity(const ThroughputReport& report) {
    return report.computed_prefill_tokens != 0 || report.committed_decode_tokens != 0 ||
           report.decode_rounds != 0 || report.current.running_requests != 0 ||
           report.current.waiting_requests != 0 || report.current.materializing_requests != 0 ||
           report.current.capture_pending_requests != 0 ||
           report.current.terminal_pending_requests != 0 ||
           report.current.active_captures_completed != report.previous.active_captures_completed ||
           report.current.active_captures_aborted != report.previous.active_captures_aborted ||
           report.current.root_selections != report.previous.root_selections ||
           report.current.private_endpoint_selections !=
               report.previous.private_endpoint_selections ||
           report.current.private_turn_closure_selections !=
               report.previous.private_turn_closure_selections ||
           report.current.private_response_replay_selections !=
               report.previous.private_response_replay_selections ||
           report.current.private_long_anchor_selections !=
               report.previous.private_long_anchor_selections ||
           report.current.shared_stable_prefix_selections !=
               report.previous.shared_stable_prefix_selections ||
           report.current.state_moves != report.previous.state_moves ||
           report.current.state_forks != report.previous.state_forks ||
           report.current.state_restores != report.previous.state_restores ||
           report.current.state_d2h_count != report.previous.state_d2h_count ||
           report.current.state_h2d_count != report.previous.state_h2d_count ||
           report.current.state_d2d_count != report.previous.state_d2d_count ||
           report.current.main_kv_d2h_pages != report.previous.main_kv_d2h_pages ||
           report.current.main_kv_h2d_pages != report.previous.main_kv_h2d_pages ||
           report.current.main_kv_d2d_pages != report.previous.main_kv_d2d_pages ||
           report.current.backend_kv_d2h_pages != report.previous.backend_kv_d2h_pages ||
           report.current.backend_kv_h2d_pages != report.previous.backend_kv_h2d_pages ||
           report.current.backend_kv_d2d_pages != report.previous.backend_kv_d2d_pages ||
           report.current.pressure_spill_pages != report.previous.pressure_spill_pages ||
           report.current.partial_tail_cow_pages != report.previous.partial_tail_cow_pages ||
           report.current.pressure_private_owners_degraded !=
               report.previous.pressure_private_owners_degraded ||
           report.current.pressure_private_owners_evicted !=
               report.previous.pressure_private_owners_evicted ||
           report.current.pressure_shared_owners_degraded !=
               report.previous.pressure_shared_owners_degraded ||
           report.current.pressure_shared_owners_evicted !=
               report.previous.pressure_shared_owners_evicted ||
           report.current.pressure_checkpoints_dropped !=
               report.previous.pressure_checkpoints_dropped ||
           report.current.pressure_searches != report.previous.pressure_searches ||
           report.current.pressure_search_budget_exhaustions !=
               report.previous.pressure_search_budget_exhaustions ||
           report.current.pressure_maximal_fallback_selections !=
               report.previous.pressure_maximal_fallback_selections ||
           report.current.historical_fork_hits != report.previous.historical_fork_hits ||
           report.current.device_state_occupied_slots !=
               report.previous.device_state_occupied_slots ||
           report.current.host_state_occupied_slots != report.previous.host_state_occupied_slots ||
           report.current.device_main_kv_occupied_pages !=
               report.previous.device_main_kv_occupied_pages ||
           report.current.device_backend_kv_occupied_pages !=
               report.previous.device_backend_kv_occupied_pages ||
           report.current.device_main_kv_lease_pages !=
               report.previous.device_main_kv_lease_pages ||
           report.current.device_backend_kv_lease_pages !=
               report.previous.device_backend_kv_lease_pages ||
           report.current.kv_lease_shortened_answers !=
               report.previous.kv_lease_shortened_answers ||
           report.current.kv_cache_requeued_requests !=
               report.previous.kv_cache_requeued_requests ||
           report.current.host_kv_occupied_bytes != report.previous.host_kv_occupied_bytes ||
           report.current.shared_active_references != report.previous.shared_active_references ||
           report.current.host_work.engine_boundary_ns !=
               report.previous.host_work.engine_boundary_ns ||
           report.current.host_work.program_submit_ns !=
               report.previous.host_work.program_submit_ns ||
           report.current.host_work.program_post_ns != report.previous.host_work.program_post_ns ||
           report.current.host_work.engine_commit_output_ns !=
               report.previous.host_work.engine_commit_output_ns ||
           report.current.host_work.engine_maintenance_ns !=
               report.previous.host_work.engine_maintenance_ns ||
           report.current.host_work.device_wait_ns != report.previous.host_work.device_wait_ns;
}

const char* endpoint_name(std::string_view path) noexcept {
    if (path == "/v1/chat/completions") { return "openai_chat_completions"; }
    if (path == "/v1/responses") { return "openai_responses"; }
    if (path == "/v1/responses/input_tokens") { return "openai_responses_input_tokens"; }
    if (path == "/v1/messages") { return "anthropic_messages"; }
    if (path == "/v1/messages/count_tokens") { return "anthropic_count_tokens"; }
    return "http_route";
}

std::string response_request_id(const httplib::Response& response) {
    if (response.has_header("x-request-id")) { return response.get_header_value("x-request-id"); }
    if (response.has_header("request-id")) { return response.get_header_value("request-id"); }
    return {};
}

} // namespace

ApiError internal_error(std::string message) {
    ApiError error;
    error.status  = 500;
    error.type    = "server_error";
    error.message = std::move(message);
    return error;
}

void write_openai_error(httplib::Response& response, const ApiError& error) {
    response.status = error.status;
    response.set_content(make_error_body(error), "application/json");
}

void write_anthropic_error(httplib::Response& response, const ApiError& api_error,
                           const std::string& request_id) {
    const ApiError error = normalize_anthropic_error(api_error);
    response.status      = error.status;
    response.headers.erase("request-id");
    response.set_header("request-id", request_id);
    response.set_content(make_anthropic_error_body(error, request_id), "application/json");
}

httplib::Server::HandlerResponse handle_unrendered_http_error(const ServeOptions& options,
                                                              const httplib::Request& request,
                                                              httplib::Response& response) {
    ensure_openai_request_id(request, response);
    if (!response.body.empty()) { return httplib::Server::HandlerResponse::Unhandled; }

    ApiError error;
    if (response.status == 413) {
        error.status  = 413;
        error.type    = "invalid_request_error";
        error.code    = "request_too_large";
        error.message = "request body exceeds the configured payload limit of " +
                        std::to_string(options.max_request_bytes) + " bytes";
    } else if (response.status == 404 && is_anthropic_path(request.path)) {
        error.status  = 404;
        error.code    = "not_found";
        error.message = "requested Anthropic resource was not found";
    } else {
        return httplib::Server::HandlerResponse::Unhandled;
    }
    write_route_error(request, response, error);
    return httplib::Server::HandlerResponse::Handled;
}

bool api_key_equal(std::string_view given, std::string_view api_key) noexcept {
    unsigned char differ = given.size() == api_key.size() ? 0 : 1;
    for (std::size_t index = 0; index < api_key.size(); ++index) {
        const unsigned char byte =
            index < given.size() ? static_cast<unsigned char>(given[index]) : 0;
        differ |= static_cast<unsigned char>(byte ^ static_cast<unsigned char>(api_key[index]));
    }
    return differ == 0;
}

bool matches_bearer_credential(std::string_view authorization, std::string_view api_key) noexcept {
    if (api_key.empty()) { return false; }
    const auto is_whitespace = [](char value) { return value == ' ' || value == '\t'; };
    const auto ascii_equal   = [](char lhs, char rhs) {
        if (lhs >= 'A' && lhs <= 'Z') { lhs = static_cast<char>(lhs - 'A' + 'a'); }
        if (rhs >= 'A' && rhs <= 'Z') { rhs = static_cast<char>(rhs - 'A' + 'a'); }
        return lhs == rhs;
    };

    std::size_t position = 0;
    while (position < authorization.size() && is_whitespace(authorization[position])) {
        ++position;
    }
    constexpr std::string_view scheme = "Bearer";
    if (authorization.size() - position < scheme.size()) { return false; }
    for (std::size_t index = 0; index < scheme.size(); ++index) {
        if (!ascii_equal(authorization[position + index], scheme[index])) { return false; }
    }
    position += scheme.size();
    if (position == authorization.size() || !is_whitespace(authorization[position])) {
        return false;
    }
    while (position < authorization.size() && is_whitespace(authorization[position])) {
        ++position;
    }
    std::size_t end = authorization.size();
    while (end > position && is_whitespace(authorization[end - 1])) { --end; }
    return api_key_equal(authorization.substr(position, end - position), api_key);
}

namespace {
// True only for a dotted-quad entirely inside 127.0.0.0/8 (four decimal octets 0-255, first ==
// 127). Deliberately strict: it must be a real IPv4 literal, so a rebinding host like
// "127.0.0.1.attacker.com" or "127.0.0.1@evil" is NOT accepted.
bool is_ipv4_loopback_literal(std::string_view s) noexcept {
    int octets    = 0;
    std::size_t i = 0;
    while (true) {
        int value = 0, digits = 0;
        while (i < s.size() && s[i] >= '0' && s[i] <= '9') {
            value = value * 10 + (s[i] - '0');
            if (++digits > 3) { return false; }
            ++i;
        }
        if (digits == 0 || value > 255) { return false; }
        if (octets == 0 && value != 127) { return false; }
        ++octets;
        if (i == s.size()) { break; }
        if (s[i] != '.') { return false; } // stray char (letter, '@', ':') => not an IPv4 literal
        ++i;
    }
    return octets == 4;
}

// "localhost" (any case), the IPv6 loopback "::1", and 127.0.0.0/8 are loopback. The input is a
// URL authority; a bracketed IPv6 literal or a trailing :port is stripped first.
bool authority_is_loopback(std::string_view authority) noexcept {
    if (!authority.empty() && authority.front() == '[') {
        const auto close = authority.find(']');
        if (close == std::string_view::npos) { return false; }
        authority = authority.substr(1, close - 1); // strip [ ] around an IPv6 literal
    } else {
        const auto colon = authority.find(':'); // strip a :port (bare IPv6 has no port form here)
        if (colon != std::string_view::npos) { authority = authority.substr(0, colon); }
    }
    if (authority == "::1") { return true; }
    if (authority.size() == 9) { // "localhost", case-insensitive
        static constexpr char kLocal[] = "localhost";
        bool match                     = true;
        for (std::size_t i = 0; i < 9; ++i) {
            char c = authority[i];
            if (c >= 'A' && c <= 'Z') { c = static_cast<char>(c - 'A' + 'a'); }
            if (c != kLocal[i]) {
                match = false;
                break;
            }
        }
        if (match) { return true; }
    }
    return is_ipv4_loopback_literal(authority);
}
} // namespace

bool host_header_is_local(std::string_view host_header) noexcept {
    if (host_header.empty()) { return true; }
    return authority_is_loopback(host_header);
}

bool origin_header_is_local(std::string_view origin_header) noexcept {
    if (origin_header.empty()) { return true; }
    const auto sep = origin_header.find("://");
    if (sep == std::string_view::npos) { return false; } // "null" or malformed
    std::string_view authority = origin_header.substr(sep + 3);
    const auto slash           = authority.find('/');
    if (slash != std::string_view::npos) { authority = authority.substr(0, slash); }
    return authority_is_loopback(authority);
}

HttpServer::HttpServer(ServeOptions options, std::shared_ptr<spdlog::logger> logger)
    : options_(std::move(options)),
      request_limits_{.default_max_tokens = options_.default_max_tokens,
                      .max_json_depth     = options_.max_request_json_depth,
                      .constraints        = options_.constraint_limits},
      openai_responses_store_(options_.response_store_max_records,
                              options_.response_store_max_bytes),
      operational_log_(logger),
      request_jsonl_(options_.request_log_jsonl, options_.artifact_path, std::move(logger)) {
    const std::size_t queued_requests =
        static_cast<std::size_t>(options_.max_concurrency) + options_.max_pending_requests;
    const std::size_t worker_count = queued_requests + 1;
    server_.new_task_queue         = [queued_requests, worker_count] {
        return new httplib::ThreadPool(worker_count, worker_count, queued_requests);
    };
    server_.set_socket_options(configure_http_server_socket);
    server_.set_payload_max_length(options_.max_request_bytes);
    register_routes();
}

HttpServer::RequestLifecycle::RequestLifecycle(HttpServer& owner, RequestLogContext context)
    : owner_(&owner), context_(std::move(context)) {
    owner_->record_request_start(context_);
}

bool HttpServer::RequestLifecycle::claim(State terminal) noexcept {
    State expected = State::Pending;
    return state_.compare_exchange_strong(expected, terminal, std::memory_order_acq_rel);
}

void HttpServer::RequestLifecycle::done(const GenerationOutcome& outcome) {
    if (claim(State::Done)) { owner_->record_request_done(context_, outcome); }
}

void HttpServer::RequestLifecycle::failure(const RequestFailure& failure) {
    if (claim(State::Error)) { owner_->record_request_failure(context_, failure); }
}

void HttpServer::RequestLifecycle::response_failure(const RequestFailure& failure) {
    owner_->record_response_failure(context_.id, failure);
}

std::shared_ptr<HttpServer::RequestLifecycle> HttpServer::begin_request(RequestLogContext context) {
    return std::make_shared<RequestLifecycle>(*this, std::move(context));
}

void HttpServer::serve_generation(const httplib::Request& req, httplib::Response& res,
                                  std::shared_ptr<GenerationEndpoint> endpoint,
                                  std::string protocol, GenerationRequest& generation,
                                  const RequestLogMetadata& metadata,
                                  ninfer::GenerationObservationOptions observation,
                                  ContextCacheHints cache_hints) {
    const std::uint64_t req_id = ++request_seq_;
    const auto reject          = [&](const ApiError& error) {
        record_request_rejected(
            make_request_rejection_log_context(req_id, protocol, generation, metadata, error));
        endpoint->write_error(res, error);
    };
    PreparedRequest prepared;
    try {
        prepared = service_->prepare(
            generation,
            metadata.stream ? GenerationConsumerMode::Streaming : GenerationConsumerMode::Aggregate,
            observation, [&req] { return client_disconnected(req); }, std::move(cache_hints));
    } catch (const ApiException& exception) {
        reject(endpoint->api_error(exception.error()));
        return;
    } catch (const std::exception& exception) {
        reject(endpoint->internal_error(exception));
        return;
    }

    endpoint->identify(prepared);
    auto lifecycle = begin_request(
        make_request_log_context(req_id, std::move(protocol), generation, metadata, prepared));
    generation.messages.clear();

    // A step after the generation: a failure is logged against `phase` and returned as the error
    // the client receives.
    const auto after_generation = [endpoint,
                                   lifecycle](RequestFailurePhase phase,
                                              const auto& step) -> std::optional<ApiError> {
        try {
            step();
            return std::nullopt;
        } catch (const ApiException& exception) {
            const ApiError error = endpoint->api_error(exception.error());
            lifecycle->response_failure(make_request_failure(phase, error));
            return error;
        } catch (const std::exception& exception) {
            lifecycle->response_failure(make_internal_request_failure(phase, exception.what()));
            return endpoint->internal_error(exception);
        }
    };

    if (!metadata.stream) {
        GenerationOutcome outcome;
        try {
            outcome = service_->run(prepared, nullptr, [&req] { return client_disconnected(req); });
        } catch (const ApiException& exception) {
            const ApiError error = endpoint->api_error(exception.error());
            lifecycle->failure(make_generation_request_failure(error));
            endpoint->write_error(res, error);
            return;
        } catch (const std::exception& exception) {
            lifecycle->failure(
                make_internal_request_failure(RequestFailurePhase::Generation, exception.what()));
            endpoint->write_error(res, endpoint->internal_error(exception));
            return;
        }
        lifecycle->done(outcome);
        if (outcome.finish_reason == ninfer::FinishReason::Cancelled &&
            !endpoint->renders_cancelled()) {
            // Only the client cancels a non-streaming run (it disconnected).
            lifecycle->response_failure(
                make_client_disconnected_failure(RequestFailurePhase::Transport));
            return;
        }
        std::optional<ApiError> error = after_generation(
            RequestFailurePhase::ResponseRender, [&] { endpoint->render(prepared, outcome); });
        if (!error) {
            error = after_generation(RequestFailurePhase::ResponseStore,
                                     [&] { endpoint->store(prepared); });
        }
        if (!error) {
            error = after_generation(RequestFailurePhase::ResponseRender, [&] {
                set_owned_json_content(res, endpoint->body(), prepared.lifetime);
            });
        }
        if (error) { endpoint->write_error(res, *error); }
        return;
    }

    try {
        auto stream = std::make_shared<HttpGenerationStream>(std::move(prepared));
        endpoint->open_stream(stream->prepared);

        prepare_sse_response(res);
        res.set_chunked_content_provider(
            "text/event-stream",
            [this, stream, endpoint, lifecycle, after_generation](std::size_t,
                                                                  httplib::DataSink& sink) -> bool {
                if (stream->started.exchange(true, std::memory_order_acq_rel)) {
                    sink.done();
                    return true;
                }
                SseTransport transport(sink, stream->cancelled);
                const auto send_error = [&](const ApiError& error) {
                    try {
                        endpoint->write_stream_error(transport, error);
                        sink.done();
                        return true;
                    } catch (const ClientDisconnected&) {
                        lifecycle->response_failure(
                            make_client_disconnected_failure(RequestFailurePhase::Transport));
                        return false;
                    } catch (const ResponseRenderFailure& exception) {
                        lifecycle->response_failure(make_internal_request_failure(
                            RequestFailurePhase::ResponseRender, exception.what()));
                        return false;
                    }
                };
                try {
                    endpoint->write_start(transport);
                } catch (const ClientDisconnected&) {
                    lifecycle->failure(
                        make_client_disconnected_failure(RequestFailurePhase::Transport));
                    return false;
                } catch (const ResponseRenderFailure& exception) {
                    lifecycle->failure(make_internal_request_failure(
                        RequestFailurePhase::ResponseRender, exception.what()));
                    return send_error(endpoint->internal_error(exception));
                }

                GenerationOutcome outcome;
                try {
                    StreamSink output;
                    endpoint->attach(output, transport);
                    output.is_cancelled = [&] { return transport.poll(); };

                    outcome = service_->run(stream->prepared, &output);
                } catch (const ClientDisconnected&) {
                    lifecycle->failure(
                        make_client_disconnected_failure(RequestFailurePhase::Transport));
                    return false;
                } catch (const ResponseRenderFailure& exception) {
                    lifecycle->failure(make_internal_request_failure(
                        RequestFailurePhase::ResponseRender, exception.what()));
                    return send_error(endpoint->internal_error(exception));
                } catch (const ApiException& exception) {
                    const ApiError error = endpoint->api_error(exception.error());
                    lifecycle->failure(make_generation_request_failure(error));
                    return send_error(error);
                } catch (const std::exception& exception) {
                    lifecycle->failure(make_internal_request_failure(
                        RequestFailurePhase::Generation, exception.what()));
                    return send_error(endpoint->internal_error(exception));
                }

                lifecycle->done(outcome);
                if (outcome.finish_reason == ninfer::FinishReason::Cancelled &&
                    !endpoint->renders_cancelled()) {
                    // The client closed the stream (SseTransport::poll): no closing events.
                    lifecycle->response_failure(
                        make_client_disconnected_failure(RequestFailurePhase::Transport));
                    return false;
                }
                std::vector<std::string> closing;
                std::vector<std::string> terminal;
                std::optional<ApiError> error =
                    after_generation(RequestFailurePhase::ResponseRender,
                                     [&] { closing = endpoint->finish(outcome); });
                if (!error) {
                    error = after_generation(RequestFailurePhase::ResponseStore,
                                             [&] { endpoint->store(stream->prepared); });
                }
                if (!error) {
                    error = after_generation(RequestFailurePhase::ResponseRender,
                                             [&] { terminal = endpoint->terminal(); });
                }
                if (error) { return send_error(*error); }
                try {
                    transport.write(closing);
                    transport.write(terminal);
                    sink.done();
                    return true;
                } catch (const ClientDisconnected&) {
                    lifecycle->response_failure(
                        make_client_disconnected_failure(RequestFailurePhase::Transport));
                    return false;
                }
            },
            [stream, lifecycle](bool successful) {
                stream->cancelled.store(true, std::memory_order_release);
                if (!successful || !stream->started.load(std::memory_order_acquire)) {
                    lifecycle->failure(
                        make_client_disconnected_failure(RequestFailurePhase::Transport));
                }
            });
    } catch (const std::exception& exception) {
        lifecycle->failure(
            make_internal_request_failure(RequestFailurePhase::ResponseRender, exception.what()));
        endpoint->write_error(res, endpoint->internal_error(exception));
    }
}

void HttpServer::record_request_start(const RequestLogContext& context) {
    request_jsonl_.write_request_start(context);
    operational_log_.request_start(context);
    live_stats_.request_started(context);
}

void HttpServer::record_request_rejected(const RequestRejectionLogContext& context) {
    request_jsonl_.write_request_rejected(context);
    operational_log_.request_rejected(context);
    live_stats_.request_rejected(context);
}

void HttpServer::record_request_done(const RequestLogContext& context,
                                     const GenerationOutcome& outcome) {
    request_jsonl_.write_request_done(context, outcome);
    operational_log_.request_done(context, outcome);
    live_stats_.request_finished(context, outcome);
}

void HttpServer::record_request_failure(const RequestLogContext& context,
                                        const RequestFailure& failure) {
    request_jsonl_.write_request_error(context, failure.machine_message);
    operational_log_.request_failure(context, failure);
    live_stats_.request_failed(context, failure);
    // An internal generation failure that left the Engine unavailable is the Engine-wide failure
    // (the worker threw and failed every request): its text is the Engine's own diagnostic, the
    // reason the server stops, so the first request it failed logs it once.
    if (failure.phase == RequestFailurePhase::Generation &&
        failure.classification == RequestFailureClass::Internal && service_ != nullptr &&
        !service_->is_available() && !engine_failure_cause_logged_.exchange(true)) {
        operational_log_.engine_failure_cause(context.id, failure.machine_message);
    }
}

void HttpServer::record_response_failure(std::uint64_t request_id, const RequestFailure& failure) {
    operational_log_.response_failure(request_id, failure);
}

void HttpServer::record_throughput(const ThroughputReport& report) {
    request_jsonl_.write_throughput(report);
    operational_log_.throughput(report);
}

void HttpServer::run_stats_reporter() {
    using Clock                     = std::chrono::steady_clock;
    std::uint64_t generation        = service_->engine_generation();
    ninfer::RuntimeStats previous   = service_->runtime_stats();
    Clock::time_point previous_time = Clock::now();
    // The first sample only sets the energy baseline; NVML reads stay on this thread.
    if (gpu_telemetry_ != nullptr) { (void)gpu_telemetry_->sample(); }
    const auto interval             = std::chrono::milliseconds(options_.log_stats_interval_ms);
    Clock::time_point next_deadline = previous_time + interval;

    for (;;) {
        {
            std::unique_lock lock(stats_mutex_);
            if (stats_cv_.wait_until(lock, next_deadline, [this] { return stats_stopping_; })) {
                break;
            }
        }

        const std::uint64_t before   = service_->engine_generation();
        ninfer::RuntimeStats current = service_->runtime_stats();
        const std::uint64_t after    = service_->engine_generation();
        if (before != generation || after != before) {
            // The Engine was unloaded or loaded (--unload-endpoints): its counters restarted, so
            // this interval starts a new baseline instead of a difference across two Engines.
            generation = after;
            previous   = current;
        }
        const Clock::time_point now = Clock::now();
        ThroughputReport report     = make_throughput_report(
            previous, current, std::chrono::duration<double>(now - previous_time).count());
        // Sampled every interval, written or not, so energy always covers exactly one interval.
        if (gpu_telemetry_ != nullptr) { report.gpus = gpu_telemetry_->sample(); }
        if (report_has_activity(report)) { record_throughput(report); }
        previous      = current;
        previous_time = now;
        next_deadline += interval;
        const Clock::time_point after_write = Clock::now();
        if (next_deadline <= after_write) { next_deadline = after_write + interval; }
    }

    if (service_->engine_generation() != generation) { return; } // no tail across two Engines
    const ninfer::RuntimeStats current = service_->runtime_stats();
    const Clock::time_point now        = Clock::now();
    ThroughputReport tail              = make_throughput_report(
        previous, current, std::chrono::duration<double>(now - previous_time).count());
    if (gpu_telemetry_ != nullptr) { tail.gpus = gpu_telemetry_->sample(); }
    // The exact partial interval remains useful to measurement consumers. Pretty throughput is a
    // fixed-cadence operational record and deliberately has no irregular shutdown tail.
    if (report_has_activity(tail)) { request_jsonl_.write_throughput(tail); }
}

void HttpServer::stop_stats_reporter() {
    if (!stats_thread_.joinable()) { return; }
    {
        std::lock_guard lock(stats_mutex_);
        stats_stopping_ = true;
    }
    stats_cv_.notify_one();
    stats_thread_.join();
}

void HttpServer::register_routes() {
    server_.set_error_handler([this](const httplib::Request& request, httplib::Response& response) {
        // httplib's own errors (no route, body over the limit, a malformed request) come here with
        // no body; the handlers' error answers already have theirs and were logged where written.
        const bool unrendered = response.body.empty();
        const auto handled    = handle_unrendered_http_error(options_, request, response);
        if (unrendered) {
            ApiError error;
            error.status = response.status;
            error.code   = response.status == 413   ? "request_too_large"
                           : response.status == 404 ? "not_found"
                                                    : "";
            log_error_answer(request, response, error);
        }
        return handled;
    });
    if (options_.enable_cors) {
        server_.set_default_headers(
            {{"Access-Control-Allow-Origin", "*"},
             {"Access-Control-Expose-Headers", "x-request-id, request-id"},
             {"Access-Control-Allow-Headers",
              "Authorization, Content-Type, X-API-Key, X-Ninfer-Client, anthropic-version, "
              "anthropic-beta, anthropic-user-profile-id"},
             {"Access-Control-Allow-Methods", "GET, POST, DELETE, OPTIONS"}});
        // CORS preflight: browsers send OPTIONS with no credentials before the real
        // request; answer it without auth so the actual GET/POST can carry the key.
        server_.Options(R"(.*)",
                        [](const httplib::Request&, httplib::Response& res) { res.status = 204; });
    }

    // Local-only guard: active when we listen on a loopback address and the operator has not
    // opted into browser access with --cors. It blocks the two ways a web page in a victim's
    // browser can reach this server — a cross-site request (foreign Origin) and DNS rebinding
    // (foreign Host) — before auth or body parsing. Non-browser clients send neither and are
    // unaffected; to allow browsers, bind a non-loopback address or pass --cors.
    const bool local_only_guard = host_header_is_local(options_.host) && !options_.enable_cors;
    server_.set_pre_routing_handler(
        [this, local_only_guard](const httplib::Request& req, httplib::Response& res) {
            ensure_openai_request_id(req, res);
            if (local_only_guard && !(host_header_is_local(req.get_header_value("Host")) &&
                                      origin_header_is_local(req.get_header_value("Origin")))) {
                ApiError error;
                error.status  = 403;
                error.type    = "invalid_request_error";
                error.code    = "forbidden";
                error.message = "refused a cross-origin or non-local request; bind a non-loopback "
                                "address or pass --cors to allow browser clients";
                write_route_error(req, res, error);
                log_error_answer(req, res, error);
                return httplib::Server::HandlerResponse::Handled;
            }
            if (options_.api_key.empty() || req.path == "/health" || req.method == "OPTIONS") {
                return httplib::Server::HandlerResponse::Unhandled;
            }
            // Accept both the OpenAI-style bearer token and the Anthropic-style
            // x-api-key header so OpenAI clients and Claude Code (ANTHROPIC_API_KEY
            // -> x-api-key, ANTHROPIC_AUTH_TOKEN -> Authorization: Bearer) both work.
            const bool bearer_ok =
                matches_bearer_credential(req.get_header_value("Authorization"), options_.api_key);
            const bool x_api_key_ok =
                api_key_equal(req.get_header_value("x-api-key"), options_.api_key);
            if (!bearer_ok && !x_api_key_ok) {
                ApiError error;
                error.status  = 401;
                error.type    = "invalid_request_error";
                error.code    = "invalid_api_key";
                error.message = "missing or invalid API key";
                write_route_error(req, res, error);
                log_error_answer(req, res, error);
                return httplib::Server::HandlerResponse::Handled;
            }
            return httplib::Server::HandlerResponse::Unhandled;
        });

    server_.set_exception_handler([this](const httplib::Request& req, httplib::Response& res,
                                         std::exception_ptr ep) {
        ensure_openai_request_id(req, res);
        try {
            std::rethrow_exception(ep);
        } catch (const ApiException& e) {
            // Every error answer gets a log line, client errors included (a field the server
            // does not accept, an unknown model), so an integration is diagnosed from the log.
            operational_log_.http_failure(
                endpoint_name(req.path), make_request_failure(RequestFailurePhase::Http, e.error()),
                response_request_id(res));
            write_route_error(req, res, e.error());
        } catch (const std::exception& e) {
            operational_log_.http_failure(
                endpoint_name(req.path),
                make_internal_request_failure(RequestFailurePhase::Http, e.what()),
                response_request_id(res));
            write_route_error(req, res, internal_error(e.what()));
        } catch (...) {
            operational_log_.http_failure(
                endpoint_name(req.path),
                make_internal_request_failure(RequestFailurePhase::Http, "unknown error"),
                response_request_id(res));
            write_route_error(req, res, internal_error("unknown error"));
        }
    });

    server_.Get("/health", [this](const httplib::Request&, httplib::Response& res) {
        const bool available = service_ != nullptr && service_->is_available();
        res.status           = available ? 200 : 503;
        nlohmann::json body{{"status", available ? "ok" : "unavailable"}};
        // --unload-endpoints / --idle-unload-seconds: an unloaded Engine is a healthy server; the
        // state says whether the next request loads it first.
        if (service_ != nullptr &&
            (options_.unload_endpoints || options_.idle_unload_seconds != 0)) {
            body["engine"] = engine_state_name(service_->engine_state());
        }
        res.set_content(body.dump(), "application/json");
    });
    if (options_.unload_endpoints) {
        const auto transition = [this](httplib::Response& res, const EngineTransition& done) {
            nlohmann::json body{{"engine", engine_state_name(service_->engine_state())}};
            switch (done.result) {
            case EngineTransition::Result::Done:
                res.status      = 200;
                body["seconds"] = done.seconds;
                break;
            case EngineTransition::Result::Already:
                res.status = 200;
                break;
            case EngineTransition::Result::Busy:
            case EngineTransition::Result::InsufficientMemory:
            case EngineTransition::Result::Failed: {
                ApiError error;
                error.status = done.result == EngineTransition::Result::Busy                 ? 409
                               : done.result == EngineTransition::Result::InsufficientMemory ? 503
                                                                                             : 500;
                error.type = done.result == EngineTransition::Result::Busy ? "invalid_request_error"
                                                                           : "server_error";
                error.code = done.result == EngineTransition::Result::Busy ? "engine_busy"
                             : done.result == EngineTransition::Result::InsufficientMemory
                                 ? "insufficient_device_memory"
                                 : "engine_load_failed";
                error.message = done.message;
                throw ApiException(std::move(error));
            }
            }
            res.set_content(body.dump(), "application/json");
        };
        server_.Post("/unload",
                     [this, transition](const httplib::Request&, httplib::Response& res) {
                         transition(res, service_->unload("POST /unload"));
                     });
        server_.Post("/load", [this, transition](const httplib::Request&, httplib::Response& res) {
            transition(res, service_->load("POST /load"));
        });
    }
    if (options_.metrics) {
        server_.Get("/metrics", [this](const httplib::Request&, httplib::Response& res) {
            res.set_header("Cache-Control", "no-store");
            res.set_content(
                render_prometheus(service_->engine_metrics(), live_stats_.server_metrics()),
                "text/plain; version=0.0.4; charset=utf-8");
        });
    }
    server_.Get("/stats", [this](const httplib::Request& req, httplib::Response& res) {
        handle_stats(req, res);
    });
    server_.Get("/v1/models", [this](const httplib::Request& req, httplib::Response& res) {
        handle_models(req, res);
    });
    server_.Get(R"(/v1/models/(.+))", [this](const httplib::Request& req, httplib::Response& res) {
        handle_model(req, res);
    });
    server_.Post("/v1/chat/completions",
                 [this](const httplib::Request& req, httplib::Response& res) {
                     handle_chat_completions(req, res);
                 });
    server_.Post("/v1/responses", [this](const httplib::Request& req, httplib::Response& res) {
        handle_responses(req, res);
    });
    server_.Post("/v1/responses/input_tokens",
                 [this](const httplib::Request& req, httplib::Response& res) {
                     handle_response_input_tokens(req, res);
                 });
    server_.Post("/v1/responses/compact",
                 [this](const httplib::Request& req, httplib::Response& res) {
                     handle_response_compact(req, res);
                 });
    server_.Post(R"(/v1/responses/([^/]+)/cancel)",
                 [this](const httplib::Request& req, httplib::Response& res) {
                     handle_response_cancel(req, res);
                 });
    server_.Get(R"(/v1/responses/([^/]+)/input_items)",
                [this](const httplib::Request& req, httplib::Response& res) {
                    handle_response_input_items(req, res);
                });
    server_.Get(R"(/v1/responses/([^/]+))",
                [this](const httplib::Request& req, httplib::Response& res) {
                    handle_response_get(req, res);
                });
    server_.Delete(R"(/v1/responses/([^/]+))",
                   [this](const httplib::Request& req, httplib::Response& res) {
                       handle_response_delete(req, res);
                   });
    server_.Post("/v1/messages/count_tokens",
                 [this](const httplib::Request& req, httplib::Response& res) {
                     handle_count_tokens(req, res);
                 });
    server_.Post("/v1/messages", [this](const httplib::Request& req, httplib::Response& res) {
        handle_messages(req, res);
    });
}

void HttpServer::log_error_answer(const httplib::Request& req, const httplib::Response& res,
                                  const ApiError& error, std::string_view request_id) const {
    operational_log_.http_failure(
        endpoint_name(req.path), make_request_failure(RequestFailurePhase::Http, error),
        request_id.empty() ? response_request_id(res) : std::string(request_id));
}

void HttpServer::reply_openai_error(const httplib::Request& req, httplib::Response& res,
                                    const ApiError& error) const {
    log_error_answer(req, res, error);
    write_openai_error(res, error);
}

void HttpServer::reply_anthropic_error(const httplib::Request& req, httplib::Response& res,
                                       const ApiError& error, const std::string& request_id) const {
    log_error_answer(req, res, error, request_id);
    write_anthropic_error(res, error, request_id);
}

void HttpServer::handle_stats(const httplib::Request& req, httplib::Response& res) const {
    std::optional<std::uint64_t> since;
    if (req.has_param("since")) {
        const std::string value = req.get_param_value("since");
        std::uint64_t parsed    = 0;
        const auto [end, error] =
            std::from_chars(value.data(), value.data() + value.size(), parsed);
        if (error != std::errc{} || end != value.data() + value.size()) {
            ApiError api_error;
            api_error.status  = 400;
            api_error.type    = "invalid_request_error";
            api_error.code    = "invalid_parameter";
            api_error.param   = "since";
            api_error.message = "since must be a non-negative integer";
            reply_openai_error(req, res, api_error);
            return;
        }
        since = parsed;
    }
    res.set_header("Cache-Control", "no-store");
    res.set_content(
        live_stats_.render(LiveStats::SteadyClock::now(), LiveStats::SystemClock::now(), since)
            .dump(),
        "application/json");
}

void HttpServer::handle_models(const httplib::Request&, httplib::Response& res) const {
    res.set_content(make_models_list(public_model_id_, unix_time_now(), options_.max_context),
                    "application/json");
}

void HttpServer::handle_model(const httplib::Request& req, httplib::Response& res) const {
    const std::string id = req.matches.size() > 1 ? req.matches[1].str() : std::string();
    if (id != public_model_id_) {
        ApiError error;
        error.status  = 404;
        error.type    = "invalid_request_error";
        error.code    = "model_not_found";
        error.message = "model '" + id + "' not found";
        reply_openai_error(req, res, error);
        return;
    }
    res.set_content(make_model_object(public_model_id_, unix_time_now(), options_.max_context),
                    "application/json");
}

bool HttpServer::bind() { return server_.bind_to_port(options_.host, options_.port); }

void HttpServer::attach(GenerationService& service) {
    if (service_ != nullptr) {
        throw std::logic_error("HTTP generation service is already attached");
    }
    const ninfer::LoadSummary load = service.load_summary();
    public_model_id_               = resolve_public_model_id(options_, load.model_name);
    // Before listen(): no request reads the limits yet.
    request_limits_.default_max_tokens =
        resolve_default_max_tokens(options_, service.engine_options().max_context);
    options_.default_max_tokens = request_limits_.default_max_tokens;
    service_                    = &service;
    service.set_transition_log(
        [this](const std::string& line) { operational_log_.engine_transition(line); });
    const ninfer::EngineOptions& engine = service.engine_options();
    std::vector<GpuTelemetryDevice> identities;
    for (const int device :
         engine.devices.empty() ? std::vector<int>{engine.device} : engine.devices) {
        identities.push_back(GpuTelemetryDevice{
            .device = device, .uuid = query_server_log_environment(device).gpu_uuid});
    }
    if (request_jsonl_.enabled() && options_.log_stats_interval_ms != 0) {
        gpu_telemetry_ = std::make_unique<GpuTelemetry>(identities);
    }
    const ninfer::MemorySummary memory = service.memory_summary();
    request_jsonl_.write_server_start(options_, engine, service.sampling_defaults(),
                                      public_model_id_, load, memory);

    // GET /stats: its own NVML handle (GpuTelemetry::sample keeps a per-caller energy baseline),
    // sampled by the live statistics thread.
    live_gpu_telemetry_ = std::make_unique<GpuTelemetry>(std::move(identities));
    LiveServerInfo info{
        .model                  = public_model_id_,
        .max_concurrency        = engine.max_concurrency,
        .max_context            = engine.max_context,
        .kv_capacity_tokens     = memory.kv_capacity,
        .kv_capacity_pages      = memory.kv_capacity_page_groups,
        .host_kv_capacity_bytes = memory.host_kv_capacity_bytes,
        .tensor_parallel        = static_cast<std::uint32_t>(engine.tp),
    };
    if (engine.speculative.backend != ninfer::SpeculativeBackend::None) {
        info.speculative_backend = product::speculative_backend_name(engine.speculative.backend);
        info.draft_tokens        = engine.speculative.draft_tokens;
    }
    LiveGpuSource gpus;
    if (live_gpu_telemetry_->available()) {
        gpus.names  = live_gpu_telemetry_->names();
        gpus.sample = [telemetry = live_gpu_telemetry_.get()] { return telemetry->sample(); };
    }
    live_host_telemetry_ = std::make_unique<HostTelemetry>();
    live_stats_.configure(
        std::move(info),
        [&service]() -> std::optional<LiveEngineReading> {
            // The Engine's published snapshot: a lock of its own, never the worker's. The
            // generation is read on both sides of the counters, so an unload and load between
            // the two reads cannot pair the old generation with the new Engine's counters.
            for (int attempt = 0; attempt < 3; ++attempt) {
                LiveEngineReading reading;
                reading.generation   = service.engine_generation();
                reading.stats        = service.runtime_stats();
                reading.engine_state = engine_state_name(service.engine_state());
                if (service.engine_generation() == reading.generation) { return reading; }
            }
            return std::nullopt;
        },
        std::move(gpus), [telemetry = live_host_telemetry_.get()] { return telemetry->sample(); });
}

// ENGINE WATCH. After an Engine-wide failure (an error thrown by the worker, e.g. a timed-out
// tensor-parallel exchange; a failed CUDA call aborts the process instead) the Engine fails every
// queued request and rejects every new one, but never recovers: the
// process would stay up as a dead endpoint, and a supervisor that only probes /health while the
// model loads (llama-swap `checkEndpoint`) keeps routing to it. The watch polls availability while
// listen() runs and stops the accept loop the first time it is gone, so main() can exit non-zero
// and let the supervisor reload the model.
void HttpServer::run_engine_watch() {
    constexpr auto kInterval = std::chrono::milliseconds(250);
    for (;;) {
        {
            std::unique_lock lock(watch_mutex_);
            if (watch_cv_.wait_for(lock, kInterval, [this] { return watch_stopping_; })) { return; }
        }
        if (!service_->is_available()) {
            engine_failed_.store(true);
            operational_log_.engine_failure();
            server_.stop();
            return;
        }
    }
}

void HttpServer::stop_engine_watch() {
    if (!watch_thread_.joinable()) { return; }
    {
        std::lock_guard lock(watch_mutex_);
        watch_stopping_ = true;
    }
    watch_cv_.notify_one();
    watch_thread_.join();
}

bool HttpServer::listen() {
    if (service_ == nullptr) { throw std::logic_error("HTTP generation service is not attached"); }
    if (public_model_id_.empty()) {
        throw std::logic_error("HTTP public model id is not resolved");
    }
    if (options_.log_stats_interval_ms != 0) {
        stats_stopping_ = false;
        stats_thread_   = std::thread([this] { run_stats_reporter(); });
    }
    watch_stopping_ = false;
    watch_thread_   = std::thread([this] { run_engine_watch(); });
    live_stats_.start();
    try {
        const bool result = server_.listen_after_bind();
        live_stats_.stop();
        stop_engine_watch();
        stop_stats_reporter();
        return result;
    } catch (...) {
        live_stats_.stop();
        stop_engine_watch();
        stop_stats_reporter();
        throw;
    }
}

void HttpServer::stop() { server_.stop(); }

} // namespace ninfer::serve
