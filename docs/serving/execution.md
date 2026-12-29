# Execution behavior

The server owns one resident Engine with a startup-fixed capacity of `1..8` active generation
requests. At each decode boundary, every decode-ready request is compacted into one batch and
processed by one model traversal and, when graphs are enabled, one exact-batch CUDA Graph replay. A
request joins that batch only after its single-request prefill finishes; when it completes or is
cancelled, the next boundary rebuilds the batch without an empty row.

`--max-pending-requests` bounds the requests waiting behind the active set. The total generation
request lifetime capacity is `max_concurrency + max_pending_requests`, including requests still in
CPU/media preparation and completed model results whose response has not yet been released. A full
capacity returns HTTP 429 with code `server_overloaded`. The absolute
`--pending-timeout-ms` deadline starts before preparation, covers media acquisition and Engine FIFO
waiting, and returns HTTP 503 with code `request_queue_timeout` if admission does not occur in time.
The 10-minute default covers a queue of long prompts, which are prefilled one at a time (a
120k-token Flash-Next prompt takes about 31 s on two 16 GB GPUs), and a request waiting behind
a long answer at `--max-concurrency 1`; it is also the default timeout of the OpenAI and Anthropic
SDKs, so the server does not give up before a client using them. Lower it for clients that
should fail fast.
There is no admission ETA or unbounded overflow queue.

The HTTP server starts `max_concurrency + 1` connection workers. It adds workers on demand up
to `max_concurrency + max_pending_requests + 1` because queued requests can hold connections.
Extra workers retire after three idle seconds. The extra connection beyond generation capacity
can serve a health check or reject an excess request. It is shared by all routes.

Input memory is bounded by the outstanding-request count and the per-request
`--max-request-mib` limit. Input nesting is bounded by `--max-request-json-depth` (default 1000):
the body, and the JSON that tool-call `arguments` carry as strings, are scanned before any parser
sees them, because the prompt path (chat-template rendering in particular) walks client JSON
recursively; about 12 000 levels would exhaust an 8 MiB thread stack and stop the server. A deeper
request fails alone with HTTP 400 `request_json_too_deep`, on every endpoint that takes a JSON body. Media requests additionally share one preparation permit, so a waiting
media request retains the same cancellation and timeout deadline. Model output is bounded by the
same finite request count and each request's effective output-token limit; output callbacks and
network serialization run outside the GPU executor and do not delay formation of the next batch.

`--max-context` is each sequence's logical ceiling. `--kv-capacity` fixes the shared Main Text KV
pool used by active requests and retained prefixes. `auto` accounts for the complete enabled runtime
and leaves 1 GiB of sizing headroom (`--vram-headroom-mib` changes that margin, never below what the
startup takes beyond its plan, 24 MiB on a Qwen model, which an explicit capacity leaves free too); omitting the option
makes it follow `--max-context`. An explicit capacity that does not fit stops the start; on the dense and
all-resident models the error names what fits: the largest `--kv-capacity`, or a smaller `--max-concurrency` or
`--max-context`. Capacity
resolves once at startup. The startup line `capacity | KV T tokens shared by the requests, … | pages R of M
(max-concurrency x max-context) | … | prefill chunk C` reports it: R pages hold the T tokens of every request together,
M is the most `--kv-capacity` can reserve, and C is the prefill chunk the Engine planned with, `C (auto)` when
`--prefill-chunk auto` chose it (the widest that fits the KV capacity asked for). Without `--kv-capacity`, requests
run together only while their KV fits in `--max-context` tokens; the pages of a prompt prefix they share count once.

Admission reserves the prompt plus a lease of `--kv-lease-window` output tokens (default 4096),
which grows at decode-round boundaries as the answer grows (see [Start the server](start.md));
`--kv-lease-window 0` reserves the full prompt-plus-effective-output page entitlement through request
completion, as earlier releases did. Admission also leaves free the next lease growth of every running
request (one window, up to its output ceiling) and admits nothing while a running answer's lease cannot grow
for lack of pages: under KV pressure a new request waits in the queue instead of taking the pages the running
answers grow into. A request remains queued until a legal resource plan can satisfy its reservation together
with that growth. Until an admitted request's KV is in place, the running leases grow no further than that
growth, so the pages its admission counted on stay its own.

Admission prices a request against the pages free at that moment, but its KV is put in place over
several decode boundaries when it needs copies (retained KV moved to or restored from the Host tier,
a partial page copied), and in between the running requests keep extending their leases within the
growth admission left them. If the pages (or state slots) the request was admitted with are nevertheless
gone when it reserves them, the request goes back to the queue in its arrival place with its prompt, before its
first token, and is admitted again once a running request has left: the client sees a longer wait
(a stream's start, such as Anthropic `message_start` or the first Chat `prompt_progress`, goes out only
once the request's KV is in place, so it reports the reuse of the admission that runs), the other requests, the queue and the
retained context are not affected, and the throughput log counts it (`kv_cache_requeued_requests`). It
goes back at most twice, and only while other requests run (with none running the shortage is not theirs
and would repeat). A request with images or video cannot go back (its media were already handed to the
model); it, a request refused with nothing running, and one refused a third time fail alone with HTTP
429, type `rate_limit_error`, code `kv_cache_full` (Anthropic Messages: 529 `overloaded_error`), and can
be sent again. A streaming request has already received HTTP 200 (and,
depending on the protocol, its first events) at that point: the error arrives as the stream's error event (`data: {"error": …}`
for Chat Completions, `response.failed` for Responses, `event: error` for Messages) and the stream
ends without `[DONE]`, so a client that retries on HTTP status only does not retry it. The same
shortage during a prompt capture (a checkpoint of the prompt, such as a shared prefix) skips that
capture: the request continues with the same tokens, without that cache entry. `--kv-lease-window 0`
avoids the shortage (no lease grows) at the cost of reserving every request's full `max_tokens`.

Each reusable checkpoint contains KV and complete continuation state. At admission, capture, and
finish boundaries, resource pressure may keep it on Device, move its StateImage and/or KV replicas
to pinned Host memory, or evict it. The planner compares incoming-request work with the later
recovery cost imposed on retained checkpoints. Active requests retain their state and completion
reservations, and placement choices preserve model semantics. The full policy and invariants are
defined in [Resource scheduling and context cache](../maintainer/resource-scheduling-and-context-cache.md).

Compatible prefixes are reused for both text and multimodal histories unless the server starts with
`--no-prefix-reuse`. A multimodal hit additionally requires matching token types, three-axis MRoPE
positions, encoded-media digest, grid, and consumer spans. Media wholly inside a matched prefix
skips Vision execution, while new suffix media is encoded normally. The pretty completion record
shows `cache N (P%, path)` using readable path labels; JSONL retains the exact
`prefix_cache_hit_tokens` and `prefix_reuse_path` fields; a prompt loaded from the disk tier counts in
`prefix_cache_hit_tokens` (path `root`) and, on its own, in `disk_resumed_tokens`. Machine paths are `root`,
`private_endpoint`, `private_turn_closure`, `private_response_replay`, `private_long_anchor`, and
`shared_stable_prefix`. Reuse validation covers KV, recurrent state, hidden state, selected-backend
state, and the exact prompt frontier. With stable `preserve_thinking=true`, the auxiliary checkpoint
rolls to the message frontier immediately before the current response's deterministic generation
prologue. A normalized response, compact-summary instruction, or replacement user suffix therefore
replays the small generation prologue and only the changed suffix while retaining the complete
stable conversation prefix. Stable `false` places the turn-closure checkpoint before the first
assistant opener in the open turn, so closing that turn can recompute its opener and omit its
reasoning without discarding the preceding conversation.

`preserve_thinking` selects the capture frontier for newly created checkpoints. Existing exact
checkpoints remain reusable across a mode change. If the desired boundary is behind the selected
reuse frontier and has no snapshot, the Engine keeps the valid hit and defers the new checkpoint. A
later request that diverges before every retained checkpoint starts from root. The JSONL completion
record exposes the restored checkpoint as `prefix_reuse_path`. Reasoning-effort changes participate
in rendered-token identity and exact-prefix selection.

An appended mid-conversation system message is an ordinary prompt suffix, so an unchanged prior
history remains eligible for `private_endpoint`. If the client modifies, removes, or moves a
historical system message, the token prefix genuinely differs and a miss/reset is correct.

Speculative backends preserve protocol output shapes, stop behavior, and usage accounting. If a stop
truncates a multi-token MTP or DFlash2 round, the Engine commits the exact accepted target prefix so
a following compatible turn can reuse it. Output-limit and context-capacity finishes map to
`length`/ `max_tokens`; ordinary model or string stops map to `stop`/ `end_turn`.

Function tools are rendered into the model prompt and generated calls are parsed into protocol
responses. NInfer does not execute tools and does not constrain tool calls to their JSON Schema;
[structured output](structured-output.md) constrains the response content only.

Prompt-token usage includes chat-template and expanded media tokens. Generated-token usage comes
from accepted output token IDs, including a stop token whose decoded text may be withheld.
