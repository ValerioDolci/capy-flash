# OpenAI prompt caching

Chat Completions and Responses translate OpenAI cache hints into optional shared-prefix write
candidates:

- omitted `prompt_cache_options` creates a default implicit candidate at the latest representable
  content boundary;
- `mode:"implicit"` requests the same automatic candidate explicitly;
- `mode:"explicit"` disables that implicit write for the request;
- `prompt_cache_breakpoint:{"mode":"explicit"}` on supported content creates an explicit
  candidate.

Default and implicit requests also let the Engine add its own candidates at the end of the leading
system/developer messages and after the tool definitions, so a new conversation that starts with
the same instructions and tools reuses that prefix instead of prefilling it again. These candidates
take a free shared slot (`--max-shared-prefixes`); once more than one conversation has asked for the
same prefix, it can also take the place of a less valuable one. `mode:"explicit"` keeps only the
declared boundaries; `--no-prefix-reuse` turns every candidate off.

A candidate is a point where the prefill stops to take a checkpoint, so a request that resumes from
it runs the same prefill passes as one that does not. The end of the tool definitions and of each
leading system/developer message, and a breakpoint on a part before the last part of its message,
stay where they are: layered text marked before the question in the same user message is reused by
a request that changes only the question. Any other candidate, a breakpoint at the end of a message
included, moves to the first assistant turn after it, where every later turn of that conversation
passes. The same placement applies to Anthropic `cache_control`, see
[Anthropic Messages](anthropic-messages.md).

One request carries at most four distinct writes. An implicit target occupies one slot unless it
coincides with an explicit target; the remaining slots contain the latest explicit boundaries.
Earlier schema-valid historical breakpoints are accepted but are not new write candidates. Exact
reads of already-published prefixes do not require the request to repeat a marker.

These fields are optimization hints. A legal boundary that cannot be represented as an exact
rendered-token frontier is ignored without changing prompt content. `prompt_cache_key` is not an
Engine session key or prefix identity. Valid TTL/retention values are accepted, but NInfer does not
promise their wall-clock residency; physical retention follows the resource scheduler.
