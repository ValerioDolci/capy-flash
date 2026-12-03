# Slot-curve workload (Flash-Next)

The public workload behind `src/models/qwen3_5/qwen4_slot_curves.h`, the per-layer demand curves that
`layer_slot_profile` uses to divide the expert slot pool between the layers (#122). Anyone can record its
routing, rebuild the curves and compare them with the header.

## Parts

Seven parts, each sent one request at a time to a fresh server, greedy:

| part | requests | source |
|---|---|---|
| `replay` | 53 turns, 256 output tokens each | the agentic replay of `bench/capy_flash/sessions.json` |
| `agent` | one recorded coding-agent session | `requests/agent_session.json`, see below |
| `en` | 8 | English public-domain prose from Wikisource (Melville, Darwin, Austen, Conan Doyle, Madison, Thoreau, Smith, Shelley) |
| `cs` | 8 | Czech public-domain prose and verse from Wikisource (Němcová, Čapek, Neruda, Erben, Mácha, Jirásek, Masaryk) |
| `it` | 8 | Italian public-domain prose and verse from Wikisource (Manzoni, Collodi, Machiavelli, Dante, Verga, Leopardi, Beccaria, Galileo) |
| `math` | 24 | GSM8K test questions (every 50th; MIT licence, Copyright (c) 2021 OpenAI, notice in `requests/LICENSE-GSM8K`) |
| `code` | 8 | files of this repository at `v0.16.8`, with a task each (explain, review, test, port) |

Every prose request is a passage of up to 7,000 characters and a task in the passage's language
(analysis, summary, commentary). The text, math and code requests have reasoning on (`high`) and
`max_tokens` 2500. `make_requests.py` builds them. Each Wikisource page is fetched at a fixed revision, and
GSM8K at a fixed commit, so the files can be rebuilt and checked with `git diff`.

### The recorded agent session

`requests/agent_session.json` is a session of the `pi` coding agent (thinking `high`) with this model on a
clean clone of this repository at `v0.16.8`. The session started without the user's configuration: no
context files, skills, extensions or MCP. The task is in `agent_task.txt`. It covers how the expert slot
cache works, a walkthrough with file:line references, and a small Python simulator that the agent wrote and
ran. `record_session.py proxy` sat between the agent and the server and logged every request. `record_session.py build`
turned the log into the file, with the home directory renamed. Each turn sends the recorded history up to
that turn, so the context is the same on every machine. The model writes as many tokens as it wrote when
the session was recorded.

The system prompt and the tool descriptions in the file are pi's own: `@earendil-works/pi-coding-agent`
1.7.0 ([earendil-works/pi](https://github.com/earendil-works/pi)), MIT licence, Copyright (c) 2026
Earendil Inc.; the notice is in `requests/LICENSE-pi`.

## Recording the dumps

```
bench/slot_curves/record_dumps.sh build/apps/ninfer-serve <64 GB edition>.ninfer dumps/
```

The script starts the server once per part with `NINFER_QWEN4_ROUTING_DUMP=dumps/PART.bin`. It runs
`run.py URL PART` and stops the server. The default flags fit two 16 GB GPUs; others can follow `--`.

The routing depends on the output bits, and those depend on which experts are resident. So a dump recorded
on another pool size or machine differs slightly from the reference dumps. To regenerate the header byte
for byte, use the reference dumps. They are published with the workload, together with the commit and
flags they were recorded with:
[mici81/capy-flash-slot-curves](https://huggingface.co/datasets/mici81/capy-flash-slot-curves) (recorded on `v0.16.8`, 113 + 3 slots per layer; the dataset card lists the flags and the machine).

## From dumps to the header

```
cd dumps
# the two sessions: only their first prompt starts a conversation
for p in replay agent; do ../build/tests/ninfer_qwen4_slot_curves $p.bin --new-prompts first > $p.txt; done
# the prompt sets: every prompt starts one
for p in en cs it math code; do ../build/tests/ninfer_qwen4_slot_curves $p.bin > $p.txt; done
cd ..
T="dumps/replay.txt dumps/agent.txt dumps/en.txt dumps/cs.txt dumps/it.txt dumps/math.txt dumps/code.txt"
python3 tools/qwen4_slot_curves.py header $T | clang-format --assume-filename=x.h > src/models/qwen3_5/qwen4_slot_curves.h
python3 tools/qwen4_slot_curves.py eval $T
```

`ninfer_qwen4_slot_curves` replays a dump through `ExpertCachePolicy` with the engine's defaults
(`RoutedExpertOptions`, and the backend's boost after a prompt) at every slot count of its grid. `eval`
scores the curve allocation against the usage weights, per part and with each part held out. The header is formatted with the repository's clang-format (21.1.2, as in
`.pre-commit-config.yaml`), run from the repository root so that it finds `.clang-format`.
