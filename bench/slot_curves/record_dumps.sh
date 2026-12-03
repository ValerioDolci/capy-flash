#!/bin/bash
# Records one routing dump per workload part: a fresh server per part, greedy, one request at a time.
#
#   bench/slot_curves/record_dumps.sh NINFER_SERVE ARTIFACT OUT_DIR [PART...] [-- SERVER_FLAGS...]
#
# PART: replay agent en cs it math code (default: all seven). OUT_DIR gets PART.bin (the
# NINFER_QWEN4_ROUTING_DUMP records), PART.log (run.py's summary) and PART.server.log.
# SERVER_FLAGS replace the default flags below (the memory flags fit two 16 GB GPUs with the 64 GB edition).
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
repo=$(cd "$here/../.." && pwd)
serve=$1 artifact=$2 out=$3
shift 3
parts=()
while [[ $# -gt 0 && $1 != "--" ]]; do parts+=("$1"); shift; done
[[ ${1:-} == "--" ]] && shift
flags=("$@")
if [[ ${#flags[@]} -eq 0 ]]; then
  flags=(--profile flash-next --devices 0,1 --max-context 262144 --kv-ram-active --host-kv-mib 0
         --host-state-slots 0 --max-private-continuations 2 --max-concurrency 1)
fi
[[ ${#parts[@]} -eq 0 ]] && parts=(replay agent en cs it math code)
port=${PORT:-8098}
mkdir -p "$out"
pid=
# A failing part (set -e) must not leave its server holding the GPUs.
trap '[[ -n $pid ]] && kill "$pid" 2> /dev/null; true' EXIT
for part in "${parts[@]}"; do
  rm -f "$out/$part.bin"
  NINFER_QWEN4_ROUTING_DUMP="$out/$part.bin" "$serve" "$artifact" "${flags[@]}" --greedy \
    --host 127.0.0.1 --port "$port" --model-id capy-flash \
    --chat-template "$repo/tools/chat_templates/qwen3_8.jinja" > "$out/$part.server.log" 2>&1 &
  pid=$!
  until curl -sf -m 2 "http://127.0.0.1:$port/v1/models" > /dev/null; do
    kill -0 "$pid" 2> /dev/null || { echo "$part: the server exited"; tail -5 "$out/$part.server.log"; exit 1; }
    sleep 2
  done
  python3 "$here/run.py" "http://127.0.0.1:$port" "$part" | tee "$out/$part.log"
  kill "$pid"
  wait "$pid" || true
  pid=
  echo "$part: $(stat -c %s "$out/$part.bin") bytes"
done
