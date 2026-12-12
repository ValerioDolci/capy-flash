#!/usr/bin/env bash
# Qwen4-35B-A3B launcher for the release tarball: serve-qwen4-35b.sh <artifact.ninfer> [ninfer-serve flags...]
# The capy-flash serving profile, `ninfer-serve --profile 35b-a3b` (two 16 GB sm_120 boards, no P2P): every routed
# expert resident on the GPUs (each board the experts of its ID parity), no host copy of them once loaded; INT8 KV,
# MTP with 3 draft tokens (one per request in rounds of three or more requests, with --max-concurrency raised), one
# request at a time. Environment overrides:
#   NINFER_HOST (127.0.0.1)  NINFER_PORT (8080)  NINFER_DEVICES (0,1)  NINFER_MAX_CONTEXT (the profile's)
#   NINFER_MODEL_ID (qwen4-35b-a3b: the `model` name requests must use)
#   NINFER_CHAT_TEMPLATE: a chat template file instead of the one in the artifact.
# Extra flags are appended and win over the profile. Run it under a supervisor that restarts on a
# non-zero exit: ninfer-serve exits with status 2 once the Engine fails (docs/serving/endpoints.md).
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
[ $# -ge 1 ] || { echo "usage: $0 <artifact.ninfer> [ninfer-serve flags...]" >&2; exit 2; }
artifact=$1; shift
context=()
[ -n "${NINFER_MAX_CONTEXT:-}" ] && context=(--max-context "$NINFER_MAX_CONTEXT")
template=()
[ -n "${NINFER_CHAT_TEMPLATE:-}" ] && template=(--chat-template "$NINFER_CHAT_TEMPLATE")
export LD_LIBRARY_PATH="$here/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
exec "$here/bin/ninfer-serve" "$artifact" --profile 35b-a3b \
  --host "${NINFER_HOST:-127.0.0.1}" --port "${NINFER_PORT:-8080}" \
  --devices "${NINFER_DEVICES:-0,1}" --model-id "${NINFER_MODEL_ID:-qwen4-35b-a3b}" \
  "${context[@]}" "${template[@]}" "$@"
