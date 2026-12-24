#!/usr/bin/env bash
# NemoChonk Nano (Mistral 5 Nano) launcher for the release tarball: serve-nemochonk-nano.sh <artifact.ninfer> [ninfer-serve flags...]
# Two 16 GB sm_120 boards (no P2P), the MXFP4 routed experts in page-locked RAM with a VRAM cache of the hot ones and
# the CPU computing the others; 131,072-token context, MTP with one to three draft tokens per round, as many as pay
# (--adaptive-draft 3), over the draft token shortlist next to the artifact (<stem>.draft_shortlist.txt), one request
# at a time. Needs about 60 GiB of free RAM. Several requests at once: NINFER_MAX_CONCURRENCY=3 with --spec off
# --draft-tokens 0 (MTP verifies more columns per round there and serves less).
# The expert CPU threads follow the machine (logged at startup); --expert-cpu-threads N sets them (the app's tuning).
# One GPU (one id in NINFER_DEVICES): --tp 1 with a smaller RAM cache (1 GiB of host KV), for 64 GB of RAM, and one draft
# per round (more do not pay there). The 8 host states (27 MiB each) hold the turn checkpoints of the retained
# conversations: with fewer, a new conversation finds them all taken and its next turn reads its whole prompt again.
# Environment overrides:
#   NINFER_HOST (127.0.0.1)  NINFER_PORT (8080)  NINFER_DEVICES (0,1; one id = one GPU)  NINFER_MAX_CONTEXT (131072)
#   NINFER_MAX_CONCURRENCY (1)  NINFER_MODEL_ID (nemochonk-nano: the `model` name requests must use)
# Extra flags are appended and win over these (--spec or --draft-tokens also drop --adaptive-draft). Run it under a supervisor that restarts on a
# non-zero exit: ninfer-serve exits with status 2 once the Engine fails (docs/serving/endpoints.md).
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
[ $# -ge 1 ] || { echo "usage: $0 <artifact.ninfer> [ninfer-serve flags...]" >&2; exit 2; }
artifact=$1; shift
export LD_LIBRARY_PATH="$here/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
devices=${NINFER_DEVICES:-0,1}
if [ "${devices#*,}" = "$devices" ]; then
  placement=(--tp 1 --devices "$devices" --host-kv-mib 1024 --host-state-slots 8)
  drafts=()
else
  placement=(--tp 2 --devices "$devices" --host-kv-mib 4096 --host-state-slots 8)
  drafts=(--adaptive-draft 3)
fi
for flag in "$@"; do
  case $flag in --spec | --draft-tokens) drafts=() ;; esac
done
exec "$here/bin/ninfer-serve" "$artifact" "${placement[@]}" \
  --host "${NINFER_HOST:-127.0.0.1}" --port "${NINFER_PORT:-8080}" \
  --max-context "${NINFER_MAX_CONTEXT:-131072}" --max-concurrency "${NINFER_MAX_CONCURRENCY:-1}" \
  --spec mtp --draft-tokens 1 "${drafts[@]}" --embedding-host \
  --model-id "${NINFER_MODEL_ID:-nemochonk-nano}" "$@"
