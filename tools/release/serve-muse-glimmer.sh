#!/usr/bin/env bash
# Muse Glimmer 1.5 launcher for the release tarball: serve-muse-glimmer.sh <artifact.ninfer> [ninfer-serve flags...]
# The capy-flash serving profile, `ninfer-serve --profile muse-glimmer` (two 16 GB sm_120 boards in tensor parallel, no
# P2P; the model does not fit one): BF16 KV, one request at a time, the token embedding in pinned host memory,
# and with the artifact's DFlash2 drafter (the published artifact carries it) a round of drafts or an ordinary step,
# chosen for every step (--spec auto); a round drafts 7 or 15 tokens and verifies as many as pay (--adaptive-draft 15).
# Environment overrides:
#   NINFER_HOST (127.0.0.1)  NINFER_PORT (8080)  NINFER_DEVICES (0,1: two ids)  NINFER_MAX_CONTEXT (the profile's)
#   NINFER_MODEL_ID (muse-glimmer-1.5: the `model` name requests must use)
# Extra flags are appended and win over the profile: `--spec off` decodes without the drafter, `--spec dflash2` drafts
# at every step, `--draft-tokens N` (1..7; 1..15 with `--spec dflash2`) changes the drafts per round,
# `--vision --vision-device 1` reads images with an artifact that carries the image tower
# (tools/capy_flash/add_vision.py). Run it under a supervisor that restarts on a non-zero exit: ninfer-serve exits
# with status 2 once the Engine fails (docs/serving/endpoints.md).
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
[ $# -ge 1 ] || { echo "usage: $0 <artifact.ninfer> [ninfer-serve flags...]" >&2; exit 2; }
artifact=$1; shift
devices=${NINFER_DEVICES:-0,1}
case $devices in
  *,*) ;;
  *) echo "$0: Muse Glimmer 1.5 needs two 16 GB GPUs (NINFER_DEVICES=0,1); got NINFER_DEVICES=$devices" >&2; exit 2 ;;
esac
context=()
[ -n "${NINFER_MAX_CONTEXT:-}" ] && context=(--max-context "$NINFER_MAX_CONTEXT")
export LD_LIBRARY_PATH="$here/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
exec "$here/bin/ninfer-serve" "$artifact" --profile muse-glimmer \
  --host "${NINFER_HOST:-127.0.0.1}" --port "${NINFER_PORT:-8080}" \
  --devices "$devices" --model-id "${NINFER_MODEL_ID:-muse-glimmer-1.5}" \
  "${context[@]}" "$@"
