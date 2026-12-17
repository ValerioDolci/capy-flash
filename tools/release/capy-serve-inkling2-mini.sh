#!/usr/bin/env bash
# Inkling 2 Mini launcher for the release tarball: capy-serve-inkling2-mini.sh <artifact> [server flags...]
# Two 16 GB sm_120 boards in tensor parallel (no P2P needed): one request at a time (more requests
# queue), 253,952-token context. Images need an artifact with its tower (tools/capy_flash/add_vision.py:
# README, Inkling 2 Mini) and --vision --vision-device 1 after it, which reserves less context (below).
# Environment overrides, as in the other launchers:
#   NINFER_HOST (127.0.0.1)  NINFER_PORT (8080)  NINFER_DEVICES (0,1)
#   NINFER_MAX_CONTEXT (253952; less with LoopCD and both drafters, or with --vision, below)
#   NINFER_PREFILL_CHUNK (4096: prompt tokens per prefill block, a multiple of 128)
#   NINFER_MODEL_ID (inkling-2-mini: the `model` name requests must use)
#   NINFER_DRAFTER (auto): auto uses both of the artifact's drafters, with the one that proposes, or
#   none, chosen every round (--spec auto --draft-tokens 3); 1 or mtp the DSpark drafter alone
#   (--spec mtp --draft-tokens 3); dflash2 the DFlash2 drafter alone (--spec dflash2 --draft-tokens 3);
#   0 no drafter
#   NINFER_LOOPCD=1 turns LoopCD on (--loopcd adaptive: contrastive decoding against the looped
#   core's first pass, off by default), NINFER_LOOPCD_OMEGA its strength (--loopcd-omega, else
#   the server's default)
# A drafter leaves the text as it is without one and takes VRAM from the context. --spec auto needs an
# artifact with both drafters (tools.convert --components text,mtp,dflash2, the published one): when the
# artifact declares no dflash2 component the launcher passes --spec mtp instead and says so, and an
# artifact without the selected drafter (--components text) starts and decodes without it. `--spec`
# or `--draft-tokens` after the artifact wins. --spec auto decodes faster than the DSpark drafter
# alone on prose, code and long writing; on answers about long documents it can stay a few per cent
# below the better of the two drafters (NINFER_DRAFTER=1 keeps DSpark alone).
# The context and the prefill blocks are reserved at startup, with the token embedding in pinned host
# memory (--embedding-host: one 0.9 GB copy in RAM that both boards read in place, identical results):
# 253,952 tokens with 4096-token blocks leave about 130 MiB free per 16 GB board with both drafters,
# about 570 MiB with the DSpark drafter alone. A board that also drives a display needs a smaller
# NINFER_MAX_CONTEXT (229376 leaves about 570 MiB with both drafters). Smaller blocks (2048) prefill
# 6-13 % slower and reserve less.
# LoopCD decodes about 16 % slower with the DSpark drafter and takes 0.5 GiB more per board. Both
# drafters and LoopCD do not fit 253,952 tokens: unless NINFER_MAX_CONTEXT is set, the launcher then
# reserves 229,376 (about 70 MiB free per board). With the DSpark drafter alone and LoopCD, 253,952
# tokens leave about 30 MiB (229,376 about 500 MiB).
# With --vision among the extra flags (the last of --vision and --no-vision counts) the tower goes on the
# board given by --vision-device: about 0.6 GiB of it, and 18 MiB on the other. Unless NINFER_MAX_CONTEXT
# is set, the launcher then reserves the largest multiple of 8,192 tokens that starts and answers a
# 2560x2560 image (4,096 image tokens): 221,184 with both drafters (196,608 with LoopCD), 245,760 with the
# DSpark drafter alone (221,184 with LoopCD), about 130-180 MiB free per board with --vision-device 1. The
# DFlash2 drafter alone gets the context of both drafters and no drafter that of DSpark, which take more VRAM.
# One device in NINFER_DEVICES runs at tp 1, which needs a 32 GB board (the weights are 20 GB): this
# is not verified, and the launcher refuses a smaller board.
# Extra flags are appended and win over these. Run it under a supervisor that restarts on a
# non-zero exit: the server exits with status 2 once the Engine fails (docs/serving/endpoints.md).
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
[ $# -ge 1 ] || { echo "usage: $0 <artifact> [server flags...]" >&2; exit 2; }
artifact=$1; shift
devices=${NINFER_DEVICES:-0,1}
case $devices in
  *,*) parallel=(--tp 2 --devices "$devices") ;;
  *)
    mib=$(nvidia-smi -i "$devices" --query-gpu=memory.total --format=csv,noheader,nounits 2>/dev/null || true)
    case $mib in ''|*[!0-9]*) mib='?' ;; esac
    if ! [ "$mib" -ge 30000 ] 2>/dev/null; then
      echo "$0: Inkling 2 Mini needs two 16 GB GPUs (NINFER_DEVICES=0,1) or one GPU with 32 GB;" \
        "device $devices: $mib MiB" >&2
      exit 2
    fi
    echo "$0: one GPU ($mib MiB): the one-board run of Inkling 2 Mini is not verified" >&2
    parallel=(--device "$devices") ;;
esac
# Whether the artifact declares a dflash2 component: 0 yes, 1 no, 2 not a readable NInfer v3 entry file
# (the server then says what is wrong). The entry file starts with 32 bytes, the magic NINFER\0\3, the
# length of the JSON directory that follows (u64, little-endian like the host) and the artifact id; a
# record of the directory's `components` holds config and optionally target, resources and proposal
# (docs/maintainer/artifact-container.md).
has_dflash2() {
  local magic bytes
  magic=$(od -An -tx1 -N8 "$1" 2>/dev/null | tr -d ' \n') || return 2
  [ "$magic" = 4e494e4645520003 ] || return 2
  bytes=$(od -An -tu8 -j8 -N8 "$1" | tr -d ' \n')
  case $bytes in '' | 0 | *[!0-9]*) return 2 ;; esac
  LC_ALL=C grep -azqE '"dflash2"[[:space:]]*:[[:space:]]*\{[[:space:]]*"(config|target|resources|proposal)"' \
    < <(head -c "$((32 + bytes))" "$1")
}
case ${NINFER_DRAFTER:-auto} in
  auto)
    found=0
    has_dflash2 "$artifact" || found=$?
    if [ "$found" = 1 ]; then
      echo "$0: $artifact has no dflash2 drafter;" \
        "using --spec mtp (the DSpark drafter) instead of --spec auto" >&2
      drafter=(--spec mtp --draft-tokens 3)
    else
      drafter=(--spec auto --draft-tokens 3)
    fi
    ;;
  1 | mtp) drafter=(--spec mtp --draft-tokens 3) ;;
  dflash2) drafter=(--spec dflash2 --draft-tokens 3) ;;
  0) drafter=() ;;
  *) echo "$0: NINFER_DRAFTER takes auto, 1, mtp, dflash2 or 0 (got ${NINFER_DRAFTER})" >&2; exit 2 ;;
esac
context=${NINFER_MAX_CONTEXT:-253952}
loopcd=()
if [ "${NINFER_LOOPCD:-0}" = 1 ]; then
  loopcd=(--loopcd adaptive)
  if [ -n "${NINFER_LOOPCD_OMEGA:-}" ]; then loopcd+=(--loopcd-omega "$NINFER_LOOPCD_OMEGA"); fi
  if [ "${drafter[1]:-}" = auto ] && [ -z "${NINFER_MAX_CONTEXT:-}" ]; then context=229376; fi
fi
vision=0
for flag in "$@"; do
  case $flag in
    --vision) vision=1 ;;
    --no-vision) vision=0 ;;
  esac
done
if [ "$vision" = 1 ] && [ -z "${NINFER_MAX_CONTEXT:-}" ]; then
  case ${drafter[1]:-off},${NINFER_LOOPCD:-0} in
    auto,1 | dflash2,1) context=196608 ;;
    auto,* | dflash2,* | *,1) context=221184 ;;
    *) context=245760 ;;
  esac
fi
export LD_LIBRARY_PATH="$here/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
exec "$here/bin/ninfer-serve" "$artifact" "${parallel[@]}" "${drafter[@]}" "${loopcd[@]}" \
  --host "${NINFER_HOST:-127.0.0.1}" --port "${NINFER_PORT:-8080}" \
  --max-context "$context" --prefill-chunk "${NINFER_PREFILL_CHUNK:-4096}" --embedding-host \
  --model-id "${NINFER_MODEL_ID:-inkling-2-mini}" "$@"
