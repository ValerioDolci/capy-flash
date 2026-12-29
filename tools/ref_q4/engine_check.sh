#!/bin/bash
# A synthetic Qwen4 artifact's engine forward against the FP64 oracle (synthetic.sh prepares the
# artifact and the references and runs this per preset). Per tp: the validation driver
# (<build-dir>/tests/ninfer_qwen4_tf_driver) scores the prompt in one chunk (`score`) and in chunks
# of 128 (`chunk128`, the smallest prefill chunk: 160 tokens split 128 + 32), runs every prompt column
# through the MTP layer (`tfmtp`, one device only), and
# decodes 32 forced greedy tokens after the first 128 (`dec`, ordinary rounds with CUDA Graph;
# `decmtp`, MTP K=3 verify rounds compared on the engine's own sequence). Each dump is compared with
# tf_compare.py against the oracle under the bf16 profile (2 x floor) and the w4a4 profile (10 x
# floor); DECIDE names the one that decides (default bf16: 16-bit activations; w4a4 for NVFP4 routed
# experts, whose activations are FP4; w4a16, 3 x floor, for NVFP4 routed experts with 16-bit
# activations, compared only then), the others are reported for information. The factors rise from
# bf16 to w4a4, so a profile cannot fail where a stricter one passes.
#
#   tools/ref_q4/engine_check.sh <build-dir> <artifact.ninfer> <checkpoint-dir> \
#       <oracle.fp64.tfdump> <floor.json> <prompt.ids.txt> <out-dir>
#
# PYTHON: an interpreter with numpy (tf_compare.py), default python3. TPS: tp widths
# (default "1 2"). RUNS: subset of "score chunk128 tfmtp dec decmtp". DRIVER_ARGS: more driver
# arguments for every run (e.g. "--experts resident"). The caller's environment reaches every run
# (e.g. NINFER_QWEN4_FUSED=0). LORA: a PEFT directory for the decmtp reference (lora_check.sh).
# PHASE=engine runs the driver alone (the GPU part) and PHASE=compare the references and comparisons
# of those dumps alone (CPU: the decmtp FP64 reference of a MoE takes minutes), so the GPU lease
# covers the first only; default all. Exit 0 when every comparison passes the DECIDE profile
# (PHASE=engine: when every run succeeds).
set -u
[ $# -eq 7 ] || { sed -n 2,25p "$0"; exit 2; }
build=$1 artifact=$2 checkpoint=$3 oracle=$4 floor=$5 tokens=$6 out=$7
py=${PYTHON:-python3}
here=$(cd "$(dirname "$0")" && pwd)
driver=$build/tests/ninfer_qwen4_tf_driver
mkdir -p "$out"
tr -s " \n" "\n" < "$tokens" | grep . | head -128 | tr "\n" " " > "$out/prompt128.ids.txt"
# tokens.npy of a generate-mode dump: the run's prompt + generated ids.
add_tokens() {
  "$py" - "$1" <<'PY'
import json, sys
from pathlib import Path
import numpy as np
dump = Path(sys.argv[1])
if not (dump / "tokens.npy").exists():
    ids = json.loads(Path(str(dump) + ".json").read_text().splitlines()[0])["ids"]
    np.save(dump / "tokens.npy", np.array(ids, np.int64))
PY
}
compare() { # dump reference
  local dump=$1 ref=$2 prof profiles="w4a4 bf16"
  [ "$decide" = w4a16 ] && profiles="w4a4 w4a16 bf16"
  for prof in $profiles; do
    "$py" "$here/tf_compare.py" "$ref" "$dump" --profile $prof --floor "$floor" --json "$dump.$prof.json" \
      > "$dump.$prof.txt" 2>&1
    local rc=$?
    local label=$prof
    [ $prof = "$decide" ] || label="$prof (information)"
    echo "$(basename "$dump") $label $([ $rc = 0 ] && echo PASS || echo "FAIL rc=$rc") :: $(grep -E '^(logits|mtp_logits)' "$dump.$prof.txt" | head -1 | cut -c1-120)" \
      | tee -a "$out/summary.txt"
    [ $rc = 0 ] || [ $prof != "$decide" ] || failed=1
  done
}
decide=${DECIDE:-bf16}
phase=${PHASE:-all}
case $phase in all | engine | compare) ;; *) echo "PHASE must be all, engine or compare" >&2; exit 2 ;; esac
case $decide in bf16 | w4a16 | w4a4) ;; *) echo "DECIDE must be bf16, w4a16 or w4a4" >&2; exit 2 ;; esac
for run in ${RUNS:-}; do
  case $run in score | chunk128 | tfmtp | dec | decmtp) ;; *) echo "unknown run $run" >&2; exit 2 ;; esac
done
failed=0
for tp in ${TPS:-1 2}; do
  base=$out/tp$tp
  # shellcheck disable=SC2206 # DRIVER_ARGS is a list of words
  common=(--kv bf16 --tp "$tp" --context 4096 ${DRIVER_ARGS:-})
  for run in ${RUNS:-score chunk128 tfmtp dec decmtp}; do
    dump=$base.$run
    [ $run = tfmtp ] && [ "$tp" != 1 ] && continue
    if [ "$phase" = compare ]; then
      [ -e "$dump.done" ] || { echo "$(basename "$dump") run FAIL: no complete dump (PHASE=engine first)" | tee -a "$out/summary.txt"; failed=1; continue; }
    else
      rm -rf "$dump" "$dump.json" "$dump.done"
      case $run in
        score)   NINFER_QWEN4_TFDUMP=$dump "$driver" score "$artifact" "$tokens" "${common[@]}" --out "$dump.json" ;;
        chunk128) NINFER_QWEN4_TFDUMP=$dump "$driver" score "$artifact" "$tokens" "${common[@]}" --chunk 128 --out "$dump.json" ;;
        tfmtp)   NINFER_QWEN4_TFDUMP=$dump NINFER_QWEN4_TFDUMP_MTP=1 NINFER_QWEN4_TFDUMP_LAYERS=none \
                   "$driver" generate "$artifact" "$tokens" "${common[@]}" --max-new 1 --mtp 3 --no-cuda-graph --out "$dump.json" ;;
        dec)     NINFER_QWEN4_VALIDATION=1 NINFER_QWEN4_TFDUMP=$dump NINFER_QWEN4_TFDUMP_LAYERS=none NINFER_QWEN4_TFDUMP_FORCE=$tokens \
                   "$driver" generate "$artifact" "$out/prompt128.ids.txt" "${common[@]}" --max-new 32 --out "$dump.json" ;;
        decmtp)  NINFER_QWEN4_VALIDATION=1 NINFER_QWEN4_TFDUMP=$dump NINFER_QWEN4_TFDUMP_LAYERS=none NINFER_QWEN4_TFDUMP_FORCE=$tokens \
                   "$driver" generate "$artifact" "$out/prompt128.ids.txt" "${common[@]}" --max-new 32 --mtp 3 --out "$dump.json" ;;
      esac > "$dump.log" 2>&1
      rc=$?
      [ $rc = 0 ] || { echo "$(basename "$dump") run FAIL rc=$rc" | tee -a "$out/summary.txt"; failed=1; continue; }
      touch "$dump.done"
      [ "$phase" = engine ] && continue
    fi
    [ $run = score ] && echo "tp$tp $(grep -m1 '^projection routes' "$dump.log")" | tee -a "$out/summary.txt"
    add_tokens "$dump"
    if [ $run = decmtp ]; then
      # MTP rounds are not forced: the reference follows the engine's own sequence.
      "$py" -c 'import sys, numpy as np; print(" ".join(map(str, np.load(sys.argv[1]))))' "$dump/tokens.npy" \
        > "$dump.ids.txt"
      "$py" "$here/ref_dump.py" --checkpoint "$checkpoint" --impl fp64 --tokens "$dump.ids.txt" --layers none \
        ${LORA:+--lora "$LORA"} --out "$dump.fp64.tfdump" > "$dump.fp64.log" 2>&1 || { echo "$(basename "$dump") reference FAIL" | tee -a "$out/summary.txt"; failed=1; continue; }
      compare "$dump" "$dump.fp64.tfdump"
    else
      compare "$dump" "$oracle"
    fi
  done
done
exit $failed
