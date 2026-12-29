#!/bin/bash
# A LoRA adapter on a synthetic Qwen4 35B-A3B artifact: the engine against the FP64 oracle, and the
# proof that the comparison notices each projection left out.
#
#   tools/ref_q4/lora_check.sh <build-dir> <artifact.ninfer> <checkpoint-dir> <prompt.ids.txt> <work-dir>
#
# The checkpoint is day0.sh's with BUDGET=release: gen_synthetic.py --config <the release's config.json> --layers 4 --mtp,
# snapped by snap_q8.py; the artifact its conversion with qwen3_8_flash_next_nvfp4_a16 (16-bit expert
# activations, as the w4a16 profile assumes). Keep the release's QSA budget: a smaller one makes the BF16
# reference itself choose other blocks than the oracle.
#
# 1. synthetic_lora.py --drop: an adapter on all twelve projections, and twelve that each lack one in one layer.
# 2. References with the whole adapter: the FP64 oracle and the BF16 floor, which must itself pass w4a16.
# 3. engine_check.sh under w4a16 (RUNS default "score chunk128 dec decmtp") with the whole adapter: passes.
# 4. The same comparison with each of the twelve, scoring only: each must fail.
# 5. A prompt of 3500 tokens (the given one repeated), whose chunk of 4096 takes the adapter and the tp 2 exchange
#    in slices: its token log-probabilities against chunks of 1024, within 3 times the mean distance of the BF16
#    reference from the oracle in 2, which the adapter without out_proj must exceed.
#
# PYTHON as ref_dump.py --impl hf needs it. TPS: tp widths (default "1 2"). DRIVER_ARGS: more driver arguments
# (default "--experts resident"). PHASE=prepare runs 1 and 2 (CPU), PHASE=engine the driver alone (GPU),
# PHASE=compare the comparisons (CPU); default all. Exit 0 when 2, 3 and 5 pass and every run of 4 fails.
set -u
[ $# -eq 5 ] || { sed -n 2,22p "$0"; exit 2; }
build=$1 artifact=$2 checkpoint=$3 tokens=$4 work=$5
py=${PYTHON:-python3} phase=${PHASE:-all}
here=$(cd "$(dirname "$0")" && pwd)
case $phase in all | prepare | engine | compare) ;; *) echo "PHASE must be all, prepare, engine or compare" >&2; exit 2 ;; esac
lora=$work/lora oracle=$work/fp64.tfdump floor=$work/floor.json
if [ "$phase" = all ] || [ "$phase" = prepare ]; then
  mkdir -p "$work"
  "$py" -B "$here/synthetic_lora.py" --checkpoint "$checkpoint" --out "$lora" --drop || exit 1
  for impl in fp64 hf; do
    "$py" -B "$here/ref_dump.py" --checkpoint "$checkpoint" --impl $impl --tokens "$tokens" --mtp --lora "$lora" \
      --out "$work/$impl.tfdump" > "$work/$impl.log" 2>&1 || { tail -3 "$work/$impl.log"; exit 1; }
  done
  "$py" "$here/tf_compare.py" "$oracle" "$work/hf.tfdump" --json "$floor" > "$work/floor.txt" || exit 1
  "$py" "$here/tf_compare.py" "$oracle" "$work/hf.tfdump" --profile w4a16 --floor "$floor" > "$work/reference.txt" ||
    { tail -1 "$work/reference.txt"; echo "the BF16 reference is outside w4a16"; exit 1; }
  echo "BF16 reference: within w4a16"
fi
[ "$phase" = prepare ] && exit 0
check() { # name adapter runs
  rm -f "$work/$1/summary.txt" "$work/$1"/*.w4a16.txt
  DECIDE=w4a16 PHASE=$phase LORA=$lora RUNS=$3 TPS=${TPS:-1 2} PYTHON=$py \
    DRIVER_ARGS="${DRIVER_ARGS:---experts resident} --lora $2" \
    "$here/engine_check.sh" "$build" "$artifact" "$checkpoint" "$oracle" "$floor" "$tokens" "$work/$1"
}
failed=0
check full "$lora/full.lora.ninfer" "${RUNS:-score chunk128 dec decmtp}" || failed=1
drops=("$lora"/drop-*.lora.ninfer)
[ ${#drops[@]} = 12 ] || { echo "expected twelve adapters $lora/drop-*, found ${#drops[@]}" >&2; exit 1; }
for file in "${drops[@]}"; do
  name=$(basename "$file" .lora.ninfer)
  check "$name" "$file" score > "$work/$name.txt" 2>&1
  rc=$?
  if [ "$phase" = engine ]; then
    [ $rc = 0 ] || { cat "$work/$name.txt"; failed=1; }
    continue
  fi
  for tp in ${TPS:-1 2}; do
    # Compared, and outside the limits. Anything else (a run or a comparison that stopped, a pass) proves nothing.
    if grep -q "^tp$tp.score w4a16 FAIL rc=1 " "$work/$name/summary.txt" &&
      tail -1 "$work/$name/tp$tp.score.w4a16.txt" | grep -q '^FAIL '; then
      echo "tp$tp $name: noticed :: $(tail -1 "$work/$name/tp$tp.score.w4a16.txt" | cut -c1-110)"
    else
      echo "tp$tp $name: NOT NOTICED"
      failed=1
    fi
  done
done
tr -s " \n" "\n" < "$tokens" | grep . > "$work/ids.txt"
while cat "$work/ids.txt"; do :; done 2> /dev/null | head -3500 | tr "\n" " " > "$work/long.ids.txt"
long() { # name adapter chunk
  rm -f "$work/$1.json" "$work/$1.done"
  # shellcheck disable=SC2086 # DRIVER_ARGS is a list of words
  "$build/tests/ninfer_qwen4_tf_driver" score "$artifact" "$work/long.ids.txt" --kv bf16 --tp "$tp" --context 4096 \
    ${DRIVER_ARGS:---experts resident} --chunk "$3" --lora "$2" --out "$work/$1.json" > "$work/$1.log" 2>&1 &&
    touch "$work/$1.done" || { echo "$1 run FAIL"; failed=1; }
}
for tp in ${TPS:-1 2}; do
  if [ "$phase" != compare ]; then
    long "tp$tp.long1024" "$lora/full.lora.ninfer" 1024
    long "tp$tp.long4096" "$lora/full.lora.ninfer" 4096
    long "tp$tp.long4096.drop" "$lora/drop-linear_attn.out_proj.lora.ninfer" 4096
  fi
  [ "$phase" = engine ] && continue
  "$py" -B - "$here" "$work" "tp$tp" <<'PY' || failed=1
import json, sys
from pathlib import Path
import numpy as np
sys.path.insert(0, sys.argv[1])
import tfdump
work, tp = Path(sys.argv[2]), sys.argv[3]
def scores(name):
    if not (work / f"{name}.done").exists():
        sys.exit(f"{name}: no complete run")
    values = np.array(json.loads((work / f"{name}.json").read_text().splitlines()[0])["logprobs"], np.float64)
    if len(values) != 3499 or not np.isfinite(values).all():
        sys.exit(f"{name}: {len(values)} scores, expected 3499 finite ones")
    return values
def reference(name):
    dump = tfdump.load(str(work / name))
    rows, logits = dump.get("logits")
    logits, targets = np.asarray(logits[:-1], np.float64), dump.tokens[1:]
    assert len(rows) == len(dump.tokens)
    peak = logits.max(axis=1)
    return logits[np.arange(len(targets)), targets] - peak - np.log(np.exp(logits - peak[:, None]).sum(axis=1))
limit = 3 * np.abs(reference("hf.tfdump") - reference("fp64.tfdump")).mean()
base = scores(f"{tp}.long1024")
full, drop = (np.abs(scores(f"{tp}.{name}") - base).mean() for name in ("long4096", "long4096.drop"))
ok = full <= limit < drop
print(f"{tp} long prompt {'PASS' if ok else 'FAIL'}: mean |dlogprob| {full:.3g}, without out_proj {drop:.3g}, limit {limit:.3g}")
sys.exit(not ok)
PY
done
[ $failed = 0 ] && echo "LORA $phase PASS" || echo "LORA $phase FAIL"
exit $failed
