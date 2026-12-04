#!/bin/bash
# Day-0 check of a Qwen4 release before its weights are downloaded: does capy-flash convert and run its
# exact geometry, and does it agree with the transformers class the release names?
#
#   tools/ref_q4/day0.sh <build-dir> <repo | snapshot-dir | config.json> <tokens.ids.txt> <work-dir>
#
# 1. release_probe.py: config, index and safetensors headers only (range requests); the converter must accept
#    every tensor name, shape and the config (probe.json; a release without an index checks the config only).
# 2. gen_synthetic.py --config <the release's config.json> --layers 4 --mtp: its exact geometry and class names,
#    4 blocks (3 GDN + 1 QSA), random weights. Dense: BF16, and the same snapped onto the NVFP4 grid
#    (snap_nvfp4.py). MoE: BF16 experts (what the release and the transformers class read) and NVFP4 experts
#    (what the converter imports), and the latter snapped onto the Q8/Q6 grids of the Flash-Next recipe
#    (snap_q8.py). The QSA budget is set to BUDGET tokens (default 32, under the 160 scored tokens, so the
#    block selection reaches the logits; BUDGET=release keeps the release's).
# 3. tools.convert: dense qwen4_bf16 and qwen4_nvfp4 (snap); MoE each recipe of MOE_RECIPES (default
#    qwen4_moe_nvfp4, BF16 dense: what converts a BF16 release; and qwen3_8_flash_next_nvfp4, Q8 dense and Q6
#    head, on the snapped checkpoint so that its conversion is lossless).
# 4. References on each checkpoint: the FP64 oracle (ref_dump.py --impl fp64), the BF16 floor (--impl hf,
#    tf_compare.py), and on the BF16 one the transformers class (--impl official, FP64 parameters) compared with
#    the oracle (official.txt: profile none; the QSA selection breaks exact score ties differently).
# 5. engine_check.sh per artifact (RUNS default "score dec decmtp", TPS default "1 2"), skipped with PREPARE_ONLY=1.
#    MoE artifacts run with every routed expert resident on the GPUs (EXPERTS, default resident: the backend of
#    any expert geometry; offload and mapped implement Flash-Next's alone) and are decided by the w4a4 profile
#    (NVFP4 experts take FP4 activations), dense ones by bf16.
#    Run step 5 under the GPU lease; steps 1-4 are skipped when their outputs exist. PHASE=engine runs only the
#    engine's dumps (under the lease) and PHASE=compare only their references and comparisons afterwards (CPU).
# <tokens.ids.txt>: at least 160 ids. PYTHON: torch, safetensors, transformers with qwen4_exp (the oracle, the
# floor and the converter); OFFICIAL_PYTHON: transformers with the Qwen4 classes (step 4 skipped when unset),
# OFFICIAL_DTYPE its parameter dtype (float64 needs 40-50 GB at the 27B and 35B geometries: one such run at a time);
# FN_SOURCE: a Qwen3.8-Flash-Next snapshot for the tokenizer files of the synthetic (default: the release's
# files the probe fetched; needed with a config.json alone). Result: <work-dir>/summary.txt, exit 0 when every
# step passes.
set -u
[ $# -eq 4 ] || { sed -n 2,31p "$0"; exit 2; }
build=$1 release=$2 tokens=$3 work=$4
py=${PYTHON:-python3}
here=$(cd "$(dirname "$0")" && pwd)
root=$(cd "$here/../.." && pwd)
mkdir -p "$work"
summary=$work/summary.txt
log() { echo "$(date +%T) $*" | tee -a "$summary"; }
failed=0
step() { # output log command...: run unless the output exists; a failure is logged and returns 1
  local output=$1 logfile=$2; shift 2
  [ -e "$output" ] && return 0
  "$@" > "$logfile" 2>&1 && return 0
  log "FAIL $(basename "$logfile" .log): $(grep -E 'Error|error|REJECTED' "$logfile" | tail -1 | cut -c1-240)"
  failed=1
  return 1
}

# 1. probe
case $release in
  *.json) probe=(--config "$release") ;;
  *) if [ -d "$release" ]; then probe=(--local "$release"); else probe=(--repo "$release"); fi ;;
esac
if [ ! -e "$work/probe/probe.json" ]; then
  (cd "$root" && "$py" -B "$here/release_probe.py" "${probe[@]}" --out "$work/probe") > "$work/probe.log" 2>&1
  log "probe rc=$? $(tail -1 "$work/probe.log")"
  grep -E '^  (REJECTED|dtype)' "$work/probe.log" | head -20 | tee -a "$summary"
fi
config=$work/probe/skeleton/config.json
[ -e "$config" ] || { log "no config"; exit 1; }
errors=$("$py" -c 'import json, sys; print(len(json.load(open(sys.argv[1]))["errors"]))' "$work/probe/probe.json")
[ "$errors" = 0 ] || failed=1
source_dir=${FN_SOURCE:-$work/probe/skeleton}
[ -e "$source_dir/tokenizer.json" ] || { log "no tokenizer.json in $source_dir: set FN_SOURCE"; exit 1; }
moe=$("$py" -c 'import json,sys; print(1 if json.load(open(sys.argv[1]))["text_config"].get("num_experts") else 0)' "$config")
budget=(); [ "${BUDGET:-32}" = release ] || budget=(--indexer-budget "${BUDGET:-32}")

# 2-4. checkpoints, artifacts, references
gen() { # name gen-options...
  local name=$1; shift
  step "$work/$name/model.safetensors.index.json" "$work/$name.gen.log" \
    "$py" -B "$root/tools/capy_flash/gen_synthetic.py" --source "$source_dir" --config "$config" --out "$work/$name" \
    --layers 4 --mtp --seed 1234 "${budget[@]}" "$@"
}
convert() { # checkpoint recipe artifact
  step "$work/$3.ninfer" "$work/$3.convert.log" \
    bash -c "cd '$root' && '$py' -B -m tools.convert --model '$work/$1' --recipe $2 --components text,mtp --device cpu \
      --name capy-flash-$3 --out '$work/$3.ninfer'"
}
references() { # checkpoint
  step "$work/$1.fp64.tfdump" "$work/$1.fp64.log" \
    "$py" -B "$here/ref_dump.py" --checkpoint "$work/$1" --impl fp64 --tokens "$tokens" --mtp --out "$work/$1.fp64.tfdump" &&
  step "$work/$1.hf.tfdump" "$work/$1.hf.log" \
    "$py" -B "$here/ref_dump.py" --checkpoint "$work/$1" --impl hf --threads 8 --tokens "$tokens" --mtp --out "$work/$1.hf.tfdump" &&
  step "$work/$1.floor.json" "$work/$1.floor.log" \
    "$py" -B "$here/tf_compare.py" "$work/$1.fp64.tfdump" "$work/$1.hf.tfdump" --json "$work/$1.floor.json"
}
official() { # checkpoint (BF16)
  [ -n "${OFFICIAL_PYTHON:-}" ] || return 0
  [ -e "$work/$1.official.txt" ] && return 0
  step "$work/$1.official.tfdump" "$work/$1.official.log" \
    "$OFFICIAL_PYTHON" -I "$here/ref_dump.py" --checkpoint "$work/$1" --impl official --threads 8 --tokens "$tokens" \
    --dtype "${OFFICIAL_DTYPE:-float64}" --out "$work/$1.official.tfdump" || return 1
  "$py" -B "$here/tf_compare.py" "$work/$1.fp64.tfdump" "$work/$1.official.tfdump" --profile none > "$work/$1.official.txt" 2>&1
  log "official vs fp64 ($1): $(grep -m1 '^logits' "$work/$1.official.txt" | cut -c1-200)"
}
if [ "$moe" = 1 ]; then
  if [ -n "${OFFICIAL_PYTHON:-}" ]; then
    gen moe-bf16 --variant bf16 && step "$work/moe-bf16.fp64.tfdump" "$work/moe-bf16.fp64.log" \
      "$py" -B "$here/ref_dump.py" --checkpoint "$work/moe-bf16" --impl fp64 --tokens "$tokens" --out "$work/moe-bf16.fp64.tfdump" &&
      official moe-bf16
  fi
  experts=$("$py" -c 'import json, sys; print(",".join(json.load(open(sys.argv[1])).get("routed_experts", [])))' \
    "$work/probe/probe.json")
  case $experts in
    U8) ;;
    BF16 | F16) log "note: routed experts stored $experts: qwen4_moe_nvfp4 quantizes them (data-free activation divisors)" ;;
    "") log "note: expert format unknown (config only): NVFP4 is imported, BF16 quantized by qwen4_moe_nvfp4" ;;
    *)
      log "REJECTED routed experts stored $experts: no recipe (NVFP4 is imported, BF16 quantized by qwen4_moe_nvfp4)"
      failed=1
      ;;
  esac
  gen moe-nvfp4 && references moe-nvfp4
  arms=()
  for recipe in ${MOE_RECIPES:-qwen4_moe_nvfp4 qwen3_8_flash_next_nvfp4}; do
    checkpoint=moe-nvfp4
    if [ "$recipe" = qwen3_8_flash_next_nvfp4 ]; then
      checkpoint=moe-q8
      step "$work/moe-q8/model.safetensors.index.json" "$work/moe-q8.log" \
        "$py" -B "$here/snap_q8.py" --checkpoint "$work/moe-nvfp4" --out "$work/moe-q8" && references moe-q8 || continue
    fi
    convert "$checkpoint" "$recipe" "$checkpoint-$recipe" && arms+=("$checkpoint:$checkpoint-$recipe")
  done
else
  gen dense && references dense && official dense && convert dense qwen4_bf16 dense-bf16
  step "$work/dense-snap/model.safetensors.index.json" "$work/dense-snap.log" \
    "$py" -B "$here/snap_nvfp4.py" --checkpoint "$work/dense" --out "$work/dense-snap" &&
    references dense-snap && convert dense-snap qwen4_nvfp4 dense-nvfp4
  arms=(dense:dense-bf16 dense-snap:dense-nvfp4)
fi

# 5. engine
if [ "${PREPARE_ONLY:-0}" != 1 ]; then
  for arm in "${arms[@]}"; do
    c=${arm%%:*} a=${arm#*:}
    [ -e "$work/$a.ninfer" ] || { log "$a: no artifact"; failed=1; continue; }
    out=$work/check-$a
    [ "${PHASE:-all}" = compare ] || rm -rf "$out"
    rm -f "$out/summary.txt"
    engine=(DECIDE=bf16 "PHASE=${PHASE:-all}")
    [ "$moe" = 1 ] && engine=(DECIDE=w4a4 "PHASE=${PHASE:-all}" "DRIVER_ARGS=--experts ${EXPERTS:-resident}")
    env "${engine[@]}" RUNS="${RUNS:-score dec decmtp}" TPS="${TPS:-1 2}" PYTHON="$py" "$here/engine_check.sh" "$build" \
      "$work/$a.ninfer" "$work/$c" "$work/$c.fp64.tfdump" "$work/$c.floor.json" "$tokens" "$out" > "$out.log" 2>&1
    rc=$?
    counts="$(grep -c PASS "$out/summary.txt" 2> /dev/null) PASS, $(grep -c FAIL "$out/summary.txt" 2> /dev/null) FAIL"
    log "$a: $([ $rc = 0 ] && echo PASS || echo "FAIL rc=$rc") ($counts)"
    grep -hE 'run FAIL' "$out/summary.txt" 2> /dev/null | head -4 | tee -a "$summary"
    for f in "$out"/tp*.log; do
      grep -m1 -E '^Error|unsupported|requires|must be|not implemented|what\(\)' "$f" 2> /dev/null |
        sed "s|^|  $(basename "$f" .log): |" | cut -c1-260
    done | sort -u | head -8 | tee -a "$summary"
    [ $rc = 0 ] || failed=1
  done
fi
if [ $failed != 0 ]; then
  log "DAY0 FAIL: see above"
elif [ "${PREPARE_ONLY:-0}" = 1 ]; then
  log "DAY0 PREPARED: the CPU steps pass; the engine runs next"
elif [ "${PHASE:-all}" = engine ]; then
  log "DAY0 ENGINE RUNS DONE: the comparisons run next (PHASE=compare)"
else
  log "DAY0 PASS"
fi
exit $failed
