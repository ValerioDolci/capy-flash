#!/bin/bash
# The synthetic Inkling 2 test artifact (NINFER_TEST_INKLING2_SYNTH_ARTIFACT, tokens.txt beside it):
#   tools/ref_ink/make_synthetic.sh <Inkling 2 Mini checkpoint dir> <out dir>
# 1. synthetic.py (CPU; $PYTHON with torch and the Transformers of the Inkling 2 implementation): the
#    synthetic checkpoint with its image tower, seed 1234, in <out>/checkpoint;
# 2. synthetic_mtp.py: its DSpark drafter, seed 4321, in <out>/checkpoint-mtp;
# 3. tools.convert --recipe inkling2_mini --components text,mtp,vision: <out>/inkling2_synth.ninfer.
set -euo pipefail
[ $# -eq 2 ] || { sed -n 2,8p "$0"; exit 2; }
SRC=$1
OUT=$2
PY=${PYTHON:-python3}
ROOT=$(cd "$(dirname "$0")/../.." && pwd)
"$PY" -B "$ROOT/tools/ref_ink/synthetic.py" --source "$SRC" --out "$OUT/checkpoint"
"$PY" -B "$ROOT/tools/ref_ink/synthetic_mtp.py" --checkpoint "$OUT/checkpoint" --out "$OUT/checkpoint-mtp"
(cd "$ROOT" && "$PY" -B -m tools.convert --model "$OUT/checkpoint-mtp" --recipe inkling2_mini \
  --components text,mtp,vision --device cpu --name inkling2-synth --out "$OUT/inkling2_synth.ninfer")
cp "$OUT/checkpoint/tokens.txt" "$OUT/tokens.txt"
echo "NINFER_TEST_INKLING2_SYNTH_ARTIFACT=$OUT/inkling2_synth.ninfer"
