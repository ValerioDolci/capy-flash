# Copyright 2026 Valerio Dolci. Apache License 2.0.
"""Gate A of the Muse Glimmer 1.5 port: an engine dump against the reference, at 1.5 times the floor's distance.

  gate_a.py --floor floor/<case>.json REF ENG [--factor 1.5] [--json report.json]

floor/<case>.json is tools/ref_q4/tf_compare.py of the floor against the same reference (the ideal on the real
model, the FP64 oracle on the synthetic). The tolerances are factor x the floor's logits kl_mean and kl_max and
factor x its rel for every hidden entry it holds (embed, L00 .., final); tools/ref_q4/tf_compare.py runs unmodified
with them as --tol and its exit status is returned (0 pass, 1 a threshold failed, 2 input error).
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

TF_COMPARE = Path(__file__).resolve().parent.parent / "ref_q4" / "tf_compare.py"


def tolerances(floor, factor):
    lg = floor["logits"]
    tol = {"kl_mean": factor * lg["kl_mean"], "kl_max": factor * lg["kl_max"]}
    for name, h in sorted(floor.get("hidden", {}).items()):
        tol[f"hidden_rel.{name}"] = factor * h["rel"]
    return tol


def main():
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--floor", required=True, help="tf_compare JSON of the floor against REF")
    p.add_argument("ref")
    p.add_argument("eng")
    p.add_argument("--factor", type=float, default=1.5)
    p.add_argument("--json", help="tf_compare report of ENG against REF")
    a = p.parse_args()
    floor = json.loads(Path(a.floor).read_text())
    if Path(floor["ref"]).resolve() != Path(a.ref).resolve():
        print(f"gate_a: note: the floor was measured against {floor['ref']}, not {a.ref}", file=sys.stderr)
    tol = tolerances(floor, a.factor)
    print("gate_a tolerances:", json.dumps(tol))
    cmd = [sys.executable, str(TF_COMPARE), a.ref, a.eng, "--tol", ",".join(f"{k}={v:.6e}" for k, v in tol.items())]
    if a.json:
        cmd += ["--json", a.json]
    sys.exit(subprocess.run(cmd).returncode)


if __name__ == "__main__":
    main()
