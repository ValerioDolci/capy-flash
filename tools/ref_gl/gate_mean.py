# Copyright 2026 Valerio Dolci. Apache License 2.0.
"""Gate A of Muse Glimmer 1.5 on the real model: the rule on means over noise realizations of the floor.

  gate_mean.py --ideal IDEAL --floor FLOOR --noise N1 N2 N3 --spec-out SPEC.json [--factor 1.5]   (thresholds)
  gate_mean.py --spec SPEC.json ENG [--json OUT.json]                                             (judge a dump)

The rule (lab dossier/glimmer/STATO.md, "Cancello A sul vero - regola sulle medie"), with N_s = the floor plus the
calibrated GPU noise of seed s (ref_dump --gpu-noise, glref gpu_noise) and every value on the rows both dumps hold:
  (i)   KL mean over rows of KL(IDEAL || ENG)      <= factor x max_s KL mean (IDEAL || N_s)
  (ii)  KL mean of KL(FLOOR || ENG)                <= factor x max_s KL mean (FLOOR || N_s)
  (iii) rows whose top-1 differs, ENG against IDEAL <= ceil(factor x max_s rows whose top-1 differs, N_s against IDEAL)
  (iv)  hidden rel (Frobenius norm of the difference over FLOOR's) per block L00.. and final, FLOOR against ENG
        <= factor x max_s the same of FLOOR against N_s
Reported, not deciding: KL max of (i) and (ii), the embedding's rel (the noise has no term there), the worst row.
Exit code 0 pass, 1 a criterion failed. For an A16 case FLOOR and N_s are the floor-a16 ones.
Copied from tools/ref_m5/gate_mean.py @ f6670f47e (threshold spec from the reference data only, then the judgement);
what changes: the four criteria of this rule (two references, top-1 rows), no MoE or indexer criteria.
"""

from __future__ import annotations

import argparse
import json
import math
import re
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "ref_q4"))
import tfdump  # noqa: E402


def _common(a, b):
    _, ia, ib = np.intersect1d(a[0], b[0], return_indices=True)
    if not len(ia):
        raise ValueError("no common rows")
    return ia, ib


def logit_stats(ref, x):
    a, b = ref.get("logits"), x.get("logits")
    ia, ib = _common(a, b)
    la, lb = a[1][ia].astype(np.float64), b[1][ib].astype(np.float64)
    pa = la - np.logaddexp.reduce(la, 1, keepdims=True)
    pb = lb - np.logaddexp.reduce(lb, 1, keepdims=True)
    kl = (np.exp(pa) * (pa - pb)).sum(1)
    top1 = int((la.argmax(1) != lb.argmax(1)).sum())
    return float(kl.mean()), float(kl.max()), top1, len(ia)


def hidden_rel(ref, x):
    out, worst = {}, {}
    for name in ref.layer_names():
        if not (re.fullmatch(r"hidden\.L\d+", name) or name in ("hidden.final", "hidden.embed")):
            continue
        a, b = ref.get(name), x.get(name)
        if b is None:
            continue
        ia, ib = _common(a, b)
        A, B = a[1][ia].astype(np.float64), b[1][ib].astype(np.float64)
        out[name] = float(np.linalg.norm(B - A) / max(np.linalg.norm(A), 1e-30))
        rows = np.linalg.norm(B - A, axis=1) / np.maximum(np.linalg.norm(A, axis=1), 1e-30)
        worst[name] = float(rows.max())
    return out, worst


def metrics(ideal, floor, x):
    """({criterion: value}, {reported: value}) of dump x against the two references."""
    xd = tfdump.load(x)
    crit, info = {}, {}
    kl_i, klmax_i, top1, rows = logit_stats(ideal, xd)
    kl_f, klmax_f, _, _ = logit_stats(floor, xd)
    crit["i.ideal_kl_mean"], crit["ii.floor_kl_mean"], crit["iii.ideal_top1_rows"] = kl_i, kl_f, top1
    info.update({"ideal_kl_max": klmax_i, "floor_kl_max": klmax_f, "rows": rows})
    rel, worst = hidden_rel(floor, xd)
    for name, v in rel.items():
        if name == "hidden.embed":
            info["floor_rel.hidden.embed"] = v
        else:
            crit[f"iv.floor_rel.{name}"] = v
    info["worst_row_rel_max"] = max(worst.values(), default=0.0)
    return crit, info


def main():
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("eng", nargs="?")
    p.add_argument("--ideal")
    p.add_argument("--floor")
    p.add_argument("--noise", nargs="+")
    p.add_argument("--factor", type=float, default=1.5)
    p.add_argument("--spec-out")
    p.add_argument("--spec")
    p.add_argument("--json")
    a = p.parse_args()
    if a.spec_out:
        ideal, floor = tfdump.load(a.ideal), tfdump.load(a.floor)
        runs = {n: metrics(ideal, floor, n) for n in a.noise}
        keys = sorted(set.intersection(*(set(c) for c, _ in runs.values())))
        tol, values = {}, {}
        for k in keys:
            vals = [runs[n][0][k] for n in a.noise]
            values[k] = vals
            tol[k] = math.ceil(a.factor * max(vals)) if isinstance(vals[0], int) else a.factor * max(vals)
        spec = {
            "rule": "lab dossier/glimmer/STATO.md, gate A on the real model, rule on means (i)-(iv)",
            "ideal": a.ideal,
            "floor": a.floor,
            "noise": a.noise,
            "factor": a.factor,
            "tol": tol,
            "noise_values": values,
            "noise_reported": {n: runs[n][1] for n in a.noise},
        }
        Path(a.spec_out).write_text(json.dumps(spec, indent=1) + "\n")
        print(f"gate_mean: {len(tol)} criteria from {len(a.noise)} noise runs written to {a.spec_out}")
        return
    spec = json.loads(Path(a.spec).read_text())
    crit, info = metrics(tfdump.load(spec["ideal"]), tfdump.load(spec["floor"]), a.eng)
    fails, by_point = [], {}
    for k, t in spec["tol"].items():
        point = k.split(".")[0]
        v = crit.get(k)
        bad = v is None or v > t
        if bad:
            fails.append(f"{k}: {v if v is None else f'{v:.4g}'} > {t:.4g}")
        by_point.setdefault(point, {"n": 0, "fail": 0})
        by_point[point]["n"] += 1
        by_point[point]["fail"] += int(bad)
    worst = sorted(
        ((crit[k] / t if t else (math.inf if crit[k] else 0.0)), k) for k, t in spec["tol"].items() if k in crit
    )
    for f in fails:
        print("FAIL criterion", f)
    for point in ("i", "ii", "iii", "iv"):
        keys = [k for k in spec["tol"] if k.split(".")[0] == point]
        if point != "iv":
            k = keys[0]
            print(
                f"({point}) {k}: {crit.get(k, float('nan')):.4g} <= {spec['tol'][k]:.4g}  noise {spec['noise_values'][k]}"
            )
        else:
            r = max(keys, key=lambda k: crit[k] / spec["tol"][k] if spec["tol"][k] else math.inf)
            print(
                f"(iv) {len(keys)} layers, {by_point['iv']['fail']} over; closest {r}: {crit[r]:.4g} / {spec['tol'][r]:.4g}"
            )
    print(
        "closest to the limit: " + ", ".join(f"{k} {crit[k]:.4g}/{spec['tol'][k]:.4g}" for _, k in reversed(worst[-5:]))
    )
    print("reported: " + ", ".join(f"{k} {v:.4g}" for k, v in info.items()))
    print(("PASS" if not fails else "FAIL") + f" mean criteria: {len(fails)} failures")
    if a.json:
        Path(a.json).write_text(
            json.dumps({"fails": fails, "points": by_point, "values": crit, "reported": info, "spec": a.spec}, indent=1)
            + "\n"
        )
    sys.exit(0 if not fails else 1)


if __name__ == "__main__":
    main()
