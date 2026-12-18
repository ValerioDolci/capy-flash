#!/usr/bin/env python3
"""Mistral 5 Nano per-layer slot demand curves: routing dumps, header generation and evaluation.

Adapted from tools/qwen4_slot_curves.py (29 layers: 28 Text MoE layers, then the MTP
layer; no fitted usage weights, so the allocation is scored against the flat one), with a
converter from the reference's teacher-forced routing and an estimate of the decode's expert work.

  m5_slot_curves.py dump OUT.bin ROUTE_DIR... [--prompt P] [--window W] [--step S] [--mtp 0|1]
      The routing of reference dumps (ROUTE_DIR = <ref>/<mode>/<prompt>/route: NNN.idx.npy per
      MoE block in block order, mtp.idx.npy) as one routing dump of ninfer_m5_slot_curves, one
      request per ROUTE_DIR in order: a prompt window of its first P tokens, then decode windows
      of W columns every S tokens (W = 1 + drafts of an MTP round, S = the tokens a round
      commits), the MTP layer with the same columns when --mtp 1. Teacher-forced routing: the
      decode routes the reference's own tokens, drafts included. Prints each request's decode
      windows (--warm-windows of the replay counts only the last requests').
  m5_slot_curves.py header TABLE... \\
      | clang-format --assume-filename=x.h > src/models/mistral5/m5_slot_curves.h
      The mean over the tables of each layer's modelled wait per decode window (every table
      weighs the same). TABLE: ninfer_m5_slot_curves output.
  m5_slot_curves.py profile SLOTS_PER_LAYER ELASTIC_COLUMNS [LAYERS]
      The base slots per layer that layer_slot_profile gives (from the header's float curves).
  m5_slot_curves.py eval TABLE...
      Modelled wait per decode window of the curve allocation against the flat one at several
      pool sizes, on every table and leave-one-out (curves from the other tables).
  m5_slot_curves.py estimate DUMP TABLE SLOTS_PER_LAYER ELASTIC_COLUMNS [--tokens-per-window S]
                             [--warm-windows N]
      The decode's expert work at tp 2 with the header's allocation, per decode window and per
      token: distinct routed and missing experts (the CPU's), their share, the CPU bytes, the
      modelled GPU wait and the bytes the GPUs read from their slots.

The allocation below mirrors M5OffloadExperts::layer_slot_profile.
"""

import ast
import re
import struct
import sys

EXPERTS = 512
TOP_K = 10
MIN_BASE = 16  # kM5MinBaseSlots
LAYERS = 29  # 28 Text MoE layers + the MTP layer
EXPERT_BYTES = 3342336  # one mxfp4 expert of Mistral 5 Nano (up and down, codes and scales)


def read_npy_i32(path):
    """A little-endian int32 C-order 2-D .npy file as (rows, cols, flat list)."""
    with open(path, "rb") as f:
        if f.read(6) != b"\x93NUMPY":
            raise ValueError(f"{path}: not a .npy file")
        major = f.read(2)[0]
        n = struct.unpack("<H" if major == 1 else "<I", f.read(2 if major == 1 else 4))[0]
        meta = ast.literal_eval(f.read(n).decode("latin1"))
        if meta["descr"] != "<i4" or meta["fortran_order"] or len(meta["shape"]) != 2:
            raise ValueError(f"{path}: expected a C-order int32 2-D array, got {meta}")
        rows, cols = meta["shape"]
        data = f.read(4 * rows * cols)
    return rows, cols, list(struct.unpack(f"<{rows * cols}i", data))


def dump(args):
    import os

    out, routes, opts = args[0], [], {"--prompt": 64, "--window": 4, "--step": 3, "--mtp": 1}
    i = 1
    while i < len(args):
        if args[i] in opts and i + 1 < len(args):
            opts[args[i]] = int(args[i + 1])
            i += 2
        elif args[i].startswith("--"):
            sys.exit(__doc__)
        else:
            routes.append(args[i])
            i += 1
    p, w, s = opts["--prompt"], opts["--window"], opts["--step"]
    window = 0
    with open(out, "wb") as f:
        for route in routes:
            blocks = sorted(b for b in os.listdir(route) if re.fullmatch(r"\d{3}\.idx\.npy", b))
            if len(blocks) != LAYERS - 1:
                raise SystemExit(f"{route}: {len(blocks)} MoE blocks, expected {LAYERS - 1}")
            layers = [read_npy_i32(os.path.join(route, b)) for b in blocks]
            if opts["--mtp"]:
                layers.append(read_npy_i32(os.path.join(route, "mtp.idx.npy")))
            if any(cols != TOP_K for _, cols, _ in layers):
                raise SystemExit(f"{route}: expected top-{TOP_K} rows")
            tokens = layers[0][0]

            def record(kind, first, count):
                for l, (rows, _, ids) in enumerate(layers):
                    n = max(0, min(first + count, rows) - first)
                    if n > 0:
                        f.write(struct.pack("<4i", window, kind, l, n))
                        f.write(struct.pack(f"<{n * TOP_K}i", *ids[first * TOP_K : (first + n) * TOP_K]))

            record(1, 0, p)
            window += 1
            decode, first = 0, p
            while first + w <= tokens:
                record(0, first, w)
                window += 1
                decode += 1
                first += s
            print(f"{route}: {tokens} tokens, prompt {p}, {decode} decode windows of {w} columns every {s}")


def load(path):
    windows, rows = None, {}
    with open(path) as f:
        for line in f:
            if line.startswith("# windows"):
                windows = int(line.split()[2])
                continue
            s, l, m, w = line.split()
            rows.setdefault(int(l), {})[int(s)] = (float(m), float(w))
    grid = sorted(rows[0])
    return {
        "windows": windows,
        "grid": grid,
        "wait": [[rows[l][s][1] / windows for s in grid] for l in sorted(rows)],
        "missing": [[rows[l][s][0] / windows for s in grid] for l in sorted(rows)],
    }


def mean_curves(tables):
    grid = tables[0]["grid"]
    assert all(t["grid"] == grid for t in tables), "tables on different grids"
    layers = len(tables[0]["wait"])
    return grid, [[sum(t["wait"][l][k] for t in tables) / len(tables) for k in range(len(grid))] for l in range(layers)]


def value(grid, curve, slots):
    """Linear interpolation; below the grid the first segment extends, above it the curve is flat."""
    if slots >= grid[-1]:
        return curve[-1]
    if slots <= grid[0]:
        a, b = grid[0], grid[1]
        return curve[0] + (curve[1] - curve[0]) * (slots - a) / (b - a)
    for k in range(len(grid) - 1):
        if grid[k] <= slots <= grid[k + 1]:
            a, b = grid[k], grid[k + 1]
            return curve[k] + (curve[k + 1] - curve[k]) * (slots - a) / (b - a)
    raise AssertionError


def curve_profile(grid, curves, layers, spl, elastic, partitions=2):
    """Greedy: every slot to the layer whose modelled wait drops most (ties: fewer slots, then
    the lower layer), from MIN_BASE slots, within the partition's experts."""
    cap = EXPERTS // partitions - elastic
    floor = min(MIN_BASE, spl)
    base = [floor] * layers
    for _ in range(layers * spl - floor * layers):
        best, gain = -1, 0.0
        for l in range(layers):
            if base[l] + 1 > cap:
                continue
            g = value(grid, curves[l], base[l] + elastic) - value(grid, curves[l], base[l] + 1 + elastic)
            if best < 0 or g > gain or (g == gain and base[l] < base[best]):
                best, gain = l, g
        base[best] += 1
    return base


def score(table, base, elastic, key="wait"):
    return sum(value(table["grid"], table[key][l], base[l] + elastic) for l in range(len(base)))


def source(name):
    return open(__file__.rsplit("/tools/", 1)[0] + "/src/models/mistral5/" + name).read()


def header_curves():
    """kM5SlotCurveSlots and kM5LayerSlotCurves as the engine reads them (float)."""
    src = source("m5_slot_curves.h")
    grid = [
        int(x)
        for x in re.search(r"kM5SlotCurveSlots = \{([^}]*)\}", src).group(1).replace("\n", " ").split(",")
        if x.strip()
    ]
    body = src.split("kM5LayerSlotCurves = {{", 1)[1]
    f32 = lambda v: struct.unpack("f", struct.pack("f", float(v)))[0]  # noqa: E731
    curves = [[f32(v) for v in re.findall(r"([0-9.]+)F", block)] for block in body.split("}},")]
    return grid, [c for c in curves if c]


def header(paths):
    tables = [load(p) for p in paths]
    grid, curves = mean_curves(tables)
    if len(curves) != LAYERS:
        raise SystemExit(f"tables with {len(curves)} layers, expected {LAYERS}")
    names = ", ".join(p.rsplit("/", 1)[-1].rsplit(".", 1)[0] for p in paths)
    out = [
        "#pragma once",
        "",
        "// Generated by tools/m5_slot_curves.py from tests/models/mistral5/m5_slot_curves.cpp tables;",
        "// do not edit.",
        f"// Corpus: {len(paths)} routing dumps ({names}): the reference's teacher-forced routing of",
        "// the real model (tools/m5_slot_curves.py dump), each request replayed after the other one",
        "// (--warm-windows), tp 2, the wait model of ninfer_m5_slot_curves' defaults.",
        "// Per expert layer (28 Text MoE layers, then the MTP layer) the modelled GPU wait in us per",
        "// decode window (mean over the dumps) when the layer holds kM5SlotCurveSlots[k] slots on each GPU",
        "// (M5OffloadExperts::layer_slot_profile).",
        "",
        "#include <array>",
        "#include <cstdint>",
        "",
        "namespace ninfer::models::mistral5 {",
        "",
        "inline constexpr std::int32_t kM5CurveTextLayers = 28;",
        "",
        f"inline constexpr std::array<std::int16_t, {len(grid)}> kM5SlotCurveSlots = {{",
    ]
    out += wrap([str(s) for s in grid]) + ["};", ""]
    out.append(
        f"inline constexpr std::array<std::array<float, {len(grid)}>, kM5CurveTextLayers + 1> kM5LayerSlotCurves = {{{{"
    )
    for l, c in enumerate(curves):
        out.append(f"    {{{{ // layer {l}" if l < len(curves) - 1 else "    {{ // MTP layer")
        out += wrap([f"{v:.1f}F" for v in c], indent="       ")
        out.append("    }},")
    out += ["}};", "", "} // namespace ninfer::models::mistral5", ""]
    sys.stdout.write("\n".join(out))


def wrap(items, width=99, indent="   "):
    lines, cur = [], indent
    for it in items:
        if len(cur) + len(it) + 2 > width:
            lines.append(cur.rstrip())
            cur = indent
        cur += " " + it + ","
    lines.append(cur.rstrip())
    return lines


def evaluate(paths):
    tables = {p.rsplit("/", 1)[-1].rsplit(".", 1)[0]: load(p) for p in paths}
    grid, curves = mean_curves(list(tables.values()))
    layers = len(curves)
    configs = [(48, 0), (64, 0), (80, 0), (96, 0), (112, 0), (128, 0)]
    print(f"modelled wait per decode window, curve allocation vs flat ({layers} layers, tp 2)")
    print("pool (base+elastic)  " + "  ".join(f"{n:>12s}" for n in tables) + "     mean   leave-one-out mean")
    for spl, el in configs:
        flat = [spl] * layers
        cp = curve_profile(grid, curves, layers, spl, el)
        rel, loo = [], []
        for n, t in tables.items():
            rel.append(score(t, cp, el) / max(score(t, flat, el), 1e-9) - 1)
            others = [u for m, u in tables.items() if m != n]
            if others:
                g2, c2 = mean_curves(others)
                lp = curve_profile(g2, c2, layers, spl, el)
                loo.append(score(t, lp, el) / max(score(t, flat, el), 1e-9) - 1)
        print(
            f"{spl:4d} + {el:2d}            "
            + "  ".join(f"{100 * r:+11.1f}%" for r in rel)
            + f"  {100 * sum(rel) / len(rel):+6.1f}%"
            + (f"  {100 * sum(loo) / len(loo):+6.1f}% (worst {100 * max(loo):+.1f}%)" if loo else "")
        )


def profile(args):
    spl, elastic = int(args[0]), int(args[1])
    layers = int(args[2]) if len(args) > 2 else LAYERS
    grid, curves = header_curves()
    print(",".join(map(str, curve_profile(grid, curves[:layers], layers, spl, elastic))))


def decode_windows(path):
    """Per decode window of a routing dump: {layer: (columns, distinct experts)}."""
    out, cur, cur_w, cur_kind = [], {}, None, None
    with open(path, "rb") as f:
        while True:
            h = f.read(16)
            if len(h) < 16:
                break
            w, kind, l, n = struct.unpack("<4i", h)
            ids = struct.unpack(f"<{n * TOP_K}i", f.read(4 * n * TOP_K))
            if w != cur_w:
                if cur_w is not None and cur_kind == 0:
                    out.append(cur)
                cur, cur_w, cur_kind = {}, w, kind
            cols, seen = cur.get(l, (0, set()))
            cur[l] = (cols + n, seen | {e for e in ids if e >= 0})
    if cur_w is not None and cur_kind == 0:
        out.append(cur)
    return [{l: (c, len(s)) for l, (c, s) in w.items()} for w in out]


def estimate(args):
    dump_path, table_path, spl, elastic = args[0], args[1], int(args[2]), int(args[3])
    opts = {"--tokens-per-window": 1.0, "--warm-windows": 0}
    for k, v in zip(args[4::2], args[5::2]):
        if k not in opts:
            sys.exit(__doc__)
        opts[k] = float(v)
    per_window = opts["--tokens-per-window"]
    windows = decode_windows(dump_path)[int(opts["--warm-windows"]) :]
    table = load(table_path)
    layers = len(table["wait"])
    grid, curves = header_curves()
    base = curve_profile(grid, curves[:layers], layers, spl, elastic)
    distinct = [sum(w.get(l, (0, 0))[1] for w in windows) / len(windows) for l in range(layers)]
    missing = [value(table["grid"], table["missing"][l], base[l] + elastic) for l in range(layers)]
    wait = [value(table["grid"], table["wait"][l], base[l] + elastic) for l in range(layers)]
    d, m, wt = sum(distinct), sum(missing), sum(wait)
    hits = d - m
    print(
        f"{dump_path}: {len(windows)} decode windows, {per_window:g} tokens per window; pool {spl} + {elastic} per GPU"
    )
    print(f"  base slots per layer (curves): {','.join(map(str, base))}")
    print(f"  per window: distinct routed experts {d:.1f}, missing (CPU) {m:.1f} -> share on the GPUs {hits / d:.3f}")
    print(
        f"  per window: CPU bytes {m * EXPERT_BYTES / 1e6:.1f} MB, modelled GPU wait {wt:.0f} us, slot bytes per GPU {hits / 2 * EXPERT_BYTES / 1e6:.1f} MB"
    )
    print(
        f"  per token: CPU bytes {m * EXPERT_BYTES / per_window / 1e6:.1f} MB, modelled wait {wt / per_window:.0f} us,"
        f" slot reads per GPU {hits / 2 * EXPERT_BYTES / per_window / 855e3:.0f} us at 855 GB/s"
    )


if __name__ == "__main__":
    commands = {"dump": dump, "header": header, "eval": evaluate, "profile": profile, "estimate": estimate}
    if len(sys.argv) < 3 or sys.argv[1] not in commands:
        sys.exit(__doc__)
    commands[sys.argv[1]](sys.argv[2:])
