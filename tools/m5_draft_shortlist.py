#!/usr/bin/env python3
"""Draft token shortlist for the Mistral 5 MTP proposal head (EngineOptions draft_shortlist).

Tekken assigns token IDs 1000 + BPE rank (IDs [0, 1000) are the control tokens), so the low IDs
are a frequency ranking of the tokenizer's own corpus. The shortlist is the union of
  * the control tokens [0, 1000) and the token-ID prefix [1000, --prefix);
  * the --count-top most frequent other tokens of a measured ranking (`count` below), weighted so
    that every corpus contributes the same number of tokens.
The verification head stays the full vocabulary, so the list only changes which tokens the MTP
can propose, never the output of a greedy run.

  count  --tekken T --out C.npz CORPUS...   token counts per corpus (every 20th document held out)
  build  --counts C.npz --prefix P --count-top K --out list.txt
  check  --counts C.npz --list list.txt [--ids F.json ...]   share of held-out tokens outside the list

A corpus is name=path: .parquet (text columns), .json (a list of {instruction,input,output} or
{conversations}), or a ref greedy dump (generated_ids) for `check --ids`. Deterministic: stable
sort on counts, ties by lower ID.
"""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

VOCAB = 262144
SPECIALS = 1000
TEXT_COLUMNS = ("text", "problem_statement", "hints_text", "patch", "test_patch", "prompt", "response")


def documents(path):
    p = Path(path)
    if p.suffix == ".parquet":
        import pyarrow.parquet as pq

        f = pq.ParquetFile(p)
        cols = [c for c in f.schema.names if c in TEXT_COLUMNS]
        for batch in f.iter_batches(columns=cols, batch_size=256):
            rows = batch.to_pydict()
            for i in range(batch.num_rows):
                yield "\n".join(str(rows[c][i]) for c in cols if rows[c][i])
    else:
        for r in json.load(open(p)):
            if "conversations" in r:
                yield "\n".join(m.get("value", "") for m in r["conversations"])
            elif "messages" in r:
                yield "\n".join(m.get("content", "") for m in r["messages"])
            else:
                yield "\n".join(str(r.get(k, "")) for k in ("instruction", "input", "output"))


def count(a):
    from mistral_common.tokens.tokenizers.tekken import Tekkenizer

    tok = Tekkenizer.from_file(a.tekken)
    names, train, held = [], [], []
    for spec in a.corpora:
        name, path = spec.split("=", 1)
        tr = np.zeros(VOCAB, np.int64)
        he = np.zeros(VOCAB, np.int64)
        n_tr = 0
        pend = {True: [], False: []}
        for i, text in enumerate(documents(path)):
            if not text:
                continue
            heldout = i % 20 == 0
            if not heldout and n_tr >= a.max_tokens:
                continue
            ids = tok.encode(text, bos=False, eos=False)
            pend[heldout].append(np.asarray(ids, np.int64))
            if not heldout:
                n_tr += len(ids)
            if n_tr >= a.max_tokens and i > 20 * a.min_heldout_docs:
                break
            if len(pend[False]) >= 512:
                tr += np.bincount(np.concatenate(pend[False]), minlength=VOCAB)
                pend[False] = []
        for h, acc in ((True, he), (False, tr)):
            if pend[h]:
                acc += np.bincount(np.concatenate(pend[h]), minlength=VOCAB)
        names.append(name)
        train.append(tr)
        held.append(he)
        print(json.dumps({"corpus": name, "train_tokens": int(tr.sum()), "heldout_tokens": int(he.sum())}), flush=True)
    np.savez_compressed(a.out, names=np.array(names), train=np.stack(train), heldout=np.stack(held))


def ranking(counts):
    """Per-corpus shares summed: every corpus weighs the same."""
    tr = counts["train"].astype(np.float64)
    return (tr / np.maximum(tr.sum(axis=1, keepdims=True), 1)).sum(axis=0)


def build_ids(rank, prefix, count_top):
    ids = list(range(min(prefix, VOCAB)))
    order = np.argsort(-rank, kind="stable")
    taken = 0
    for i in order:
        if taken == count_top or rank[i] <= 0:
            break
        if i >= prefix:
            ids.append(int(i))
            taken += 1
    return ids


def build(a):
    counts = np.load(a.counts)
    ids = build_ids(ranking(counts), a.prefix, a.count_top)
    sha = hashlib.sha256(Path(a.counts).read_bytes()).hexdigest()
    with open(a.out, "w") as f:
        f.write(f"# Mistral 5 draft shortlist: {len(ids)} token IDs\n")
        f.write(
            f"# prefix {a.prefix} (control tokens and BPE ranks), count_top {a.count_top} of "
            f"{Path(a.counts).name} (sha256 {sha}, corpora {', '.join(map(str, counts['names']))})\n"
        )
        for i in ids:
            f.write(f"{i}\n")
    print(json.dumps({"out": a.out, "ids": len(ids), "prefix": a.prefix, "count_top": a.count_top}))


def read_list(path):
    return [int(x) for x in Path(path).read_text().split("\n") if x and not x.startswith("#")]


def check(a):
    counts = np.load(a.counts)
    sets = {}
    if a.list:
        for p in a.list:
            sets[Path(p).name] = np.zeros(VOCAB, bool)
            sets[Path(p).name][read_list(p)] = True
    else:
        rank = ranking(counts)
        for spec in a.grid:
            p, k = (int(x) for x in spec.split(":"))
            m = np.zeros(VOCAB, bool)
            m[build_ids(rank, p, k)] = True
            sets[f"P{p}+K{k}"] = m
    rows = [(str(n), counts["heldout"][j]) for j, n in enumerate(counts["names"])]
    for path in a.ids or []:
        d = json.load(open(path))
        h = np.zeros(VOCAB, np.int64)
        np.add.at(h, np.asarray(d["generated_ids"], np.int64), 1)
        rows.append((Path(path).stem + ":gen", h))
    for name, m in sets.items():
        out = {"list": name, "ids": int(m.sum())}
        for rn, h in rows:
            out[rn] = round(100.0 * float(h[~m].sum()) / max(1, int(h.sum())), 3)
        print(json.dumps(out), flush=True)


ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
sub = ap.add_subparsers(dest="cmd", required=True)
c = sub.add_parser("count")
c.add_argument("--tekken", required=True)
c.add_argument("--out", required=True)
c.add_argument("--max-tokens", type=int, default=6_000_000)
c.add_argument("--min-heldout-docs", type=int, default=200)
c.add_argument("corpora", nargs="+")
b = sub.add_parser("build")
b.add_argument("--counts", required=True)
b.add_argument("--prefix", type=int, required=True)
b.add_argument("--count-top", type=int, default=0)
b.add_argument("--out", required=True)
k = sub.add_parser("check")
k.add_argument("--counts", required=True)
k.add_argument("--list", nargs="*")
k.add_argument("--grid", nargs="*", default=[])
k.add_argument("--ids", nargs="*")
a = ap.parse_args()
{"count": count, "build": build, "check": check}[a.cmd](a)
