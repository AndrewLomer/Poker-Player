"""Action-history tokens aligned row for row with a feature store built by build_features.py.

    python scripts/build_seq_tokens.py --workers 8            # -> data/processed/features_v4/{split}.tok.*

Re-runs build_features' file order (same seed, chunking and split rules), so row j of {split}.tok.* is row j of
{split}.X.f32; the labels are re-derived and checked against {split}.y.i8. Each row gets the hand's action history
BEFORE the decision (decisions_v2 "history", e.g. "HJ:F CO:F BTN:R3.0 SB:C / SB:X"), last L tokens, right-aligned
(most recent last, padding first):
    tok.i8  rows x L x 4: position id (0 = pad), action (1 F, 2 X, 3 C, 4 B, 5 R), street (0-3), actor is hero
    amt.f16 rows x L x 2: log1p(bet/raise-to in bb), chips added / pot before the action (0 for F/X/C)
Train rows stop after --max-train (the network uses a prefix, as train_main.py does).
"""

from __future__ import annotations

import argparse
import glob
import json
import random
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "scripts"))
from build_features import SPLITS, load_features  # noqa: E402

L = 24
POS = ["UTG", "UTG+1", "UTG+2", "UTG+3", "UTG+4", "LJ", "HJ", "CO", "BTN", "SB", "BB", "BTN/SB"]
ACT = {"F": 1, "X": 2, "C": 3, "B": 4, "R": 5}


def parse(history: str, hero: str) -> tuple[np.ndarray, np.ndarray]:
    """One history string -> (L x 4 int8, L x 2 float32), right-aligned."""
    toks, amts = [], []
    street, pot = 0, 0.0
    headsup = hero == "BTN/SB" or "BTN/SB:" in history
    commit = {"BTN/SB" if headsup else "SB": 0.5, "BB": 1.0}
    for t in history.split():
        if t == "/":
            pot += sum(commit.values())
            commit, street = {}, street + 1
            continue
        pos, a = t.split(":", 1)
        k = ACT[a[0]]
        level = max(commit.values(), default=0.0)
        size, frac = 0.0, 0.0
        if k in (4, 5):
            size = float(a[1:])
            before = pot + sum(commit.values())
            frac = (size - commit.get(pos, 0.0)) / before if before > 0 else 0.0
            commit[pos] = size
        elif k == 3:
            commit[pos] = level
        toks.append((POS.index(pos) + 1, k, min(street, 3), int(pos == hero)))
        amts.append((np.log1p(size), frac))
    T = np.zeros((L, 4), np.int8)
    A = np.zeros((L, 2), np.float32)
    toks, amts = toks[-L:], amts[-L:]
    if toks:
        T[L - len(toks):] = toks
        A[L - len(amts):] = amts
    return T, A


def tokenize(files: list[str], cutoff: str) -> dict:
    _, y, split, extra, _, _ = load_features(files, cutoff, "", extra_cols=("history", "position"))
    h = extra["history"].astype(str).to_numpy()
    p = extra["position"].astype(str).to_numpy()
    keys = np.char.add(np.char.add(h.astype(str), "|"), p.astype(str))
    uniq, inv = np.unique(keys, return_inverse=True)
    TT = np.zeros((len(uniq), L, 4), np.int8)
    AA = np.zeros((len(uniq), L, 2), np.float32)
    for i, k in enumerate(uniq):
        hs, ps = k.rsplit("|", 1)
        TT[i], AA[i] = parse(hs, ps)
    out = {}
    for s, name in enumerate(SPLITS):
        m = split == s
        out[name] = (TT[inv[m]], AA[inv[m]].astype(np.float16), y[m])
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--input", default="data/processed/decisions_v2")
    ap.add_argument("--features", default="data/processed/features_v4")
    ap.add_argument("--chunk-files", type=int, default=40)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--max-train", type=int, default=40_000_000)
    ap.add_argument("--limit-files", type=int, default=None)
    a = ap.parse_args()

    root = ROOT / a.features
    meta = json.loads((root / "meta.json").read_text())
    files = sorted(glob.glob(f"{ROOT / a.input}/*/*.parquet"))
    random.Random(meta["seed"]).shuffle(files)
    assert len(files) == meta["files"], (len(files), meta["files"])
    if a.limit_files:
        files = files[: a.limit_files]
    chunks = [files[i: i + a.chunk_files] for i in range(0, len(files), a.chunk_files)]
    ys = {s: np.memmap(root / f"{s}.y.i8", np.int8, "r") for s in SPLITS}
    fh = {s: (open(root / f"{s}.tok.i8", "wb"), open(root / f"{s}.amt.f16", "wb")) for s in SPLITS}
    counts = dict.fromkeys(SPLITS, 0)
    t0 = time.time()
    with ProcessPoolExecutor(max_workers=a.workers) as pool:
        wave = a.workers * 2
        for w in range(0, len(chunks), wave):
            part = chunks[w: w + wave]
            for res in pool.map(tokenize, part, [meta["cutoff"]] * len(part)):
                for s in SPLITS:
                    T, A, y = res[s]
                    if s == "train":
                        room = a.max_train - counts[s]
                        T, A, y = T[:room], A[:room], y[:room]
                    n = counts[s]
                    if not np.array_equal(ys[s][n:n + len(y)], y):
                        sys.exit(f"row order differs from {a.features} in {s} at rows {n}-{n + len(y)}")
                    fh[s][0].write(T.tobytes())
                    fh[s][1].write(A.tobytes())
                    counts[s] += len(y)
            print(f"  {min(w + wave, len(chunks))}/{len(chunks)} chunks | train {counts['train']:,} "
                  f"val {counts['val']:,} test {counts['test']:,} | {time.time() - t0:.0f}s", flush=True)
    for f1, f2 in fh.values():
        f1.close(); f2.close()
    (root / "tokens.json").write_text(json.dumps({"L": L, "positions": POS, "actions": ACT, "rows": counts,
                                                  "max_train": a.max_train}, indent=2))
    print("Done.", counts)


if __name__ == "__main__":
    main()
