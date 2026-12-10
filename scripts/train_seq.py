"""Train the neural main model (poker_player/seqnet.py) on the features_v4 train prefix the LightGBM main model used,
and compare with it on the same test rows.

    python scripts/train_seq.py --out models/seq_A --no-seq                 # flat features only
    python scripts/train_seq.py --out models/seq_B                          # + action-history tokens
    python scripts/train_seq.py --out models/seq_C --main-offset            # + main model as a fixed offset

Needs {split}.tok.i8 / amt.f16 next to the features (scripts/build_seq_tokens.py). Train rows are read in chunks
(--chunk rows on the GPU at a time, shuffled within the chunk; rows on disk are in shuffled file order). The main
model's log-probabilities are cached next to the features ({split}.mainlp.f16, first rows only) for --main-offset
and for the comparison.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from poker_player.nets import Prep  # noqa: E402
from poker_player.seqnet import SeqNet  # noqa: E402

STREETS = ["preflop", "flop", "turn", "river"]


class Store:
    def __init__(self, root: Path, split: str, n: int, meta: dict, L: int, start: int = 0):
        self.k = len(meta["columns"])
        rows = meta["rows"][split]
        tok_rows = (root / f"{split}.tok.i8").stat().st_size // (L * 4)
        self.start = start
        if n and start + n > tok_rows:                     # tokens are built for a prefix (build_seq_tokens --max-train)
            raise SystemExit(f"{split}: asked for rows {start:,}..{start + n:,} but tokens exist for {tok_rows:,} "
                             f"rows; rebuild them with build_seq_tokens.py --max-train {start + n}")
        self.n = min(n or rows, rows - start, tok_rows - start)
        self.end = start + self.n
        self.X = np.memmap(root / f"{split}.X.f32", np.float32, "r", shape=(rows, self.k))
        self.y = np.memmap(root / f"{split}.y.i8", np.int8, "r", shape=(rows,))
        self.tok = np.memmap(root / f"{split}.tok.i8", np.int8, "r", shape=(tok_rows, L, 4))
        self.amt = np.memmap(root / f"{split}.amt.f16", np.float16, "r", shape=(tok_rows, L, 2))
        self.root, self.split = root, split

    def main_lp(self, booster, need: int) -> np.ndarray:
        """Main-model log-probabilities for the first `need` rows (cached on disk)."""
        f = self.root / f"{self.split}.mainlp.f16"
        have = f.stat().st_size // 6 if f.exists() else 0
        if have < need:
            with open(f, "ab") as fh:
                for i in range(have, need, 2_000_000):
                    j = min(i + 2_000_000, need)
                    p = booster.predict(np.asarray(self.X[i:j]), num_threads=16)
                    fh.write(np.log(np.clip(p, 1e-7, 1)).astype(np.float16).tobytes())
                    print(f"  main model {self.split} rows {j:,}/{need:,}", flush=True)
        return np.memmap(f, np.float16, "r", shape=(need, 3))

    def load(self, i: int, j: int, prep: Prep, dev: str, off=None) -> dict:
        num, cat = prep(np.asarray(self.X[i:j]))
        b = {"num": torch.from_numpy(num).to(dev, torch.bfloat16), "cat": torch.from_numpy(cat).to(dev),
             "tok": torch.from_numpy(np.asarray(self.tok[i:j])).to(dev),
             "amt": torch.from_numpy(np.asarray(self.amt[i:j])).to(dev),
             "y": torch.from_numpy(np.asarray(self.y[i:j]).astype(np.int64)).to(dev)}
        if off is not None:
            b["off"] = torch.from_numpy(np.asarray(off[i:j])).to(dev)
        return b


def run(model, b: dict, idx) -> torch.Tensor:
    return model(b["num"][idx], b["cat"][idx], b["tok"][idx], b["amt"][idx], b["off"][idx] if "off" in b else None)


@torch.no_grad()
def predict(model, S: Store, prep: Prep, dev: str, n: int, off=None, bs: int = 16384) -> np.ndarray:
    model.eval()
    out = np.zeros((n, 3), np.float32)
    for i in range(0, n, 1_000_000):
        j = min(i + 1_000_000, n)
        b = S.load(i, j, prep, dev, off)
        for k in range(0, j - i, bs):
            idx = torch.arange(k, min(k + bs, j - i), device=dev)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                out[i + k: i + k + len(idx)] = run(model, b, idx).float().cpu().numpy()
        del b
    model.train()
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--features", default="data/processed/features_v4")
    ap.add_argument("--main", default="models/main")
    ap.add_argument("--out", required=True)
    ap.add_argument("--train-rows", type=int, default=30_000_000)
    ap.add_argument("--train-start", type=int, default=0,
                    help="first train row; with --main-offset use rows the main model was NOT fit on (it used the "
                         "first 30M), or its in-sample predictions make the offset overconfident")
    ap.add_argument("--val-rows", type=int, default=500_000, help="monitoring rows")
    ap.add_argument("--test-rows", type=int, default=0, help="0 = all")
    ap.add_argument("--chunk", type=int, default=6_000_000)
    ap.add_argument("--epochs", type=float, default=1.0)
    ap.add_argument("--batch", type=int, default=4096)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--hidden", type=int, default=512)
    ap.add_argument("--layers", type=int, default=3)
    ap.add_argument("--d", type=int, default=64)
    ap.add_argument("--seq-layers", type=int, default=2)
    ap.add_argument("--no-seq", action="store_true")
    ap.add_argument("--main-offset", action="store_true")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    import lightgbm as lgb

    torch.manual_seed(a.seed)
    rng = np.random.default_rng(a.seed)
    dev = "cuda"
    root = ROOT / a.features
    meta = json.loads((root / "meta.json").read_text())
    L = json.loads((root / "tokens.json").read_text())["L"]
    cols = meta["columns"]
    tr = Store(root, "train", a.train_rows, meta, L, a.train_start)
    va, te = Store(root, "val", a.val_rows, meta, L), Store(root, "test", a.test_rows, meta, L)
    print(f"rows: train {tr.start:,}-{tr.end:,} val {va.n:,} test {te.n:,}", flush=True)
    prep = Prep(np.asarray(tr.X[tr.start:tr.start + 1_000_000]), cols, meta["categories"])
    booster = lgb.Booster(model_file=str(ROOT / a.main / "model.txt"))
    off = {s.split: s.main_lp(booster, s.end) for s in (tr, va, te)}
    use_off = lambda s: off[s.split] if a.main_offset else None  # noqa: E731
    n_num = len(prep.num_idx) + len(prep.miss_idx)
    model = SeqNet(n_num, prep.cat_sizes, a.hidden, a.layers, seq=not a.no_seq, d=a.d, seq_layers=a.seq_layers,
                   L=L).to(dev)
    print(f"parameters {sum(p.numel() for p in model.parameters()):,}", flush=True)
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=1e-4)
    total = int(a.epochs * tr.n) // a.batch
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: min(1, s / 500) * 0.5 * (1 + math.cos(math.pi * min(s, total) / total)))
    vb = va.load(0, va.n, prep, dev, use_off(va))
    y_va = vb["y"]

    def val_loss():
        model.eval()
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
            ls = [-run(model, vb, idx).float().gather(1, y_va[idx, None]).sum()
                  for idx in torch.arange(va.n, device=dev).split(16384)]
        model.train()
        return float(sum(ls)) / va.n

    main_va = float(-np.asarray(off["val"][: va.n], np.float32)[np.arange(va.n), np.asarray(va.y[: va.n])].mean())
    print(f"steps {total:,} | val main model {main_va:.4f}", flush=True)
    t0, step, hist, run_loss = time.time(), 0, [], []
    starts = list(range(tr.start, tr.end, a.chunk))
    while step < total:
        for c in rng.permutation(len(starts)):
            if step >= total:
                break
            i = starts[c]
            b = tr.load(i, min(i + a.chunk, tr.end), prep, dev, use_off(tr))
            perm = torch.randperm(len(b["y"]), device=dev)
            for idx in perm.split(a.batch):
                if step >= total:
                    break
                if len(idx) < a.batch // 2:
                    continue
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    loss = -run(model, b, idx).float().gather(1, b["y"][idx, None]).mean()
                opt.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step(); sched.step(); step += 1
                run_loss.append(float(loss))
                if step % 1000 == 0 or step == total:
                    v = val_loss()
                    hist.append({"step": step, "train": float(np.mean(run_loss)), "val": v})
                    run_loss = []
                    print(f"step {step}/{total} train {hist[-1]['train']:.4f} val {v:.4f} (main {main_va:.4f}) | "
                          f"{time.time() - t0:.0f}s", flush=True)
            del b
    out = ROOT / a.out
    out.mkdir(parents=True, exist_ok=True)
    torch.save(model.state_dict(), out / "model.pt")
    (out / "meta.json").write_text(json.dumps({"args": vars(a), "prep": prep.state(), "n_num": n_num, "L": L,
                                               "columns": cols, "history": hist}, indent=2))

    # test: every test row, vs the main model on the same rows
    lp = predict(model, te, prep, dev, te.n, use_off(te))
    y = np.asarray(te.y[: te.n]).astype(int)
    X = te.X
    lt = -lp[np.arange(te.n), y]
    lm = -np.asarray(off["test"][: te.n], np.float32)[np.arange(te.n), y]
    street = np.asarray(X[: te.n, cols.index("street")]).astype(int)
    facing = np.asarray(X[: te.n, cols.index("facing_bet")]) > 0
    site = np.asarray(X[: te.n, cols.index("site")]).astype(int)
    sites = meta["categories"]["site"]
    rows = [("all", np.ones(te.n, bool))]
    rows += [(s, street == k) for k, s in enumerate(STREETS)]
    rows += [(f"{s}, {'facing a bet' if f else 'not facing'}", (street == k) & (facing == f))
             for k, s in enumerate(STREETS) for f in (False, True)]
    rows += [(f"site {s}", site == k) for k, s in enumerate(sites)]
    tab = pd.DataFrame([{"slice": nm, "rows": int(m.sum()), "net": lt[m].mean(), "main": lm[m].mean(),
                         "change %": 100 * (lt[m].mean() / lm[m].mean() - 1),
                         "acc net": (lp[m].argmax(1) == y[m]).mean(),
                         "acc main": (np.asarray(off["test"][: te.n])[m].argmax(1) == y[m]).mean()}
                        for nm, m in rows if m.any()]).set_index("slice")
    d = lt - lm
    se = 1.96 * d.std(ddof=1) / math.sqrt(len(d))
    rep = [f"# Neural main model `{a.out}`", "",
           f"features {a.features} ({'flat + action tokens' if not a.no_seq else 'flat only'}"
           f"{', main model as offset' if a.main_offset else ''}); train rows {tr.start:,}-{tr.end:,} x {a.epochs} epochs "
           f"({total:,} steps, {(time.time() - t0) / 60:.0f} min); test {te.n:,} rows (all test rows).", "",
           f"Test log loss net {lt.mean():.5f} vs main model {lm.mean():.5f}: {d.mean():+.5f} +- {se:.5f} "
           f"(paired, 1.96 SE), {100 * (lt.mean() / lm.mean() - 1):+.3f}%.", "",
           "```", tab.to_string(float_format=lambda v: f"{v:.4f}"), "```", ""]
    (out / "report.md").write_text("\n".join(rep))
    (out / "eval.json").write_text(json.dumps({"test_net": float(lt.mean()), "test_main": float(lm.mean()),
                                               "diff": float(d.mean()), "diff_ci": float(se),
                                               "slices": tab.reset_index().to_dict("records")}, indent=2))
    print("\n".join(rep), flush=True)


if __name__ == "__main__":
    main()
