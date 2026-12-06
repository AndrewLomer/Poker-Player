"""Preflop card model: P(hand class | action, public state) from shown hands (naive, no bias fix yet).

    python scripts/train_cards.py --out models/cards_v1

Data: data/processed/cards_v1 (build_card_data.py). Inputs: the features_v3 columns plus the
action taken (check / call / raise); output: softmax over the 169 hand classes. Shown hands are a
biased sample (strong hands reach showdown more often), so this estimates P(class | action, spot,
shown). Reports test cross-entropy (nats) against two baselines: the dealing odds, and a lookup table
by position x action x raises faced.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from poker_player.cards import CLASS_PRIOR, N_CLASSES  # noqa: E402
from poker_player.nets import Prep  # noqa: E402,F401  (re-exported for older scripts)

SPLITS = ["train", "val", "test"]


def load(root: Path, split: str, k: int, n: int) -> dict:
    d = {"X": np.fromfile(root / f"{split}.X.f32", np.float32).reshape(n, k),
         "cls": np.fromfile(root / f"{split}.cls.i16", np.int16).astype(np.int64),
         "act": np.fromfile(root / f"{split}.act.i8", np.int8).astype(np.int64),
         "allin": np.fromfile(root / f"{split}.allin.i8", np.int8)}
    assert all(len(v) == n for v in d.values())
    return d


class CardNet(nn.Module):
    def __init__(self, n_num: int, cat_sizes: list[int], hidden: int = 512, layers: int = 3, emb: int = 8):
        super().__init__()
        self.embs = nn.ModuleList(nn.Embedding(s, emb) for s in cat_sizes)
        self.act_emb = nn.Embedding(3, 16)
        d_in = n_num + emb * len(cat_sizes) + 16
        blocks, d = [], d_in
        for _ in range(layers):
            blocks += [nn.Linear(d, hidden), nn.LayerNorm(hidden), nn.GELU(), nn.Dropout(0.1)]
            d = hidden
        self.body = nn.Sequential(*blocks)
        self.head = nn.Linear(hidden, N_CLASSES)

    def forward(self, num, cat, act):
        h = [num, self.act_emb(act)] + [e(cat[:, i]) for i, e in enumerate(self.embs)]
        return self.head(self.body(torch.cat(h, 1)))


def table_baseline(tr: dict, te: dict, cols: list[str], alpha: float = 1.0) -> np.ndarray:
    """P(class | position, action, raises faced), add-alpha smoothing toward the dealing odds."""
    def key(d):
        pos = np.nan_to_num(d["X"][:, cols.index("position")], nan=-1).astype(np.int64) + 1
        r = np.minimum(d["X"][:, cols.index("raises_this_street")], 3).astype(np.int64)
        return (pos * 4 + r) * 3 + d["act"]
    ktr, kte = key(tr), key(te)
    n_keys = int(max(ktr.max(), kte.max())) + 1
    counts = np.zeros((n_keys, N_CLASSES))
    np.add.at(counts, (ktr, tr["cls"]), 1.0)
    probs = (counts + alpha * N_CLASSES * CLASS_PRIOR) / (counts.sum(1, keepdims=True) + alpha * N_CLASSES)
    return probs[kte, te["cls"]]


@torch.no_grad()
def predict(model, prep, d, dev, bs=65536, act=None) -> np.ndarray:
    """Class probabilities for each row (act overrides the taken action)."""
    model.eval()
    out = []
    a = d["act"] if act is None else act
    for i in range(0, len(d["cls"]), bs):
        num, cat = prep(d["X"][i:i + bs])
        logits = model(torch.from_numpy(num).to(dev), torch.from_numpy(cat).to(dev),
                       torch.from_numpy(np.asarray(a[i:i + bs])).to(dev))
        out.append(torch.softmax(logits.float(), 1).cpu().numpy())
    return np.concatenate(out)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", default="data/processed/cards_v1")
    ap.add_argument("--out", default="models/cards_v1")
    ap.add_argument("--max-rows", type=int, default=0, help="train rows to use (0 = all)")
    ap.add_argument("--epochs", type=int, default=8)
    ap.add_argument("--batch", type=int, default=4096)
    ap.add_argument("--lr", type=float, default=2e-3)
    ap.add_argument("--hidden", type=int, default=512)
    ap.add_argument("--layers", type=int, default=3)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    t0 = time.time()
    root = Path(args.data)
    meta = json.loads((root / "meta.json").read_text())
    cols, cats, k = meta["columns"], meta["categories"], len(meta["columns"])
    D = {s: load(root, s, k, meta["rows"][s]) for s in SPLITS}
    if args.max_rows:
        D["train"] = {kk: v[: args.max_rows] for kk, v in D["train"].items()}
    ntr = len(D["train"]["cls"])
    print(f"rows: train {ntr:,} val {len(D['val']['cls']):,} test {len(D['test']['cls']):,}", flush=True)

    prep = Prep(D["train"]["X"][: min(ntr, 2_000_000)], cols, cats)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    num_tr, cat_tr = prep(D["train"]["X"])
    T = {"num": torch.from_numpy(num_tr).to(dev), "cat": torch.from_numpy(cat_tr).to(dev),
         "act": torch.from_numpy(D["train"]["act"]).to(dev), "cls": torch.from_numpy(D["train"]["cls"]).to(dev)}
    del num_tr, cat_tr
    model = CardNet(T["num"].shape[1], prep.cat_sizes, args.hidden, args.layers).to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    steps = args.epochs * (ntr // args.batch)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=args.lr, total_steps=steps, pct_start=0.1)
    lossf = nn.CrossEntropyLoss()

    def ce(d):
        p = predict(model, prep, d, dev)
        return float(-np.log(np.clip(p[np.arange(len(d["cls"])), d["cls"]], 1e-12, 1)).mean()), p

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    best, history = np.inf, []
    for ep in range(args.epochs):
        model.train()
        perm = torch.randperm(ntr, device=dev)
        tot = 0.0
        for b in range(ntr // args.batch):
            idx = perm[b * args.batch:(b + 1) * args.batch]
            with torch.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=dev == "cuda"):
                loss = lossf(model(T["num"][idx], T["cat"][idx], T["act"][idx]).float(), T["cls"][idx])
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            sched.step()
            tot += loss.item()
        val, _ = ce(D["val"])
        history.append({"epoch": ep + 1, "train_ce": tot / (ntr // args.batch), "val_ce": val})
        print(f"  epoch {ep + 1}: train {history[-1]['train_ce']:.4f} val {val:.4f} | {time.time() - t0:.0f}s", flush=True)
        if val < best:
            best = val
            torch.save(model.state_dict(), out / "model.pt")

    model.load_state_dict(torch.load(out / "model.pt"))
    te = D["test"]
    test_ce, p = ce(te)
    prior_ce = float(-np.log(CLASS_PRIOR[te["cls"]]).mean())
    table_ce = float(-np.log(table_baseline(D["train"], te, cols)).mean())
    by_act = {}
    for a, name in enumerate(["check", "call", "raise"]):
        m = te["act"] == a
        pm = p[m][np.arange(m.sum()), te["cls"][m]]
        by_act[name] = {"rows": int(m.sum()), "model": float(-np.log(pm).mean()),
                        "prior": float(-np.log(CLASS_PRIOR[te["cls"][m]]).mean()),
                        "table": float(-np.log(table_baseline(D["train"], {kk: v[m] for kk, v in te.items()}, cols)).mean())}
    metrics = {"rows": {s: len(D[s]["cls"]) for s in SPLITS}, "test_ce_nats": {
        "model": test_ce, "table_pos_act_raises": table_ce, "dealing_odds": prior_ce}, "by_action": by_act,
        "history": history, "seconds": round(time.time() - t0)}
    (out / "metrics.json").write_text(json.dumps(metrics, indent=2))
    (out / "meta.json").write_text(json.dumps({"columns": cols, "categories": cats, "args": vars(args),
                                               "prep": prep.state(), "n_num": T["num"].shape[1]}, indent=2))
    print(json.dumps({k: v for k, v in metrics.items() if k != "history"}, indent=2))


if __name__ == "__main__":
    main()
