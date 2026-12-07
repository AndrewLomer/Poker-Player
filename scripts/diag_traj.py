"""Diagnostics for a trained latent-card trajectory model: predicted vs actual action rates on val, by street and
spot, for the trajectory model and the main model.   python scripts/diag_traj.py --model models/traj_v5_mono"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "scripts"))
from poker_player.nets import Prep  # noqa: E402
from poker_player.trajnet import TrajNet  # noqa: E402
from train_traj import Split, evaluate  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="models/traj_v5_mono")
    ap.add_argument("--split", default="val")
    ap.add_argument("--n", type=int, default=300_000)
    ap.add_argument("--data", default="", help="trajectory data dir (default: the model's training data)")
    a = ap.parse_args()
    import lightgbm as lgb
    meta = json.loads((Path(a.model) / "meta.json").read_text())
    args = meta["args"]
    root = Path(a.data or args["data"])
    dmeta = json.loads((root / "meta.json").read_text())
    prep = Prep.from_state(meta["prep"])
    main_b = lgb.Booster(model_file=str(ROOT / args["main"] / "model.txt"))
    D = Split(root, a.split, dmeta, prep, a.n, args["seed"], keep_raw=True,
              main=main_b if args.get("main_offset") else None)
    model = TrajNet(meta["n_num"], prep.cat_sizes, args["hidden"], args["layers"], args["width"],
                    sizes=args.get("sizes", False)).cuda()
    model.load_state_dict(torch.load(Path(a.model) / "model.pt")); model.eval()
    ev = evaluate(model, D, "cuda", None)
    cols = dmeta["columns"]
    X = D.raw
    mp = main_b.predict(X[:, :len(main_b.feature_name())])
    street = X[:, cols.index("street")].astype(int)
    facing = X[:, cols.index("facing_bet")] > 0
    first = np.zeros(len(D.y), bool); first[D.start[:-1]] = True
    shown_dec = np.repeat(D.combo >= 0, D.len)
    rows = []
    for s in range(4):
        for f in [False, True]:
            for sh_name, sh in [("all", np.ones(len(D.y), bool))]:
                m = (street == s) & (facing == f) & sh
                if m.sum() < 100:
                    continue
                act = np.bincount(D.y[m], minlength=3) / m.sum()
                r = {"street": ["pre", "flop", "turn", "river"][s], "facing": f, "rows": int(m.sum())}
                for j, nm in enumerate(["fold", "call", "raise"]):
                    r[f"{nm} act"] = act[j]; r[f"{nm} traj"] = ev["pred"][m, j].mean(); r[f"{nm} main"] = mp[m, j].mean()
                ll = lambda p: -np.log(np.clip(p[np.arange(m.sum()), D.y[m]], 1e-12, 1)).mean()  # noqa: E731
                r["ll traj"], r["ll main"] = ll(ev["pred"][m]), ll(mp[m])
                rows.append(r)
    for nm, m in [("ALL", np.ones(len(D.y), bool))] + [(f"street {s}", street == s) for s in range(4)]:
        ll = lambda p: -np.log(np.clip(p[np.arange(m.sum()), D.y[m]], 1e-12, 1)).mean()  # noqa: E731
        print(f"{nm}: rows {m.sum()} traj {ll(ev['pred'][m]):.4f} main {ll(mp[m]):.4f} change {100 * (ll(ev['pred'][m]) / ll(mp[m]) - 1):+.2f}%")
    sh = ~np.isnan(ev["true_lp"])
    print(f"hand reading: {sh.sum()} shown, info gained {(ev['true_lp'] - ev['prior_lp'])[sh].mean():.3f} nats")
    df = pd.DataFrame(rows)
    pd.set_option("display.width", 250)
    print(df.round(4).to_string(index=False))
    # by number of earlier own decisions in the hand
    k = np.arange(len(D.y)) - np.repeat(D.start[:-1], D.len)
    for s in range(1, 4):
        for kk in [0, 1, 2, 3]:
            m = (street == s) & (np.minimum(k, 3) == kk)
            if m.sum() < 200:
                continue
            ll = lambda p: -np.log(np.clip(p[np.arange(m.sum()), D.y[m]], 1e-12, 1)).mean()  # noqa: E731
            print(f"street {s} earlier own decisions {kk}{'+' if kk == 3 else ''}: rows {m.sum():7d} traj {ll(ev['pred'][m]):.4f} main {ll(mp[m]):.4f}")


if __name__ == "__main__":
    main()
