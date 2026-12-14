"""Compare trajectory models per site on a data set built with site.i8 (scripts/build_traj_data.py).

Predictive action log loss P(a_t | x_t, the player's earlier actions this hand), cards unknown, vs the main model, by
site and street. It does not depend on which hands were shown, so it is unbiased on PS/FTP/IPN too. Hand reading on
shown hands (log posterior of the true combo minus the prior) is also given; on PS/FTP/IPN shown hands are a
selected sample (losers often hidden), so it only compares models there.

python scripts/eval_traj_sites.py --models v7=models/traj_v7_river new=models/traj_v8_all --n 150000
"""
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
from train_traj import Split, evaluate  # noqa: E402

from poker_player.nets import Prep  # noqa: E402
from poker_player.trajnet import TrajNet  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="+", required=True, help="NAME=path ...")
    ap.add_argument("--data", default="data/processed/traj_all2")
    ap.add_argument("--split", default="test")
    ap.add_argument("--n", type=int, default=150_000, help="trajectories per site")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="reports/traj/sites.md")
    a = ap.parse_args()
    import lightgbm as lgb

    root = ROOT / a.data
    dmeta = json.loads((root / "meta.json").read_text())
    cols, S = dmeta["columns"], dmeta["sites_index"]
    site = np.fromfile(root / f"{a.split}.site.i8", np.int8)
    rng = np.random.default_rng(a.seed)
    picks = {}
    for k, nm in enumerate(S):
        idx = np.flatnonzero(site == k)
        if len(idx):
            picks[nm] = np.sort(rng.choice(idx, min(a.n, len(idx)), replace=False))
    rows = []
    for spec in a.models:
        name, path = spec.split("=", 1)
        meta = json.loads((ROOT / path / "meta.json").read_text())
        args = meta["args"]
        prep = Prep.from_state(meta["prep"])
        main_b = lgb.Booster(model_file=str(ROOT / args["main"] / "model.txt"))
        sizer = (lgb.Booster(model_file=str(ROOT / args.get("sizer", "models/sizing_v2") / "model.txt"))
                 if args.get("sizes") else None)
        model = TrajNet(meta["n_num"], prep.cat_sizes, args["hidden"], args["layers"], args["width"],
                    sizes=args.get("sizes", False)).cuda()
        model.load_state_dict(torch.load(ROOT / path / "model.pt", map_location="cuda"))
        for nm, pick in picks.items():
            D = Split(root, a.split, dmeta, prep, 0, 0, keep_raw=True,
                      main=main_b if args.get("main_offset") else None, pick=pick, sizer=sizer)
            ev = evaluate(model, D, "cuda", None)
            mp = main_b.predict(D.raw[:, :len(main_b.feature_name())], num_threads=10)
            y = D.y
            lt = -np.log(np.clip(ev["pred"][np.arange(len(y)), y], 1e-12, 1))
            lm = -np.log(np.clip(mp[np.arange(len(y)), y], 1e-12, 1))
            street = D.raw[:, cols.index("street")].astype(int)
            g = ev["true_lp"] - ev["prior_lp"]
            r = {"model": name, "site": nm, "decisions": len(y), "loss": lt.mean(), "main": lm.mean(),
                 "all %": 100 * (lt.mean() / lm.mean() - 1)}
            for s, sn in enumerate(["pre", "flop", "turn", "river"]):
                m = street == s
                r[f"{sn} %"] = 100 * (lt[m].mean() / lm[m].mean() - 1)
            sm = ~np.isnan(ev["size_ll"])
            if sm.any():                       # predictive size loss (cards marginalised) vs the size model alone
                r["size loss"], r["sizer"] = ev["size_ll"][sm].mean(), ev["size_base"][sm].mean()
                r["size %"] = 100 * (r["size loss"] / r["sizer"] - 1)
                for s_, sn in enumerate(["pre", "flop", "turn", "river"]):
                    m = sm & (street == s_)
                    r[f"size {sn} %"] = 100 * (ev["size_ll"][m].mean() / ev["size_base"][m].mean() - 1)
            r["hand reading"] = np.nanmean(g)
            r["shown"] = int((~np.isnan(g)).sum())
            rows.append(r)
            print({k: (round(v, 4) if isinstance(v, float) else v) for k, v in r.items()}, flush=True)
            del D
    df = pd.DataFrame(rows)
    names = [s.split("=", 1)[0] for s in a.models]
    lines = [f"# Trajectory models by site ({a.split}, {a.data}, up to {a.n:,} trajectories per site)", "",
             "Predictive action log loss, change vs the main model in % (negative = better). Hand reading = nats "
             "gained on the true combo of shown hands (selected sample on PS/FTP/IPN: compare models only).", ""]
    cols_ = ["all %", "pre %", "flop %", "turn %", "river %", "hand reading"]
    cols_ += [c for c in ["size loss", "sizer", "size %", "size pre %", "size flop %", "size turn %", "size river %"]
              if c in df]
    for col in cols_:
        t = df.pivot(index="site", columns="model", values=col).reindex(columns=names)
        lines += [f"## {col}", "", "```", t.round(4).to_string(), "```", ""]
    # decision-weighted mean over sites
    w = df.pivot(index="site", columns="model", values="decisions")[names]
    tot = {n: (df[df.model == n]["loss"] * df[df.model == n]["decisions"]).sum() /
              df[df.model == n]["decisions"].sum() for n in names}
    main_tot = (df[df.model == names[0]]["main"] * df[df.model == names[0]]["decisions"]).sum() / w[names[0]].sum()
    lines += ["## All sites pooled", "", "```"] + [
        f"{n}: loss {tot[n]:.5f} vs main {main_tot:.5f} ({100 * (tot[n] / main_tot - 1):+.3f}%)" for n in names] + ["```"]
    out = ROOT / a.out
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("\n".join(lines))
    print("\n".join(lines))


if __name__ == "__main__":
    main()
