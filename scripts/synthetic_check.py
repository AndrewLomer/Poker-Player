"""Step 3 of the PS/FTP showdown plan: does the showdown model recover the full-information fit?

Models trained identically on ABS (every showdown hand shown): A on the full data, B on data with losers hidden by
build_traj_data.SYN_RULE and the plain likelihood, C on the same hidden data with --showdown. All are scored on the
FULL ABS val/test split, so every showdown hand is visible:
  - predictive action loss (cards unknown) vs the main model, by street;
  - hand reading: log posterior of the true combo after the player's actions minus the prior (nats), for showdown
    winners, losers, and losers by situation (where hiding was card-dependent: river callers);
  - card-conditional action loss: -log pi(a_t | true combo, x_t) on decisions of shown trajectories;
  - for C, the learned ABS show rates next to the rule that generated the hiding.

python scripts/synthetic_check.py --models A=models/syn_full B=models/syn_hide_naive C=models/syn_hide_sd
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "scripts"))
from build_traj_data import SYN_RULE  # noqa: E402
from train_traj import Split, evaluate, traj_loss  # noqa: E402

from poker_player.nets import Prep  # noqa: E402
from poker_player.trajnet import ShowModel, TrajNet, combo_bits  # noqa: E402

COND = ["all-in before river", "river, last aggressor", "river, called"]


@torch.no_grad()
def card_cond_loss(model, D: Split, dev, bs=1024):
    """Per decision -log pi(a_t | true combo, x_t) for shown trajectories (NaN elsewhere)."""
    model.eval()
    bits = combo_bits(dev)
    out = np.full(len(D.y), np.nan)
    tids_all = np.flatnonzero(D.combo >= 0)
    for i in range(0, len(tids_all), bs):
        tids = tids_all[i:i + bs]
        b = D.batch(tids, dev)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            _, _, la, _, _ = traj_loss(model, b, bits)
        k = b["combo"][b["seg"]]
        out[b["idx"]] = -la.float().gather(1, k[:, None]).squeeze(1).cpu().numpy()
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="+", required=True, help="NAME=path ...")
    ap.add_argument("--data", default="data/processed/traj_abs_full")
    ap.add_argument("--split", default="val")
    ap.add_argument("--n", type=int, default=0, help="trajectories (0 = all)")
    ap.add_argument("--out", default="reports/traj/synthetic_check.md")
    a = ap.parse_args()
    import lightgbm as lgb

    dev = "cuda"
    root = ROOT / a.data
    dmeta = json.loads((root / "meta.json").read_text())
    cols = dmeta["columns"]
    lines = [f"# Synthetic showdown-hiding check ({a.split}, {a.data})", "",
             "Hiding rule on the training data of B and C (build_traj_data.SYN_RULE): " + json.dumps(SYN_RULE), ""]
    res, gains = {}, {}
    for spec in a.models:
        name, path = spec.split("=", 1)
        meta = json.loads((ROOT / path / "meta.json").read_text())
        args = meta["args"]
        prep = Prep.from_state(meta["prep"])
        main_b = lgb.Booster(model_file=str(ROOT / args["main"] / "model.txt"))
        D = Split(root, a.split, dmeta, prep, a.n, args["seed"], keep_raw=True,
                  main=main_b if args.get("main_offset") else None)
        model = TrajNet(meta["n_num"], prep.cat_sizes, args["hidden"], args["layers"], args["width"],
                    sizes=args.get("sizes", False)).to(dev)
        model.load_state_dict(torch.load(ROOT / path / "model.pt", map_location=dev))
        ev = evaluate(model, D, dev, None)
        cc = card_cond_loss(model, D, dev)
        mp = main_b.predict(D.raw[:, :len(main_b.feature_name())], num_threads=10)
        y = D.y
        street = D.raw[:, cols.index("street")].astype(int)
        r = {}
        ll_t = -np.log(np.clip(ev["pred"][np.arange(len(y)), y], 1e-12, 1))
        ll_m = -np.log(np.clip(mp[np.arange(len(y)), y], 1e-12, 1))
        r["predictive vs main %"] = 100 * (ll_t.mean() / ll_m.mean() - 1)
        for s, nm in enumerate(["pre", "flop", "turn", "river"]):
            m = street == s
            r[f"  {nm} %"] = 100 * (ll_t[m].mean() / ll_m[m].mean() - 1)
        gain = ev["true_lp"] - ev["prior_lp"]
        sd, cond = D.sd, D.cond
        sh = ~np.isnan(gain)
        r["hand reading, all shown"] = np.nanmean(gain[sh])
        r["  showdown winners"] = np.nanmean(gain[sh & (sd == 1)])
        r["  showdown losers"] = np.nanmean(gain[sh & (sd == 2)])
        for c in range(3):
            r[f"    losers, {COND[c]}"] = np.nanmean(gain[sh & (sd == 2) & (cond == c)])
        r["  shown without showdown"] = np.nanmean(gain[sh & (sd == 0)])
        dec_sd = np.repeat(sd, D.len)
        r["card-cond. action loss, shown"] = np.nanmean(cc)
        r["  winners"] = np.nanmean(cc[dec_sd == 1])
        r["  losers"] = np.nanmean(cc[dec_sd == 2])
        r["  losers, river"] = np.nanmean(cc[(dec_sd == 2) & (street == 3)])
        res[name] = r
        gains[name] = (gain, sd.copy(), cond.copy())
        print(name, {k: round(float(v), 4) for k, v in r.items()}, flush=True)
        sp = ROOT / path / "show.pt"
        if sp.exists():
            show = ShowModel()
            show.load_state_dict(torch.load(sp, map_location="cpu"))
            lines += [f"## {name}: learned ABS loser show rates vs the hiding rule", "",
                      "| situation | gap | learned | rule |", "|---|---|---|---|"]
            for c in range(3):
                al, be, ga = SYN_RULE[c]
                for gap in [0, 1, 2, 3, 5]:
                    s_true = 1 / (1 + math.exp(-(al + be * gap / 8 + ga * (gap == 0))))
                    s_hat = float(torch.sigmoid(show(torch.tensor([0]), torch.tensor([c]),
                                                     torch.tensor([[float(gap)]]), torch.tensor([[gap == 0]])))[0, 0])
                    lines.append(f"| {COND[c]} | {gap} | {s_hat:.3f} | {s_true:.3f} |")
            lines.append("")
    names = list(res)
    keys = list(res[names[0]])
    tab = ["| metric | " + " | ".join(names) + " |", "|---|" + "---|" * len(names)]
    for k in keys:
        tab.append(f"| {k} | " + " | ".join(f"{res[n][k]:.4f}" for n in names) + " |")
    # paired differences vs the first model (same trajectories): mean +- 1.96 SE
    ref = names[0]
    g0, sd0, c0 = gains[ref]
    groups = {"all shown": ~np.isnan(g0), "winners": sd0 == 1, "losers": sd0 == 2,
              "losers, river called": (sd0 == 2) & (c0 == 2)}
    dif = [f"| hand reading minus {ref} | " + " | ".join(names[1:]) + " |", "|---|" + "---|" * (len(names) - 1)]
    for gname, m in groups.items():
        cells = []
        for n in names[1:]:
            d = (gains[n][0] - g0)[m & ~np.isnan(g0)]
            cells.append(f"{d.mean():+.4f} +- {1.96 * d.std(ddof=1) / np.sqrt(len(d)):.4f}")
        dif.append(f"| {gname} | " + " | ".join(cells) + " |")
    lines = (lines[:4] + ["## Scores (higher hand reading = better; lower losses = better)", ""] + tab + [""]
             + ["## Paired differences in hand reading (same trajectories; +- 1.96 standard errors)", ""] + dif + [""]
             + lines[4:])
    out = ROOT / a.out
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("\n".join(lines))
    print("\n".join(lines))


if __name__ == "__main__":
    main()
