"""Step 3 diagnostics (synthetic showdown hiding). Card-conditional action loss -log pi(a_t | true combo, x_t) on shown trajectories, C/B/A2/C2 minus A, by street x
action (val + test pooled), paired +- 1.96 SE."""
import json
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "scripts"))
import lightgbm as lgb
from synthetic_check import card_cond_loss
from train_traj import Split

from poker_player.nets import Prep
from poker_player.trajnet import TrajNet

CACHE = ROOT / "logs" / "syn_diag_cache"
MODELS = {"A": "models/syn_full", "A2": "models/syn_full_s1", "B": "models/syn_hide_naive", "C": "models/syn_hide_sd",
          "C2": "models/syn_hide_sd_s1"}
root = ROOT / "data/processed/traj_abs_full"
dmeta = json.loads((root / "meta.json").read_text()); cols = dmeta["columns"]
CACHE.mkdir(parents=True, exist_ok=True)
L, info = {n: [] for n in MODELS}, []
for split in ["val", "test"]:
    for n, p in MODELS.items():
        f = CACHE / f"cc_{n}_{split}.npy"
        meta = json.loads((ROOT / p / "meta.json").read_text()); args = meta["args"]
        prep = Prep.from_state(meta["prep"])
        need_raw = not info or len(info) < (2 if split == "test" else 1)
        if f.exists() and not need_raw:
            L[n].append(np.load(f)); continue
        main_b = lgb.Booster(model_file=str(ROOT / args["main"] / "model.txt"))
        D = Split(root, split, dmeta, prep, 0, args["seed"], keep_raw=need_raw, main=main_b)
        if need_raw:
            info.append(dict(street=D.raw[:, cols.index("street")].astype(int), y=D.y.copy(),
                             facing=D.raw[:, cols.index("facing_bet")] > 0, sd=np.repeat(D.sd, D.len)))
        if f.exists():
            L[n].append(np.load(f)); continue
        model = TrajNet(meta["n_num"], prep.cat_sizes, args["hidden"], args["layers"], args["width"],
                    sizes=args.get("sizes", False)).cuda()
        model.load_state_dict(torch.load(ROOT / p / "model.pt")); model.eval()
        cc = card_cond_loss(model, D, "cuda"); np.save(f, cc); L[n].append(cc)
L = {n: np.concatenate(v) for n, v in L.items()}
I = {k: np.concatenate([d[k] for d in info]) for k in info[0]}
ok = ~np.isnan(L["A"])
names = ["A2", "B", "C", "C2"]
print(f"{'decisions':34s} {'n':>6s} {'A loss':>7s} " + " ".join(f"{n + ' - A':>17s}" for n in names))
def row(lbl, m):
    m = m & ok
    if m.sum() < 50: return
    cells = []
    for n in names:
        d = (L[n] - L["A"])[m]
        cells.append(f"{d.mean():+.4f} +-{1.96 * d.std(ddof=1) / np.sqrt(len(d)):.4f}")
    print(f"{lbl:34s} {m.sum():6d} {L['A'][m].mean():7.4f} " + " ".join(f"{c:>17s}" for c in cells))
row("all", ok)
for s, sn in enumerate(["pre", "flop", "turn", "river"]):
    row(sn, I["street"] == s)
    for fc in [False, True]:
        for a, an in enumerate(["fold", "call", "raise"]):
            row(f"  {sn} {'facing' if fc else 'not facing'} {an}", (I["street"] == s) & (I["facing"] == fc) & (I["y"] == a))
for sdv, nm in [(1, "winners"), (2, "losers")]:
    for s, sn in enumerate(["pre", "flop", "turn", "river"]):
        row(f"{nm} {sn}", (I["sd"] == sdv) & (I["street"] == s))
