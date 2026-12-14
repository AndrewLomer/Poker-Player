"""Step 3 diagnostics (synthetic showdown hiding). Where do showdown-model winners lose hand-reading accuracy? Per-trajectory gains for several models on full ABS
val+test, cached, then paired differences vs A broken down by group."""
import json
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "scripts"))
from train_traj import Split, evaluate  # noqa: E402

from poker_player.combos import hand_ranks  # noqa: E402
from poker_player.nets import Prep  # noqa: E402
from poker_player.trajnet import TrajNet  # noqa: E402

CACHE = ROOT / "logs" / "syn_diag_cache"
CACHE.mkdir(parents=True, exist_ok=True)
MODELS = dict(arg.split("=", 1) for arg in sys.argv[1:]) or {
    "A": "models/syn_full", "A2": "models/syn_full_s1", "B": "models/syn_hide_naive",
    "C": "models/syn_hide_sd", "C2": "models/syn_hide_sd_s1"}


def gains(name, path, split):
    f = CACHE / f"{name}_{split}.npy"
    if f.exists():
        return np.load(f)
    import lightgbm as lgb
    meta = json.loads((ROOT / path / "meta.json").read_text()); args = meta["args"]
    root = ROOT / "data/processed/traj_abs_full"
    dmeta = json.loads((root / "meta.json").read_text())
    prep = Prep.from_state(meta["prep"])
    main_b = lgb.Booster(model_file=str(ROOT / args["main"] / "model.txt"))
    D = Split(root, split, dmeta, prep, 0, args["seed"], main=main_b if args.get("main_offset") else None)
    model = TrajNet(meta["n_num"], prep.cat_sizes, args["hidden"], args["layers"], args["width"],
                    sizes=args.get("sizes", False)).cuda()
    model.load_state_dict(torch.load(ROOT / path / "model.pt")); model.eval()
    ev = evaluate(model, D, "cuda", None)
    g = ev["true_lp"] - ev["prior_lp"]
    np.save(f, g)
    return g


def meta_arrays(split):
    full, hide = ROOT / "data/processed/traj_abs_full", ROOT / "data/processed/traj_abs_hide"
    rd = lambda r, k, t: np.fromfile(r / f"{split}.{k}", t)  # noqa: E731
    start = rd(full, "start.i64", np.int64)
    m = dict(sd=rd(full, "sd.i8", np.int8), cond=rd(full, "cond.i8", np.int8), combo=rd(full, "combo.i16", np.int16),
             combo_h=rd(hide, "combo.i16", np.int16), dead=rd(full, "dead.i64", np.int64),
             dead_h=rd(hide, "dead.i64", np.int64), n=np.diff(start),
             fb=rd(full, "fboard.i8", np.int8).reshape(-1, 5))
    # winner's made category on the final board (complete boards only)
    cat = np.full(len(m["sd"]), -1)
    ok = (m["combo"] >= 0) & (m["fb"] >= 0).all(1)
    idx = np.flatnonzero(ok)
    for i in range(0, len(idx), 4096):
        j = idx[i:i + 4096]
        R, _ = hand_ranks(torch.as_tensor(m["fb"][j].astype(np.int64)))
        cat[j] = (R[torch.arange(len(j)), torch.as_tensor(m["combo"][j].astype(np.int64))] // 13 ** 5).numpy()
    m["cat"] = cat
    m["opp_hidden"] = m["dead"] != m["dead_h"]        # some other player's showdown cards were hidden
    return m


def main():
    G = {n: [] for n in MODELS}
    M = []
    for split in ["val", "test"]:
        for n, p in MODELS.items():
            G[n].append(gains(n, p, split))
        M.append(meta_arrays(split))
    G = {n: np.concatenate(v) for n, v in G.items()}
    M = {k: np.concatenate([m[k] for m in M]) for k in M[0]}
    win = (M["sd"] == 1) & (M["combo"] >= 0)
    lose = (M["sd"] == 2) & (M["combo"] >= 0)
    ref = G["A"]
    groups = {
        "winners all": win,
        "winners, opponent hidden in hide data": win & M["opp_hidden"],
        "winners, opponent shown": win & ~M["opp_hidden"],
        **{f"winners, cond {c}": win & (M["cond"] == c) for c in range(3)},
        **{f"winners, {k} decisions": win & (np.minimum(M["n"], 4) == k) for k in [1, 2, 3, 4]},
        **{f"winners, category {c}": win & (M["cat"] == c) for c in range(9)},
        "losers all": lose,
        "losers, shown in hide data": lose & (M["combo_h"] >= 0),
        "losers, hidden in hide data": lose & (M["combo_h"] < 0),
    }
    names = [n for n in MODELS if n != "A"]
    print(f"{'group':42s} {'n':>6s} " + " ".join(f"{n + ' - A':>17s}" for n in names))
    for gname, m in groups.items():
        m = m & ~np.isnan(ref)
        if m.sum() < 30:
            continue
        cells = []
        for n in names:
            d = (G[n] - ref)[m]
            cells.append(f"{d.mean():+.4f} +-{1.96 * d.std(ddof=1) / np.sqrt(len(d)):.4f}")
        print(f"{gname:42s} {m.sum():6d} " + " ".join(f"{c:>17s}" for c in cells))


if __name__ == "__main__":
    main()
