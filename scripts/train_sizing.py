"""Bet-size model (task 1.2): P(size bucket | public state, the player bets or raises).

    python scripts/build_card_data.py --mode sizing --output data/processed/sizing_v1   # once
    python scripts/train_sizing.py --max-rows 6000000 --out models/sizing_v1

Data: every bet/raise decision (features_v4 columns, same splits), label = poker_player.sizing bucket
(15 classes; which ones are possible depends on the context: preflop raise / postflop bet / postflop
raise; all-in always). LightGBM multiclass; at prediction the impossible classes are zeroed and the rest
renormalized. Baseline: lookup table by context x street x position x raises faced (+1 smoothing).
Combined with the main model, P(action, size | x) = P(raise | x) * P(size | x, raise).
Writes models/<out>/ and reports/sizing/<out name>.md.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from poker_player.sizing import (ALLIN, CONTEXTS, N_SIZES, POST_BET, PREFLOP, SIZE_CLASSES,  # noqa: E402
                                 context, renormalize)


def load(root: Path, split: str, k: int, n: int, limit: int | None = None) -> dict:
    m = min(limit, n) if limit else n
    X = np.memmap(root / f"{split}.X.f32", np.float32, "r", shape=(n, k))
    return {"X": np.asarray(X[:m]), "size": np.fromfile(root / f"{split}.size.i8", np.int8, count=m).astype(np.int64)}


def ctx_of(X, cols) -> np.ndarray:
    return context(X[:, cols.index("street")] == 0, X[:, cols.index("facing_bet")] > 0)


def table_probs(Xtr, ytr, Xte, cols) -> np.ndarray:
    def key(X):
        c = ctx_of(X, cols).astype(np.int64)
        s = X[:, cols.index("street")].astype(np.int64)
        pos = np.nan_to_num(X[:, cols.index("position")], nan=-1).astype(np.int64) + 1
        r = np.minimum(X[:, cols.index("raises_this_street")], 3).astype(np.int64)
        return ((c * 4 + s) * 20 + pos) * 4 + r
    ktr, kte = key(Xtr), key(Xte)
    n_keys = int(max(ktr.max(), kte.max())) + 1
    counts = np.zeros((n_keys, N_SIZES))
    np.add.at(counts, (ktr, ytr), 1.0)
    return renormalize(counts[kte] + 1.0, ctx_of(Xte, cols))


def neighbors_ok(pred, true) -> np.ndarray:
    """Same bucket, or the next bucket within the same context (all-in counts as next to the largest)."""
    groups = [list(range(len(PREFLOP))), list(range(len(PREFLOP), len(PREFLOP) + len(POST_BET))),
              list(range(len(PREFLOP) + len(POST_BET), ALLIN))]
    order = np.full(N_SIZES, -1)
    gid = np.full(N_SIZES, -1)
    for g, idx in enumerate(groups):
        order[idx] = np.arange(len(idx))
        gid[idx] = g
    p, t = np.asarray(pred), np.asarray(true)
    same = p == t
    adj = (gid[p] == gid[t]) & (np.abs(order[p] - order[t]) == 1) & (gid[p] >= 0)
    last = np.array([g[-1] for g in groups])
    near_allin = ((p == ALLIN) & np.isin(t, last)) | ((t == ALLIN) & np.isin(p, last))
    return same | adj | near_allin


def scores(P, y) -> dict:
    p = P[np.arange(len(y)), y]
    return {"rows": int(len(y)), "logloss": float(-np.log(np.clip(p, 1e-12, 1)).mean()),
            "acc": float((P.argmax(1) == y).mean()), "acc_within_1": float(neighbors_ok(P.argmax(1), y).mean())}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", default="data/processed/sizing_v1")
    ap.add_argument("--max-rows", type=int, default=6_000_000)
    ap.add_argument("--val-rows", type=int, default=1_000_000)
    ap.add_argument("--rounds", type=int, default=3000)
    ap.add_argument("--learning-rate", type=float, default=0.1)
    ap.add_argument("--num-leaves", type=int, default=255)
    ap.add_argument("--min-data-in-leaf", type=int, default=200)
    ap.add_argument("--threads", type=int, default=10)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="models/sizing_v1")
    args = ap.parse_args()
    t0 = time.time()
    root, out = Path(args.data), Path(args.out)
    meta = json.loads((root / "meta.json").read_text())
    cols, cats, k = meta["columns"], meta["categories"], len(meta["columns"])
    cat_idx = [cols.index(c) for c in cats]
    tr = load(root, "train", k, meta["rows"]["train"], args.max_rows)
    va = load(root, "val", k, meta["rows"]["val"], args.val_rows)
    te = load(root, "test", k, meta["rows"]["test"])
    print(f"rows: train {len(tr['size']):,} of {meta['rows']['train']:,} | val {len(va['size']):,} | "
          f"test {len(te['size']):,} | {time.time() - t0:.0f}s", flush=True)

    params = dict(objective="multiclass", num_class=N_SIZES, learning_rate=args.learning_rate,
                  num_leaves=args.num_leaves, min_data_in_leaf=args.min_data_in_leaf, feature_fraction=0.9,
                  bagging_fraction=0.8, bagging_freq=1, max_bin=255, num_threads=args.threads, verbose=-1,
                  seed=args.seed)
    dtr = lgb.Dataset(tr["X"], tr["size"], feature_name=cols, categorical_feature=cat_idx, free_raw_data=True)
    dva = lgb.Dataset(va["X"], va["size"], reference=dtr, feature_name=cols, categorical_feature=cat_idx)
    model = lgb.train(params, dtr, num_boost_round=args.rounds, valid_sets=[dva], valid_names=["val"],
                      callbacks=[lgb.early_stopping(50), lgb.log_evaluation(50)])
    print(f"trained {model.best_iteration} rounds | {time.time() - t0:.0f}s", flush=True)
    out.mkdir(parents=True, exist_ok=True)
    model.save_model(str(out / "model.txt"), num_iteration=model.best_iteration)

    # ---- test
    X, y = te["X"], te["size"]
    ctx = ctx_of(X, cols)
    P = renormalize(model.predict(X, num_iteration=model.best_iteration), ctx)
    nb = min(len(tr["size"]), 5_000_000)
    T = table_probs(tr["X"][:nb], tr["size"][:nb], X, cols)
    site = np.array(cats["site"])[X[:, cols.index("site")].astype(int)]
    stakes = np.array(cats["stakes"])[X[:, cols.index("stakes")].astype(int)]
    street = np.array(cats["street"])[X[:, cols.index("street")].astype(int)]
    rows = []
    for dim, vals in [("all", np.full(len(y), "all")), ("context", np.array(CONTEXTS)[ctx]), ("street", street),
                      ("site", site), ("stakes", stakes)]:
        for v in pd.unique(vals):
            m = vals == v
            a, b = scores(P[m], y[m]), scores(T[m], y[m])
            rows.append({"slice": dim, "value": v, "rows": a["rows"], "logloss_model": a["logloss"],
                         "logloss_table": b["logloss"], "acc_model": a["acc"], "acc_table": b["acc"],
                         "acc_within_1_model": a["acc_within_1"], "acc_within_1_table": b["acc_within_1"]})
    S = pd.DataFrame(rows)
    S["ll_gain_pct"] = 100 * (1 - S["logloss_model"] / S["logloss_table"])
    freq = []
    for c, name in enumerate(CONTEXTS):
        m = ctx == c
        act, pred = np.bincount(y[m], minlength=N_SIZES) / m.sum(), P[m].mean(0)
        for j in np.flatnonzero((act > 0) | (pred > 0.001)):
            freq.append({"context": name, "bucket": SIZE_CLASSES[j], "actual": act[j], "predicted": pred[j]})
    F = pd.DataFrame(freq)
    # calibration: expected calibration error over all (row, class) probabilities, 10 bins
    pr, hit = P.ravel(), (np.arange(N_SIZES)[None, :] == y[:, None]).ravel()
    bins = np.minimum((pr * 10).astype(int), 9)
    ece = float(sum(abs(pr[bins == b].mean() - hit[bins == b].mean()) * (bins == b).mean()
                    for b in range(10) if (bins == b).any()))
    imp = pd.Series(model.feature_importance("gain"), index=model.feature_name()).sort_values(ascending=False)
    imp = (imp / imp.sum()).head(15)

    metrics = {"rows": {"train": len(tr["size"]), "val": len(va["size"]), "test": len(y)},
               "best_iteration": model.best_iteration, "test": S[S.slice == "all"].iloc[0].to_dict(),
               "ece_pts": ece * 100, "seconds": round(time.time() - t0)}
    (out / "metrics.json").write_text(json.dumps(metrics, indent=2, default=float))
    (out / "meta.json").write_text(json.dumps({"classes": SIZE_CLASSES, "contexts": CONTEXTS, "features": cols,
                                               "categories": cats, "args": vars(args)}, indent=2))
    S.to_csv(out / "slices.csv", index=False)
    F.to_csv(out / "frequencies.csv", index=False)

    def md(df):
        return df.to_markdown(index=False, floatfmt=".4f") if hasattr(df, "to_markdown") and _has_tabulate() else \
            "```\n" + df.to_string(index=False) + "\n```"
    a = S[S.slice == "all"].iloc[0]
    L = [f"# Bet-size model `{out}`", "",
         f"Test: {int(a.rows):,} bets/raises. Log loss {a.logloss_model:.4f} vs lookup table {a.logloss_table:.4f} "
         f"({a.ll_gain_pct:.1f}% better); accuracy {a.acc_model:.1%} vs {a.acc_table:.1%}; within one bucket "
         f"{a.acc_within_1_model:.1%} vs {a.acc_within_1_table:.1%}. Calibration error {ece * 100:.2f} pts.", "",
         "## Slices", "", md(S.drop(columns=["slice"]).round(4)), "",
         "## Actual vs predicted bucket share per context (test)", "", md(F.round(4)), "",
         "## Top features (gain share)", "", md(imp.round(3).rename("gain").reset_index()), ""]
    rep = ROOT / "reports" / "sizing"
    rep.mkdir(parents=True, exist_ok=True)
    (rep / f"{out.name}.md").write_text("\n".join(L))
    print("\n".join(L))


def _has_tabulate() -> bool:
    try:
        import tabulate  # noqa: F401
        return True
    except ImportError:
        return False


if __name__ == "__main__":
    main()
