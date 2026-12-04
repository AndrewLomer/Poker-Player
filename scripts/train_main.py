"""Train the main (no-cards) model: P(fold / call / raise | public state).

    python scripts/build_features.py            # once, after build_decisions.py
    python scripts/train_main.py --max-rows 10000000

Split (never by random row; assigned in build_features.py):
  train = players in buckets 20-99, dates <= cutoff
  val   = players in buckets 10-19, dates  > cutoff   (early stopping)
  test  = players in buckets  0-9,  dates  > cutoff   (reported once)

Memory: the train features stay on disk (np.memmap) and are streamed into
LightGBM in batches through lgb.Sequence, so only LightGBM's binned copy
(~1 byte per feature per row) plus its gradient buffers live in RAM.
--max-rows takes the first N train rows (a random sample of files).
--val-rows / --test-rows cap the evaluation sets.
"""

from __future__ import annotations

import argparse
import json
import resource
import sys
import time
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, log_loss

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from poker_player.features import ACTION_CLASSES  # noqa: E402


def gb(nbytes: float) -> str:
    return f"{nbytes / 1e9:.2f} GB"


def peak_rss() -> str:
    return gb(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024)


class MemmapRows(lgb.Sequence):
    """Rows [0, n) of an on-disk float32 matrix, read in batches by LightGBM."""

    def __init__(self, arr: np.ndarray, n: int, batch_size: int = 1 << 18):
        self.arr, self.n, self.batch_size = arr, n, batch_size

    def __getitem__(self, idx):
        if isinstance(idx, slice):
            start, stop, step = idx.indices(self.n)
            return np.asarray(self.arr[start:stop:step], dtype=np.float64)  # LightGBM wants float64
        if isinstance(idx, (int, np.integer)):
            return np.asarray(self.arr[idx], dtype=np.float64)
        return np.asarray(self.arr[np.sort(np.asarray(idx))], dtype=np.float64)

    def __len__(self):
        return self.n


def open_split(root: Path, name: str, n_cols: int, n_rows: int, limit: int | None):
    X = np.memmap(root / f"{name}.X.f32", dtype=np.float32, mode="r", shape=(n_rows, n_cols))
    y = np.memmap(root / f"{name}.y.i8", dtype=np.int8, mode="r", shape=(n_rows,))
    n = min(limit, n_rows) if limit else n_rows
    return X, y, n


def table_baseline(key_tr, y_tr, key_te) -> np.ndarray:
    """Frequency lookup (with +1 smoothing) by a coarse spot key; prior if unseen."""
    counts = pd.crosstab(key_tr, y_tr).reindex(columns=range(3), fill_value=0) + 1.0
    probs = counts.div(counts.sum(axis=1), axis=0)
    prior = np.bincount(y_tr, minlength=3) / len(y_tr)
    out = probs.reindex(key_te).to_numpy(copy=True)
    out[np.isnan(out).any(axis=1)] = prior
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--features", default="data/processed/features_v2")
    ap.add_argument("--max-rows", type=int, default=3_000_000, help="train rows to use (0 = all)")
    ap.add_argument("--val-rows", type=int, default=2_000_000)
    ap.add_argument("--test-rows", type=int, default=5_000_000)
    ap.add_argument("--rounds", type=int, default=3000)
    ap.add_argument("--learning-rate", type=float, default=0.1)
    ap.add_argument("--num-leaves", type=int, default=255)
    ap.add_argument("--min-data-in-leaf", type=int, default=200)
    ap.add_argument("--threads", type=int, default=8)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="models/main")
    args = ap.parse_args()

    t0 = time.time()
    root = Path(args.features)
    meta = json.loads((root / "meta.json").read_text())
    cols, cats = meta["columns"], meta["categories"]
    cat_idx = [cols.index(c) for c in cats]
    k = len(cols)

    Xtr, ytr_mm, ntr = open_split(root, "train", k, meta["rows"]["train"], args.max_rows or None)
    Xva, yva, nva = open_split(root, "val", k, meta["rows"]["val"], args.val_rows)
    Xte, yte, nte = open_split(root, "test", k, meta["rows"]["test"], args.test_rows)
    ytr = np.asarray(ytr_mm[:ntr])
    Xva, yva = np.asarray(Xva[:nva]), np.asarray(yva[:nva])
    Xte, yte = np.asarray(Xte[:nte]), np.asarray(yte[:nte])
    print(f"feature store: {meta['decisions_read']:,} decisions read | available train {meta['rows']['train']:,} "
          f"val {meta['rows']['val']:,} test {meta['rows']['test']:,}")
    print(f"using train {ntr:,} (on disk, {gb(ntr * k * 4)} raw) | val {nva:,} ({gb(Xva.nbytes)} in RAM) "
          f"| test {nte:,} ({gb(Xte.nbytes)} in RAM) | {k} features")
    print("train class mix:", {c: f"{v:.1%}" for c, v in zip(ACTION_CLASSES, np.bincount(ytr, minlength=3) / ntr)})

    params = dict(
        objective="multiclass", num_class=3, learning_rate=args.learning_rate, num_leaves=args.num_leaves,
        min_data_in_leaf=args.min_data_in_leaf, feature_fraction=0.9, bagging_fraction=0.8, bagging_freq=1,
        max_bin=255, num_threads=args.threads, verbose=-1, seed=args.seed,
    )
    dtr = lgb.Dataset(MemmapRows(Xtr, ntr), ytr, feature_name=cols, categorical_feature=cat_idx,
                      params={"max_bin": 255, "verbose": -1}, free_raw_data=True)
    dtr.construct()
    print(f"binned train dataset built | peak RSS so far {peak_rss()} | {time.time() - t0:.0f}s", flush=True)
    dva = lgb.Dataset(Xva, yva, reference=dtr, feature_name=cols, categorical_feature=cat_idx)

    model = lgb.train(
        params, dtr, num_boost_round=args.rounds, valid_sets=[dva], valid_names=["val"],
        callbacks=[lgb.early_stopping(50), lgb.log_evaluation(50)],
    )
    print(f"trained {model.best_iteration} rounds | peak RSS {peak_rss()} | {time.time() - t0:.0f}s", flush=True)

    # ---- test: unseen players, later dates
    p = model.predict(Xte, num_iteration=model.best_iteration)
    street = Xte[:, cols.index("street")].astype(int)
    facing = Xte[:, cols.index("facing_bet")].astype(int)
    pos = np.nan_to_num(Xte[:, cols.index("position")], nan=-1).astype(int)
    raises = np.minimum(Xte[:, cols.index("raises_this_street")], 3).astype(int)

    # Lookup-table baseline from (up to) 5M train rows.
    nb = min(ntr, 5_000_000)
    Xb = np.asarray(Xtr[:nb][:, [cols.index(c) for c in ["street", "facing_bet", "position", "raises_this_street"]]])
    def key(s, f, po, r):
        return [f"{a}|{b}|{c}|{d}" for a, b, c, d in zip(s, f, po, r)]
    key_tr = key(Xb[:, 0].astype(int), Xb[:, 1].astype(int), np.nan_to_num(Xb[:, 2], nan=-1).astype(int),
                 np.minimum(Xb[:, 3], 3).astype(int))
    tab = table_baseline(pd.Series(key_tr), ytr[:nb], key(street, facing, pos, raises))
    prior = np.tile(np.bincount(ytr, minlength=3) / ntr, (nte, 1))

    metrics = {
        "rows": {"train": int(ntr), "val": int(nva), "test": int(nte)},
        "best_iteration": model.best_iteration,
        "peak_rss_gb": round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024 / 1e9, 2),
        "test_logloss": {
            "model": log_loss(yte, p, labels=[0, 1, 2]),
            "table_street_pos_facing_raises": log_loss(yte, tab, labels=[0, 1, 2]),
            "class_prior": log_loss(yte, prior, labels=[0, 1, 2]),
        },
        "test_accuracy": {
            "model": accuracy_score(yte, p.argmax(1)),
            "table_street_pos_facing_raises": accuracy_score(yte, tab.argmax(1)),
        },
    }

    street_names = cats["street"]
    rows = []
    for s in range(len(street_names)):
        for f in (0, 1):
            m = (street == s) & (facing == f)
            if not m.any():
                continue
            actual = np.bincount(yte[m], minlength=3) / m.sum()
            pred = p[m].mean(0)
            rows.append({"street": street_names[s], "facing_bet": bool(f), "n": int(m.sum()),
                         **{f"actual_{c}": round(a, 3) for c, a in zip(ACTION_CLASSES, actual)},
                         **{f"pred_{c}": round(q, 3) for c, q in zip(ACTION_CLASSES, pred)}})
    freq = pd.DataFrame(rows)
    imp = pd.Series(model.feature_importance("gain"), index=model.feature_name()).sort_values(ascending=False)

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    model.save_model(str(out / "model.txt"), num_iteration=model.best_iteration)
    (out / "metrics.json").write_text(json.dumps(metrics, indent=2))
    (out / "meta.json").write_text(json.dumps({
        "classes": ACTION_CLASSES, "features": cols, "categories": cats,
        "note": "category features are passed as integer codes into the lists above",
        "args": vars(args),
    }, indent=2))
    freq.to_csv(out / "test_frequencies.csv", index=False)

    print(json.dumps(metrics, indent=2))
    print("\nTest set: actual vs predicted action frequencies\n" + freq.to_string(index=False))
    print("\nTop features (gain share)\n" + (imp / imp.sum()).head(15).round(3).to_string())
    print(f"\nsaved to {out}/ | total {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
