"""Probe for card-dependent preflop sizing: how much does the hand class tell us about the raise size?

    python scripts/sizing_cards_probe.py --out models/sizing_cards_probe

Data: data/processed/sizing_v2, preflop bet/raise rows whose cards were shown (cls >= 0, ~16% of preflop
raises). Same rows, two LightGBM models: (a) public features only, (b) + hand class features (class id,
pair, suited, high/low rank, preflop equity vs random). The gap (a) -> (b) is what the cards add.
sizing_v2 (trained on ALL rows, no cards) is also scored on these rows: the gap sizing_v2 -> (a) shows how
much showdown selection shifts the size distribution (shown raises are not a random sample).
NAIVE: P(size | cards, x, shown) is not P(size | cards, x) when showing depends on size and cards.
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
sys.path.insert(0, str(ROOT / "scripts"))

from train_sizing import neighbors_ok  # noqa: E402

from poker_player.cards import CLASS_NAMES  # noqa: E402
from poker_player.sizing import CARD_COLS, PREFLOP, SIZE_CLASSES, card_features, context, renormalize  # noqa: E402


def load_shown_preflop(root: Path, split: str, cols: list[str], n: int, limit: int | None, chunk=2_000_000):
    k = len(cols)
    X = np.memmap(root / f"{split}.X.f32", np.float32, "r", shape=(n, k))
    cls = np.fromfile(root / f"{split}.cls.i16", np.int16)
    size = np.fromfile(root / f"{split}.size.i8", np.int8)
    st = cols.index("street")
    xs, cs, ys = [], [], []
    got = 0
    for i in range(0, n, chunk):
        x = np.asarray(X[i:i + chunk])
        m = (x[:, st] == 0) & (cls[i:i + chunk] >= 0)
        xs.append(x[m]); cs.append(cls[i:i + chunk][m]); ys.append(size[i:i + chunk][m])
        got += int(m.sum())
        if limit and got >= limit:
            break
    x, c, y = np.concatenate(xs), np.concatenate(cs).astype(np.int64), np.concatenate(ys).astype(np.int64)
    if limit:
        x, c, y = x[:limit], c[:limit], y[:limit]
    return x, c, y


def score(P, y) -> dict:
    p = P[np.arange(len(y)), y]
    return {"logloss": float(-np.log(np.clip(p, 1e-12, 1)).mean()), "acc": float((P.argmax(1) == y).mean()),
            "within_1": float(neighbors_ok(P.argmax(1), y).mean())}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", default="data/processed/sizing_v2")
    ap.add_argument("--base-model", default="models/sizing_v2")
    ap.add_argument("--max-rows", type=int, default=4_000_000)
    ap.add_argument("--threads", type=int, default=10)
    ap.add_argument("--out", default="models/sizing_cards_probe")
    args = ap.parse_args()
    t0 = time.time()
    root, out = Path(args.data), Path(args.out)
    meta = json.loads((root / "meta.json").read_text())
    cols, cats = meta["columns"], meta["categories"]
    tr = load_shown_preflop(root, "train", cols, meta["rows"]["train"], args.max_rows)
    va = load_shown_preflop(root, "val", cols, meta["rows"]["val"], None)
    te = load_shown_preflop(root, "test", cols, meta["rows"]["test"], None)
    print(f"shown preflop raises: train {len(tr[2]):,} | val {len(va[2]):,} | test {len(te[2]):,} | "
          f"{time.time() - t0:.0f}s", flush=True)

    cat_names = list(cats)
    params = dict(objective="multiclass", num_class=len(SIZE_CLASSES), learning_rate=0.1, num_leaves=127,
                  min_data_in_leaf=200, feature_fraction=0.9, bagging_fraction=0.8, bagging_freq=1,
                  num_threads=args.threads, verbose=-1, seed=0)
    out.mkdir(parents=True, exist_ok=True)
    # what poker_player.models.CardSizer reads (the shipped models/sizing_cards_v1 is a copy of this folder)
    (out / "meta.json").write_text(json.dumps({
        "description": "Preflop card tilt for bet sizing: public.txt = P(size | x, shown) and cards.txt = "
                       "P(size | hand class, x, shown), both LightGBM on shown preflop bet/raise rows "
                       "(scripts/sizing_cards_probe.py). Used only as a ratio (poker_player.models.CardSizer).",
        "columns": cols, "categories": cats, "card_cols": CARD_COLS, "base": args.base_model,
        "args": vars(args)}, indent=2))
    models, preds = {}, {}
    ctx = context(np.ones(len(te[2]), bool), te[0][:, cols.index("facing_bet")] > 0)
    for name, with_cards in [("public", False), ("cards", True)]:
        def mat(d, with_cards=with_cards):
            return np.hstack([d[0], card_features(d[1])]) if with_cards else d[0]
        fn = cols + (CARD_COLS if with_cards else [])
        cf = cat_names + (["hand_class"] if with_cards else [])
        dtr = lgb.Dataset(mat(tr), tr[2], feature_name=fn, categorical_feature=cf)
        dva = lgb.Dataset(mat(va), va[2], reference=dtr, feature_name=fn, categorical_feature=cf)
        m = lgb.train(params, dtr, 2000, valid_sets=[dva], valid_names=["val"],
                      callbacks=[lgb.early_stopping(50), lgb.log_evaluation(100)])
        m.save_model(str(out / f"{name}.txt"), num_iteration=m.best_iteration)
        models[name] = m
        preds[name] = renormalize(m.predict(mat(te), num_iteration=m.best_iteration), ctx)
        print(f"{name}: {m.best_iteration} rounds | {time.time() - t0:.0f}s", flush=True)
    base = lgb.Booster(model_file=str(Path(args.base_model) / "model.txt"))
    preds["sizing_v2 (all rows)"] = renormalize(base.predict(te[0]), ctx)

    y, c = te[2], te[1]
    allin = y == SIZE_CLASSES.index("all-in")
    facing = te[0][:, cols.index("raises_this_street")]
    rows = []
    for sl, m in [("all shown", np.ones(len(y), bool)), ("open (no raise yet)", facing == 0),
                  ("3-bet", facing == 1), ("4-bet+", facing >= 2), ("not all-in", ~allin)]:
        for name, P in preds.items():
            rows.append({"slice": sl, "model": name, "rows": int(m.sum()), **score(P[m], y[m])})
    S = pd.DataFrame(rows)

    # size profile by hand group, opens only, non-all-in: actual vs card model vs public model
    groups = {"AA-QQ": ["AA", "KK", "QQ"], "JJ-99": ["JJ", "TT", "99"], "88-22": [f"{r}{r}" for r in "8765432"],
              "AK": ["AKs", "AKo"], "AQ-AJ": ["AQs", "AQo", "AJs", "AJo"], "suited connectors": ["T9s", "98s", "87s",
              "76s", "65s", "54s"], "weak offsuit": ["K7o", "Q6o", "J5o", "T6o", "95o", "84o"]}
    mid = np.array([1.75, 2.5, 3.0, 3.5, 4.0, 5.0])  # rough multiple per preflop bucket
    opens = (facing == 0) & ~allin
    prof = []
    for g, names in groups.items():
        m = opens & np.isin(np.array(CLASS_NAMES)[c], names)
        if m.sum() < 30:
            continue
        r = {"hands": g, "rows": int(m.sum())}
        act = np.bincount(y[m], minlength=len(SIZE_CLASSES))[:len(PREFLOP)] / m.sum()
        r["actual"] = float(act @ mid)
        for name in ["cards", "public"]:
            p = preds[name][m][:, :len(PREFLOP)]
            r[name] = float((p / p.sum(1, keepdims=True) @ mid).mean())
        r["actual_min_share"] = float(act[0])
        prof.append(r)
    Pf = pd.DataFrame(prof)
    imp = pd.Series(models["cards"].feature_importance("gain"), index=models["cards"].feature_name())
    imp = (imp / imp.sum()).sort_values(ascending=False).head(12)

    (out / "metrics.json").write_text(S.to_json(orient="records", indent=2))
    L = [f"# Card-dependent preflop sizing probe `{out}`", "",
         "Shown preflop raises only (naive: showdown selection not corrected). Test rows "
         f"{len(y):,}.", "", "## Log loss / accuracy on shown test rows", "",
         "```\n" + S.round(4).to_string(index=False) + "\n```", "",
         "## Average open size (x the bet faced) by hand group, unopened non-all-in opens", "",
         "```\n" + Pf.round(3).to_string(index=False) + "\n```", "", "## Card model: top features (gain share)", "",
         "```\n" + imp.round(3).rename("gain").reset_index().to_string(index=False) + "\n```", ""]
    (ROOT / "reports" / "sizing" / f"{out.name}.md").write_text("\n".join(L))
    print("\n".join(L))
    print(f"done in {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
