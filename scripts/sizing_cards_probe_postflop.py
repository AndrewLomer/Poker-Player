"""Probe for card-dependent POSTFLOP sizing: how much does hand strength tell us about the bet/raise size?

    python scripts/sizing_cards_probe_postflop.py --out models/sizing_cards_post_probe

Data: data/processed/sizing_v3 (= sizing_v2 + poker_player.handstrength.HS_COLS), postflop bet/raise rows whose
cards were shown. Same rows, two LightGBM models: (a) public features only (the 78 sizing_v2 columns),
(b) + hand strength (HS_COLS) + preflop hand-class features. sizing_v2 (all rows, no cards) is scored too.
NAIVE: postflop showdown selection is strong and depends on cards AND size (a big bluff that gets folded to is
never shown), so (b) describes shown hands, not all hands. Use it to see how much signal the cards carry.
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

from poker_player.handstrength import HS_COLS  # noqa: E402
from poker_player.sizing import ALLIN, CARD_COLS, POST_BET, PREFLOP, SIZE_CLASSES, card_features, context, renormalize  # noqa: E402

BET_MID = np.array([0.33, 0.5, 0.7, 1.0, 1.5])     # rough pot fraction per postflop bet bucket


def load_shown_postflop(root: Path, split: str, cols: list[str], n: int, limit: int | None, chunk=2_000_000):
    X = np.memmap(root / f"{split}.X.f32", np.float32, "r", shape=(n, len(cols)))
    cls = np.fromfile(root / f"{split}.cls.i16", np.int16)
    size = np.fromfile(root / f"{split}.size.i8", np.int8)
    st = cols.index("street")
    xs, cs, ys, got = [], [], [], 0
    for i in range(0, n, chunk):
        x = np.asarray(X[i:i + chunk])
        m = (x[:, st] > 0) & (cls[i:i + chunk] >= 0)
        xs.append(x[m]); cs.append(cls[i:i + chunk][m]); ys.append(size[i:i + chunk][m])
        got += int(m.sum())
        if limit and got >= limit:
            break
    x, c, y = np.concatenate(xs), np.concatenate(cs).astype(np.int64), np.concatenate(ys).astype(np.int64)
    return (x[:limit], c[:limit], y[:limit]) if limit else (x, c, y)


def score(P, y) -> dict:
    p = P[np.arange(len(y)), y]
    return {"logloss": float(-np.log(np.clip(p, 1e-12, 1)).mean()), "acc": float((P.argmax(1) == y).mean()),
            "within_1": float(neighbors_ok(P.argmax(1), y).mean())}


def hand_group(H: pd.DataFrame) -> np.ndarray:
    cat, pk = H["hs_cat"].to_numpy(), H["hs_pair_kind"].to_numpy()
    draw = (H["hs_flush_draw"] > 0) | (H["hs_straight_outs"] >= 2)
    own_pair = pk > 0
    g = np.full(len(H), "other", object)
    g[(cat <= 1) & ~own_pair & ~draw] = "air (no pair, no draw)"
    g[(cat <= 1) & ~own_pair & draw] = "draw, no pair"
    g[(cat == 1) & np.isin(pk, [3, 4, 5])] = "weak pair (2nd or lower)"
    g[(cat == 1) & (pk == 2)] = "top pair"
    g[(cat == 1) & (pk == 1)] = "overpair"
    g[(cat == 2) & (H["hs_improves"] > 0)] = "two pair"
    g[(cat == 3) & (H["hs_improves"] > 0)] = "set / trips"
    g[(cat >= 4) & (H["hs_improves"] > 0)] = "straight or better"
    return g


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", default="data/processed/sizing_v3")
    ap.add_argument("--base-model", default="models/sizing_v2")
    ap.add_argument("--max-rows", type=int, default=5_000_000)
    ap.add_argument("--threads", type=int, default=10)
    ap.add_argument("--out", default="models/sizing_cards_post_probe")
    args = ap.parse_args()
    t0 = time.time()
    root, out = Path(args.data), Path(args.out)
    meta = json.loads((root / "meta.json").read_text())
    cols, cats = meta["columns"], meta["categories"]
    pub_k = len(cols) - len(HS_COLS)
    assert cols[pub_k:] == HS_COLS
    tr = load_shown_postflop(root, "train", cols, meta["rows"]["train"], args.max_rows)
    va = load_shown_postflop(root, "val", cols, meta["rows"]["val"], None)
    te = load_shown_postflop(root, "test", cols, meta["rows"]["test"], None)
    print(f"shown postflop bets/raises: train {len(tr[2]):,} | val {len(va[2]):,} | test {len(te[2]):,} | "
          f"{time.time() - t0:.0f}s", flush=True)

    params = dict(objective="multiclass", num_class=len(SIZE_CLASSES), learning_rate=0.1, num_leaves=127,
                  min_data_in_leaf=200, feature_fraction=0.9, bagging_fraction=0.8, bagging_freq=1,
                  num_threads=args.threads, verbose=-1, seed=0)
    out.mkdir(parents=True, exist_ok=True)
    ctx = context(np.zeros(len(te[2]), bool), te[0][:, cols.index("facing_bet")] > 0)
    models, preds = {}, {}
    for name, with_cards in [("public", False), ("cards", True)]:
        def mat(d, with_cards=with_cards):
            return np.hstack([d[0], card_features(d[1])]) if with_cards else d[0][:, :pub_k]
        fn = (cols + CARD_COLS) if with_cards else cols[:pub_k]
        cf = list(cats) + (["hand_class"] if with_cards else [])
        dtr = lgb.Dataset(mat(tr), tr[2], feature_name=fn, categorical_feature=cf)
        dva = lgb.Dataset(mat(va), va[2], reference=dtr, feature_name=fn, categorical_feature=cf)
        m = lgb.train(params, dtr, 2000, valid_sets=[dva], valid_names=["val"],
                      callbacks=[lgb.early_stopping(50), lgb.log_evaluation(100)])
        m.save_model(str(out / f"{name}.txt"), num_iteration=m.best_iteration)
        models[name] = m
        preds[name] = renormalize(m.predict(mat(te), num_iteration=m.best_iteration), ctx)
        print(f"{name}: {m.best_iteration} rounds | {time.time() - t0:.0f}s", flush=True)
    base = lgb.Booster(model_file=str(Path(args.base_model) / "model.txt"))
    preds["sizing_v2 (all rows)"] = renormalize(base.predict(te[0][:, :pub_k]), ctx)

    y = te[2]
    street = te[0][:, cols.index("street")].astype(int)
    allin = y == ALLIN
    rows = []
    slices = [("all shown", np.ones(len(y), bool)), ("flop", street == 1), ("turn", street == 2),
              ("river", street == 3), ("bet (not facing)", ctx == 1), ("raise (facing a bet)", ctx == 2),
              ("not all-in", ~allin)]
    for sl, m in slices:
        for name, P in preds.items():
            rows.append({"slice": sl, "model": name, "rows": int(m.sum()), **score(P[m], y[m])})
    S = pd.DataFrame(rows)

    # bet size profile by hand group (bets, not raises; non-all-in), per street
    H = pd.DataFrame(te[0][:, pub_k:], columns=HS_COLS)
    grp = hand_group(H)
    a, b = len(PREFLOP), len(PREFLOP) + len(POST_BET)
    prof = []
    for s_i, s_name in [(1, "flop"), (3, "river")]:
        for g in ["air (no pair, no draw)", "draw, no pair", "weak pair (2nd or lower)", "top pair", "overpair",
                  "two pair", "set / trips", "straight or better"]:
            m = (grp == g) & (ctx == 1) & (street == s_i)
            if m.sum() < 50:
                continue
            na = m & ~allin
            act = np.bincount(y[na] - a, minlength=len(POST_BET))[:len(POST_BET)] / max(na.sum(), 1)
            r = {"street": s_name, "hands": g, "rows": int(m.sum()), "actual frac": float(act @ BET_MID)}
            for name in ["cards", "public"]:
                p = preds[name][na][:, a:b]
                r[f"{name} frac"] = float((p / p.sum(1, keepdims=True) @ BET_MID).mean())
            r["actual overbet+allin %"] = float(100 * ((y[m] == b - 1) | (y[m] == ALLIN)).mean())
            r["cards overbet+allin %"] = float(100 * (preds["cards"][m][:, [b - 1, ALLIN]].sum(1)).mean())
            prof.append(r)
    Pf = pd.DataFrame(prof)
    imp = pd.Series(models["cards"].feature_importance("gain"), index=models["cards"].feature_name())
    imp = (imp / imp.sum()).sort_values(ascending=False).head(15)

    (out / "metrics.json").write_text(S.to_json(orient="records", indent=2))
    (out / "meta.json").write_text(json.dumps({"columns": cols, "public_columns": cols[:pub_k], "card_cols": CARD_COLS,
                                               "categories": cats, "args": vars(args)}, indent=2))

    def block(df):
        return "```\n" + df.round(4).to_string(index=False) + "\n```"
    L = [f"# Card-dependent postflop sizing probe `{out}`", "",
         f"Shown postflop bets/raises only (naive: showdown selection not corrected). Test rows {len(y):,}.", "",
         "## Log loss / accuracy on shown test rows", "", block(S), "",
         "## Bet size (pot fraction, non-all-in) and overbet/all-in share by hand group: shown bets", "", block(Pf), "",
         "## Card model: top features (gain share)", "", block(imp.rename("gain").reset_index()), ""]
    (ROOT / "reports" / "sizing" / f"{out.name}.md").write_text("\n".join(L))
    print("\n".join(L))
    print(f"done in {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
