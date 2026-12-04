"""Slice analysis and calibration of a trained main model on the test split (no retraining).

    python scripts/eval_main.py --model models/main_10M --out reports/eval

For each slice: rows, log loss and accuracy of the model and of the lookup-table
baseline (street x facing x position x raises, fit on the first 5M train rows exactly
as train_main.py does). Also predicted vs actual action frequencies and per-class
reliability tables. Writes CSVs and summary.md.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from poker_player.features import ACTION_CLASSES  # noqa: E402
from train_main import open_split, table_baseline  # noqa: E402

DEPTH_BINS = [0, 20, 40, 80, 120, 175, 250, np.inf]
DEPTH_LABELS = ["<20", "20-40", "40-80", "80-120", "120-175", "175-250", "250+"]
EPS = 1e-15


def row_logloss(p: np.ndarray, y: np.ndarray) -> np.ndarray:
    return -np.log(np.clip(p[np.arange(len(y)), y], EPS, 1.0))


def slice_table(name: str, key: pd.Series, y, ll_m, ll_b, hit_m, hit_b, order=None) -> pd.DataFrame:
    df = pd.DataFrame({"key": key.to_numpy(), "ll_m": ll_m, "ll_b": ll_b, "hit_m": hit_m, "hit_b": hit_b})
    g = df.groupby("key", observed=True, dropna=False)
    t = pd.DataFrame({
        "rows": g.size(),
        "logloss_model": g["ll_m"].mean(), "logloss_table": g["ll_b"].mean(),
        "acc_model": g["hit_m"].mean(), "acc_table": g["hit_b"].mean(),
    })
    t["ll_gain"] = t["logloss_table"] - t["logloss_model"]              # >0: model better
    t["ll_gain_pct"] = t["ll_gain"] / t["logloss_table"] * 100
    t["acc_gain_pts"] = (t["acc_model"] - t["acc_table"]) * 100
    t["share_of_model_loss_pct"] = g["ll_m"].sum() / ll_m.sum() * 100   # where the remaining loss lives
    if order is not None:
        t = t.reindex([o for o in order if o in t.index] + [i for i in t.index if i not in order])
    t.insert(0, "slice", name)
    t.index.name = "value"
    return t.reset_index()


def md(df: pd.DataFrame, floatfmt: dict | None = None) -> str:
    floatfmt = floatfmt or {}
    head = list(df.columns)
    lines = ["| " + " | ".join(head) + " |", "|" + "---|" * len(head)]
    for r in df.itertuples(index=False):
        cells = []
        for c, v in zip(head, r):
            if isinstance(v, (float, np.floating)):
                cells.append(format(v, floatfmt.get(c, ".4f")))
            elif isinstance(v, (int, np.integer)):
                cells.append(f"{v:,}")
            else:
                cells.append(str(v))
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", default="models/main_10M")
    ap.add_argument("--features", default="data/processed/features_v2")
    ap.add_argument("--out", default="reports/eval")
    ap.add_argument("--threads", type=int, default=12)
    args = ap.parse_args()

    mdir, root, out = Path(args.model), Path(args.features), Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    mmeta = json.loads((mdir / "meta.json").read_text())
    margs = mmeta["args"]
    meta = json.loads((root / "meta.json").read_text())
    cols, cats = meta["columns"], meta["categories"]
    assert cols == mmeta["features"], "feature store columns differ from the model's"
    C = {c: i for i, c in enumerate(cols)}
    k = len(cols)

    Xtr, ytr_mm, ntr = open_split(root, "train", k, meta["rows"]["train"], margs["max_rows"] or None)
    Xte, yte, nte = open_split(root, "test", k, meta["rows"]["test"], margs["test_rows"])
    Xte, yte = np.asarray(Xte[:nte]), np.asarray(yte[:nte]).astype(np.int64)
    print(f"test rows {nte:,}", flush=True)

    model = lgb.Booster(model_file=str(mdir / "model.txt"))
    p = model.predict(Xte, num_threads=args.threads)

    # ---- lookup-table baseline, identical to train_main.py
    street = Xte[:, C["street"]].astype(int)
    facing = Xte[:, C["facing_bet"]].astype(int)
    pos = np.nan_to_num(Xte[:, C["position"]], nan=-1).astype(int)
    raises = np.minimum(Xte[:, C["raises_this_street"]], 3).astype(int)
    nb = min(ntr, 5_000_000)
    Xb = np.asarray(Xtr[:nb][:, [C[c] for c in ["street", "facing_bet", "position", "raises_this_street"]]])
    ytr = np.asarray(ytr_mm[:nb])

    def key(s, f, po, r):
        return [f"{a}|{b}|{c}|{d}" for a, b, c, d in zip(s, f, po, r)]

    key_tr = key(Xb[:, 0].astype(int), Xb[:, 1].astype(int), np.nan_to_num(Xb[:, 2], nan=-1).astype(int),
                 np.minimum(Xb[:, 3], 3).astype(int))
    tab = table_baseline(pd.Series(key_tr), ytr, key(street, facing, pos, raises))

    ll_m, ll_b = row_logloss(p, yte), row_logloss(tab, yte)
    hit_m, hit_b = (p.argmax(1) == yte).astype(float), (tab.argmax(1) == yte).astype(float)
    overall = {"rows": int(nte), "logloss_model": ll_m.mean(), "logloss_table": ll_b.mean(),
               "acc_model": hit_m.mean(), "acc_table": hit_b.mean()}
    print(overall, flush=True)

    # ---- slice keys
    def cat(col):
        codes = Xte[:, C[col]]
        names = np.array(cats[col] + ["missing"], dtype=object)
        return pd.Series(names[np.where(np.isnan(codes), len(cats[col]), np.nan_to_num(codes)).astype(int)])

    street_s = cat("street")
    phase = np.where(street == 0, "preflop", "postflop")
    # Pot type from raises preflop: preflop decisions count raises so far, postflop the preflop total.
    pf_raises = Xte[:, C["preflop_raises"]]
    pot = pd.Series(np.select([pf_raises == 0, pf_raises == 1], ["unraised/limped", "single-raised"], "3-bet+"))
    pot_type = pd.Series(phase) + " / " + pot
    eff = Xte[:, C["eff_stack_bb"]]
    depth = pd.Series(pd.cut(eff, DEPTH_BINS, labels=DEPTH_LABELS, right=False)).astype(object).fillna("unknown (iPoker)")
    nplayers = pd.Series(Xte[:, C["num_players"]].astype(int))

    slices = [
        ("street", street_s, cats["street"]),
        ("position", cat("position"), cats["position"]),
        ("stakes", cat("stakes"), cats["stakes"]),
        ("pot_type", pot_type, [f"{a} / {b}" for a in ["preflop", "postflop"]
                                for b in ["unraised/limped", "single-raised", "3-bet+"]]),
        ("stack_depth_bb", depth, DEPTH_LABELS + ["unknown (iPoker)"]),
        ("num_players", nplayers, sorted(nplayers.unique())),
        ("site (extra)", cat("site"), cats["site"]),
    ]
    tables = [slice_table(n, s, yte, ll_m, ll_b, hit_m, hit_b, order=o) for n, s, o in slices]
    allslices = pd.concat(tables, ignore_index=True)
    allslices.to_csv(out / "slices.csv", index=False)

    # ---- predicted vs actual frequencies
    def freq_table(keys: list[pd.Series], names: list[str]) -> pd.DataFrame:
        df = pd.DataFrame({n: k.to_numpy() for n, k in zip(names, keys)})
        for j, c in enumerate(ACTION_CLASSES):
            df[f"actual_{c}"] = (yte == j).astype(float)
            df[f"pred_{c}"] = p[:, j]
        g = df.groupby(names, observed=True, sort=False)
        t = g.mean()
        t.insert(0, "rows", g.size())
        for c in ACTION_CLASSES:
            t[f"diff_{c}_pts"] = (t[f"pred_{c}"] - t[f"actual_{c}"]) * 100
        return t.reset_index()

    facing_s = pd.Series(np.where(facing == 1, "facing bet", "no bet"))
    f_street = freq_table([street_s], ["street"]).set_index("street").reindex(cats["street"]).reset_index()
    f_street_facing = freq_table([street_s, facing_s], ["street", "facing"]).sort_values(
        ["street", "facing"], key=lambda s: s.map({n: i for i, n in enumerate(cats["street"])}) if s.name == "street" else s)
    f_street.to_csv(out / "freq_by_street.csv", index=False)
    f_street_facing.to_csv(out / "freq_by_street_facing.csv", index=False)

    # ---- reliability: per class, 10 bins of predicted probability
    rel = []
    for j, c in enumerate(ACTION_CLASSES):
        b = np.minimum((p[:, j] * 10).astype(int), 9)
        for i in range(10):
            m = b == i
            if m.any():
                rel.append({"class": c, "bin": f"{i / 10:.1f}-{(i + 1) / 10:.1f}", "rows": int(m.sum()),
                            "mean_pred": p[m, j].mean(), "actual": (yte[m] == j).mean()})
    rel = pd.DataFrame(rel)
    rel["gap_pts"] = (rel["mean_pred"] - rel["actual"]) * 100
    rel.to_csv(out / "reliability.csv", index=False)
    ece = rel.assign(w=rel["rows"] * (rel["mean_pred"] - rel["actual"]).abs()).groupby("class")["w"].sum() / nte

    (out / "overall.json").write_text(json.dumps(
        {**overall, "ece_by_class": ece.to_dict(), "model": str(mdir)}, indent=2, default=float))

    # ---- report
    show = ["value", "rows", "logloss_model", "logloss_table", "ll_gain_pct", "acc_model", "acc_table",
            "acc_gain_pts", "share_of_model_loss_pct"]
    fmt = {"ll_gain_pct": ".1f", "acc_gain_pts": ".1f", "share_of_model_loss_pct": ".1f",
           "acc_model": ".3f", "acc_table": ".3f"}
    L = [f"# Main model evaluation: `{mdir}` on test ({nte:,} rows)", "",
         "Baseline = lookup table by street x facing x position x raises (first 5M train rows, as in train_main.py).",
         "`ll_gain_pct` = how much lower the model's log loss is than the table's (higher = model helps more).",
         "`share_of_model_loss_pct` = share of the model's total test log loss in this slice.", "",
         f"**Overall:** log loss model {overall['logloss_model']:.4f} vs table {overall['logloss_table']:.4f}; "
         f"accuracy {overall['acc_model']:.3f} vs {overall['acc_table']:.3f}.", ""]
    for n, t in zip([s[0] for s in slices], tables):
        L += [f"## By {n}", "", md(t[show], fmt), ""]
    fcols = ["rows"] + [f"{a}_{c}" for c in ACTION_CLASSES for a in ("actual", "pred")] + \
            [f"diff_{c}_pts" for c in ACTION_CLASSES]
    ffmt = {c: ".3f" for c in fcols} | {f"diff_{c}_pts": "+.2f" for c in ACTION_CLASSES}
    L += ["## Predicted vs actual action frequency by street", "", md(f_street[["street"] + fcols], ffmt), ""]
    L += ["## ... by street x facing a bet", "", md(f_street_facing[["street", "facing"] + fcols], ffmt), ""]
    L += ["## Reliability (per class, 10 bins of predicted probability)", "",
          "ECE (weighted mean |pred - actual|): " + ", ".join(f"{c} {ece[c] * 100:.2f} pts" for c in ACTION_CLASSES), "",
          md(rel, {"mean_pred": ".3f", "actual": ".3f", "gap_pts": "+.2f"}), ""]
    (out / "summary.md").write_text("\n".join(L))
    print(f"saved to {out}/")


if __name__ == "__main__":
    main()
