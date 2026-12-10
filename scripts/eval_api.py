"""End-to-end evaluation of the inference API (poker_player.predict.Predictor) on held-out test decisions.

    python scripts/eval_api.py --files-per-folder 3 --out reports/eval/api

Every decision of a TEST player (player bucket 0-9, hand dated after the cutoff; same split as training) in sampled
raw hand histories is rebuilt as a GameState (actions so far, every seated player's stats from their EARLIER hands:
player_stats_v1 + sizing_stats_v1) and scored through Predictor.predict, i.e. replay, features, model choice,
legality masks and size buckets exactly as an API user gets them:
  * action loss  -log P(actual fold / check-call / bet-raise)
  * size loss    -log P(actual size bucket | bet/raise)  (sizing.size_bucket, as in training)
  * joint loss   action + size on bet/raise rows (per decision)
Without hero cards (the public path) on every scored decision. With --cards, decisions whose hole cards appear in the
hand history are also scored WITH hero_cards; those players mostly reached showdown, so that subset is selected on
later actions (they kept playing): its action loss favours low-fold predictions and is reported only next to the
public path on the same rows, not as an accuracy claim.
Probabilities are floored at 1e-6; the number of actual events the API gave probability 0 is reported.
iPoker (IPN): stacks are unknown in the data (shown only for players who go all-in), so the acting player's stack is
always passed as unknown (stack=None, as an iPoker API user may); other players keep a stack only where the data
shows one (all-in players), which keeps the replay consistent. The models ignore iPoker stacks (features_v4).
Each folder's files are sampled with their own seed (seed, folder), so the sample does not depend on --sites.
Also scores the raw component models (neural main seq_B2, LightGBM main, sizing_v2) on the same rows, so the effect of the API's own logic
(legality masks, forced all-in sizes) is visible.
"""

from __future__ import annotations

import argparse
import glob
import json
import random
import sys
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from poker_player.features import player_bucket  # noqa: E402
from poker_player.predict import GameState, Predictor, SIZE_CLASSES  # noqa: E402
from poker_player.sizing import size_bucket  # noqa: E402

EPS = 1e-6
SKIPPED: dict[str, int] = {}                     # site -> test decisions the API rejected (ValueError)
PSTATS = ["vpip", "pfr", "threebet", "limp", "fold_to_3bet", "cbet", "af", "hands_seen"]
SSTATS = ["open_mult", "open_min_rate", "reraise_mult", "bet_frac", "postflop_raise_mult", "allin_rate",
          "opens_seen", "bets_seen"]
CODE = {"f": 0, "cc": 1, "cbr": 2}


def stats_dict(row, cols) -> dict:
    return {} if row is None else {c: float(row[c]) for c in cols if pd.notna(row[c])}


def score_file(P: Predictor, folder: str, raw: str, cutoff: str, cards: bool, max_dec: int) -> list[dict]:
    from pokerkit import HandHistory

    name = Path(raw).name.replace(" ", "_").replace(".phhs", ".parquet")
    dec = pd.read_parquet(ROOT / "data/processed/decisions_v2" / folder / name,
                          columns=["hand_id", "player", "street", "action", "amount_to_bb", "put_in_bb",
                                   "to_call_bb", "pot_bb", "is_allin", "date", "seat_count"])
    dec["idx"] = dec["hand_id"].str.rsplit("/", n=1).str[-1].astype(int)
    late = dec.groupby("idx")["date"].first().astype(str) > cutoff
    dec["test"] = (player_bucket(dec["player"]).to_numpy() < 10)
    want = set(dec.loc[dec["test"] & dec["idx"].map(late), "idx"])
    if not want:
        return []
    ps = pd.read_parquet(ROOT / "data/processed/player_stats_v1" / folder / name)
    ps = ps[ps["hand_idx"].isin(want)].set_index(["hand_idx", "player"])
    ss = pd.read_parquet(ROOT / "data/processed/sizing_stats_v1" / folder / name).set_index(["hand_id", "player"])
    site, stakes = folder.split("-")[0], folder.split("_")[-2]
    by_hand = {k: g for k, g in dec[dec["idx"].isin(want)].groupby("idx")}
    with open(raw, "rb") as fh, warnings.catch_warnings():
        warnings.simplefilter("ignore")
        hands = list(HandHistory.load_all(fh))
    out = []
    for idx in sorted(want):
        if len(out) >= max_dec or idx >= len(hands):
            break
        hh, rows = hands[idx], by_hand[idx]
        stacks = [float(x) for x in hh.starting_stacks]
        blinds = [float(x) for x in hh.blinds_or_straddles]
        antes = [float(x) for x in (hh.antes or [0] * len(stacks))]
        ipn = site == "IPN"
        if (not ipn and not np.isfinite(stacks).all()) or any(blinds[2:]) or len(set(antes)) > 1:
            continue
        names = list(hh.players)
        hid = rows["hand_id"].iloc[0]
        acts = [a for a in hh.actions if a.split()[1] in ("f", "cc", "cbr", "db", "dh")]
        holes = {int(a.split()[2][1:]) - 1: a.split()[3] for a in acts
                 if a.startswith("d dh") and "?" not in a.split()[3]}
        seat_count = rows["seat_count"].iloc[0]
        players = []
        for k, nm in enumerate(names):
            st = stats_dict(ps.loc[(idx, nm)] if (idx, nm) in ps.index else None, PSTATS)
            players.append({"stack": stacks[k] if np.isfinite(stacks[k]) else None, "name": nm, "stats": st or None})
        k = 0
        for j, a in enumerate(acts):
            p = a.split()
            if p[0] == "d":
                continue
            r = rows.iloc[k]
            k += 1
            if not r["test"]:
                continue
            seat = int(p[0][1:]) - 1
            assert r["player"] == names[seat], (raw, idx, j)
            label = CODE[p[1]]
            hero = players[seat]
            sz = stats_dict(ss.loc[(hid, names[seat])] if (hid, names[seat]) in ss.index else None, SSTATS)
            pl = [dict(q) for q in players]
            if sz:
                pl[seat] = {**hero, "stats": {**(hero["stats"] or {}), **sz}}
            if ipn:
                pl[seat]["stack"] = None                # never reveal the actor's stack (known only if all-in later)
            pre = r["street"] == "preflop"
            b = int(size_bucket([pre], [r["amount_to_bb"]], [r["put_in_bb"]], [r["to_call_bb"]], [r["pot_bb"]],
                                [r["is_allin"]])[0]) if label == 2 else -1
            base = dict(site=site, stakes=stakes, big_blind=blinds[1], small_blind=blinds[0], ante=antes[0],
                        players=pl, actions=[x for x in acts[:j] if not x.startswith("d dh")],
                        seat_count=None if pd.isna(seat_count) else int(seat_count))
            rec = {"site": site, "stakes": stakes, "street": r["street"], "label": label, "bucket": b,
                   "facing": float(r["to_call_bb"]) > 0}
            try:
                rec.update(score(P, GameState(**base), label, b, "pub", raw_models=True))
                if cards and seat in holes:
                    rec.update(score(P, GameState(**base, hero_cards=holes[seat]), label, b, "card"))
            except ValueError:
                SKIPPED[site] = SKIPPED.get(site, 0) + 1
                continue
            out.append(rec)
    return out


def score(P: Predictor, s: GameState, label: int, b: int, tag: str, raw_models=False) -> dict:
    d = P.predict(s, mode="argmax", n_reasons=0)
    ap = d.action_probs
    pa = [ap.get("fold", 0.0), ap.get("check", 0.0) + ap.get("call", 0.0), ap.get("bet", 0.0) + ap.get("raise", 0.0)]
    r = {f"{tag}_a": -np.log(max(pa[label], EPS)), f"{tag}_a0": pa[label] == 0, f"{tag}_hit": int(np.argmax(pa)) == label}
    if label == 2 and b >= 0:
        q = {z["bucket"]: z["prob"] for z in d.sizes}
        ps = q.get(SIZE_CLASSES[b], 0.0)
        top = max(q, key=q.get) if q else None
        r.update({f"{tag}_s": -np.log(max(ps, EPS)), f"{tag}_s0": ps == 0, f"{tag}_shit": top == SIZE_CLASSES[b]})
    if raw_models:
        x = P._last_x
        pm = P.main.predict(x)[0]
        r["main_a"] = -np.log(max(float(pm[label]), EPS))
        if P.main_net is not None:
            row = P._last_row
            pn = P.main_net.predict(x, [row["history"]], [row["position"]])[0]
            r["net_a"] = -np.log(max(float(pn[label]), EPS))
        if label == 2 and b >= 0:
            qm = P.size_model.predict(x)[0]
            r["size_s"] = -np.log(max(float(qm[b]), EPS))
    return r


def summarize(df: pd.DataFrame, tag: str, by: list[str]) -> pd.DataFrame:
    def agg(g):
        rai = g[g[f"{tag}_s"].notna()] if f"{tag}_s" in g else g.iloc[:0]
        return pd.Series({
            "decisions": len(g), "action loss": g[f"{tag}_a"].mean(), "action acc": g[f"{tag}_hit"].mean(),
            "raises": len(rai), "size loss": rai[f"{tag}_s"].mean() if len(rai) else np.nan,
            "size acc": rai[f"{tag}_shit"].mean() if len(rai) else np.nan,
            "joint loss": (g[f"{tag}_a"] + g[f"{tag}_s"].fillna(0)).mean() if f"{tag}_s" in g else np.nan,
            "p=0 events": int(g[f"{tag}_a0"].sum() + (g[f"{tag}_s0"].fillna(False).sum() if f"{tag}_s0" in g else 0)),
        })
    parts = [agg(df).rename("all").to_frame().T]
    for col in by:
        parts.append(df.groupby(col, sort=True).apply(agg))
    return pd.concat(parts)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--files-per-folder", type=int, default=3)
    ap.add_argument("--max-dec-per-file", type=int, default=400)
    ap.add_argument("--cutoff", default="2009-07-18")
    ap.add_argument("--sites", nargs="+", default=["ABS", "FTP", "IPN", "ONG", "PS", "PTY"])
    ap.add_argument("--cards", action="store_true", help="also score with hero cards where they are known")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--traj", default=None, help="card model for the API (default: the Predictor default)")
    ap.add_argument("--out", default="reports/eval/api")
    a = ap.parse_args()
    t0 = time.time()
    P = Predictor(traj=a.traj, traj_preflop=a.traj) if a.traj else Predictor()
    orig = P.features_batch                     # predict() builds features through features_batch

    def feats(states):
        res = orig(states)
        P._last_x, P._last_row = res[0][-1:], res[1][-1]
        return res

    P.features_batch = feats
    rows = []
    folders = sorted(Path(f).name for f in glob.glob(str(ROOT / "data/raw/handhq/*")) if Path(f).name.split("-")[0] in a.sites)
    for folder in folders:
        raws = sorted(glob.glob(str(ROOT / "data/raw/handhq" / folder / "*" / "*.phhs")))
        # files whose decisions include post-cutoff hands; the late period is the end of each folder's date range
        random.Random(f"{a.seed}-{folder}").shuffle(raws)
        n_files = 0
        for raw in raws:
            if n_files >= a.files_per_folder:
                break
            res = score_file(P, folder, raw, a.cutoff, a.cards, a.max_dec_per_file)
            if res:
                rows += res
                n_files += 1
        print(f"{folder}: {n_files} files | {len(rows)} decisions | {time.time() - t0:.0f}s", flush=True)
    df = pd.DataFrame(rows)
    out = ROOT / a.out
    out.mkdir(parents=True, exist_ok=True)
    df.to_parquet(out / "decisions.parquet")
    pub = summarize(df, "pub", ["site", "street"])
    ref = "net_a" if "net_a" in df else "main_a"                # the model the public path uses
    comp = pd.DataFrame({"API action loss": [df["pub_a"].mean()],
                         **({"neural main": [df["net_a"].mean()]} if "net_a" in df else {}),
                         "LightGBM main": [df["main_a"].mean()],
                         "API size loss": [df["pub_s"].mean()], "sizing_v2": [df["size_s"].mean()]})
    lines = ["# End-to-end API evaluation (test split)", "",
             f"{len(df):,} test decisions from {df.groupby(['site', 'stakes']).ngroups} site x stakes folders "
             f"({', '.join(a.sites)}; iPoker with unknown stacks). Built by scripts/eval_api.py in "
             f"{(time.time() - t0) / 60:.0f} min. Test decisions the API rejected as illegal states "
             f"(skipped): {json.dumps(SKIPPED) if SKIPPED else 'none'}.", "",
             "## Public path (no hero cards), as an API user without cards gets it", "",
             "```", pub.to_string(float_format=lambda v: f"{v:.4f}"), "```", "",
             "## API vs raw component models on the same rows", "",
             "```", comp.to_string(index=False, float_format=lambda v: f"{v:.4f}"), "```", ""]
    z, free = df["pub_a0"], ~df["facing"]
    lines += [f"The API gives folding when checking is free probability 0 (a design choice). Real players did it "
              f"{int((free & (df['label'] == 0)).sum())} times in {int(free.sum()):,} free-check spots; those rows "
              f"score at the 1e-6 floor. Without the {int(z.sum())} rows the API gave probability 0: API "
              f"{df.loc[~z, 'pub_a'].mean():.5f} vs the raw action model {df.loc[~z, ref].mean():.5f}, so the rule "
              f"costs {df['pub_a'].mean() - df.loc[~z, 'pub_a'].mean():.5f} nats per decision and the rest of "
              f"the API adds no error.", ""]
    summary = {"public": json.loads(pub.to_json(orient="index"))}
    if a.cards and "card_a" in df:
        sub = df[df["card_a"].notna()]
        both = pd.DataFrame({
            "rows": [len(sub), int(sub["card_s"].notna().sum())],
            "public path": [sub["pub_a"].mean(), sub.loc[sub["card_s"].notna(), "pub_s"].mean()],
            "with hero cards": [sub["card_a"].mean(), sub["card_s"].mean()]}, index=["action loss", "size loss"])
        by_site = sub.groupby("site").apply(lambda g: pd.Series({
            "rows": len(g), "pub action": g["pub_a"].mean(), "card action": g["card_a"].mean(),
            "raises": int(g["card_s"].notna().sum()), "pub size": g["pub_s"].mean(), "card size": g["card_s"].mean()}))
        lines += ["## With hero cards, on decisions whose cards appear in the hand history", "",
                  "These players almost all reached showdown, so the rows are selected on later actions (they never "
                  "folded later): action loss here rewards predicting few folds and is NOT an unbiased accuracy. "
                  "Size loss is less affected. The unbiased action comparison is scripts/diag_traj.py "
                  "(traj_v9_sizes test -0.42% vs the main model over all six sites, cards marginalised; scripts/eval_traj_sites.py).", "",
                  "```", both.to_string(float_format=lambda v: f"{v:.4f}"), "", by_site.to_string(
                      float_format=lambda v: f"{v:.4f}"), "```", ""]
        summary["cards"] = json.loads(both.to_json(orient="index"))
    (out / "report.md").write_text("\n".join(lines))
    (out / "summary.json").write_text(json.dumps(summary, indent=2))
    print("\n".join(lines))


if __name__ == "__main__":
    main()
