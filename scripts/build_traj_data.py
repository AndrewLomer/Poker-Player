"""Whole-hand trajectories for the latent-card policy (every decision of one player in one hand, all streets).

    python scripts/build_traj_data.py --sites ABS ONG PTY --limit-files 600 --output data/processed/traj_v1

Why: on ABS, ONG and PTY a player's cards are shown iff the hand reaches showdown with them in it (99.5-100%), which
follows from the public action sequence, so hidden cards are missing at random GIVEN THE WHOLE HAND and the plain
likelihood sum_c prior(c) prod_t pi(a_t | c, x_t) is valid (no shown-rate model). FTP/IPN (river mucks) and PS (~75%
shown at showdown) break this and are not used by default.
Cards are recorded only for players who reached showdown; voluntary shows without showdown count as hidden.

Writes per split (train/val/test; same player x date splits as build_features.py):
    {split}.X.f32       decisions x features (features_v4 columns), grouped by trajectory, in action order
    {split}.y.i8        0 fold, 1 check/call, 2 bet/raise
    {split}.board.i8    decisions x 5 board card ids at the decision (poker_player.combos; -1 = not dealt)
    {split}.start.i64   n_traj + 1 offsets into the decision arrays
    {split}.combo.i16   per trajectory: hole-card combo 0-1325 (poker_player.combos), -1 = hidden
    {split}.dead.i64    per trajectory: bitmask of other players' showdown cards (removed from the prior)
    {split}.sd.i8       per trajectory: 0 no showdown, 1 won at showdown, 2 lost at showdown (winnings, raw .phhs),
                        3 lost but no winner's cards are known (no outcome constraint possible)
    {split}.beat.i16    per trajectory: combo of the best winning hand at showdown (-1 none); a loser's combo ranks
                        below it on the final board (combos.hand_ranks)
    {split}.cond.i8     per trajectory: showdown situation, 0 all-in before the river, 1 river and the player was the
                        last aggressor, 2 river and the player called (only meaningful for sd 1/2)
    {split}.fboard.i8   per trajectory: final board, 5 card ids (-1 where the hand ended before it was dealt)
    {split}.site.i8     per trajectory: index into SITES
    {split}.size.i8     per decision: bet-size bucket of a bet/raise (poker_player.sizing.SIZE_CLASSES), -1 otherwise
    {split}.sstat.f32   per decision: the player's sizing tendencies (sizing.SIZE_FEATURES, earlier hands only;
                        --size-stats) on bet/raise rows, NaN otherwise; X + these = the inputs of models/sizing_v2
    meta.json

--synthetic-hide (method check, train_traj.py --showdown): hide showdown LOSERS' cards with a known PokerStars-like
rule (SYN_RULE; same form as trajnet.ShowModel), deterministically per (hand, player), also removing them from the
other players' dead cards. Built on ABS, where every showdown hand is shown, it tests whether the showdown model
recovers the full-information fit.

Showdown outcomes matter on PS/FTP/IPN, where losers' cards are often hidden (winners' never): a hidden showdown
player there is a loser, and train_traj.py constrains their combo to lose to the winner's shown hand.
"""

from __future__ import annotations

import argparse
import glob
import json
import random
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

SPLITS = ["train", "val", "test"]
SITES = ["ABS", "FTP", "IPN", "ONG", "PS", "PTY"]


def read_phhs(path: str) -> dict:
    """Fast reader for the fields we need from a raw .phhs: table key -> (players, winnings, actions). Every value is
    on one line ("key = [...]"), so this skips a full TOML parse (3x faster; equal to tomllib, see tests)."""
    import re

    q = re.compile(r"'((?:[^'\\]|\\.)*)'")
    out, key, cur = {}, None, {}
    with open(path, encoding="utf-8") as fh:
        for line in fh:
            if line.startswith("["):
                if key is not None:
                    out[key] = cur
                key, cur = line.strip()[1:-1], {}
            elif line.startswith(("players = ", "actions = ")):
                cur[line[:7]] = q.findall(line)
            elif line.startswith("winnings = "):
                cur["winnings"] = [float(x) for x in line.split("=", 1)[1].strip()[1:-1].split(",") if x.strip()]
    if key is not None:
        out[key] = cur
    return {k: (v.get("players", []), v.get("winnings", []), v.get("actions", [])) for k, v in out.items()}


def raw_outcomes(hand_ids: np.ndarray) -> dict:
    """hand_id -> (players, winnings, final board, all-in before the river, last aggressor seat) from the raw .phhs
    (table key = hand index + 1)."""
    out = {}
    by_file: dict[str, list[str]] = {}
    for h in pd_unique(hand_ids):
        folder_stem, _, idx = h.rpartition("/")
        by_file.setdefault(folder_stem, []).append(h)
    for folder_stem, hs in by_file.items():
        folder, stem = folder_stem.split("/", 1)
        raws = glob.glob(str(ROOT / "data/raw/handhq" / folder / "*" / (glob.escape(stem) + ".phhs")))
        if not raws:
            continue
        d = read_phhs(raws[0])
        for h in hs:
            t = d.get(str(int(h.rpartition("/")[2]) + 1))
            if t is None:
                continue
            players, winnings, acts = t
            board, last_aggr, last_act = "", None, -1
            for j, a in enumerate(acts):
                p = a.split()
                if p[0] == "d":
                    if p[1] == "db":
                        board += p[2]
                elif p[1] != "sm":
                    last_act = j
                    if p[1] == "cbr":
                        last_aggr = int(p[0][1:]) - 1
            early = any(a.startswith("d db") for a in acts[last_act + 1:])
            out[h] = (list(players), list(winnings), board, early, last_aggr)
    return out


# synthetic hiding rule: logit P(loser shown) = alpha + beta * category gap / 8 + gamma * 1[same category], per
# situation (0 all-in before river, 1 river last aggressor, 2 river called); PS-like rates from the step 2 smoke fit:
# 0.50 flat; 0.65 flat; 0.41 same category / 0.29 one below / 0.23 three below
SYN_RULE = {0: (0.0, 0.0, 0.0), 1: (0.619, 0.0, 0.0), 2: (-0.738, -1.252, 0.374)}


def synthetic_hide(info, raw: dict):
    """Set info["cards"] to None for showdown losers hidden by SYN_RULE. Returns the number hidden."""
    import math
    import zlib

    import torch

    from poker_player.combos import card_ids, combo_index, hand_ranks

    shown = info[info["sd"] & info["cards"].notna()]
    cand = {}                                                 # hand -> (board ids, winners' combos, losers)
    for h, g in shown.groupby(level=0):
        r = raw.get(h)
        if r is None:
            continue
        players, win, fboard, early, last_aggr = r
        ids = card_ids(fboard)
        if len(ids) < 5:
            continue
        pl = list(g.index.get_level_values(1))
        winners = [combo_index(c) for p_, c in zip(pl, g["cards"]) if win[players.index(p_)] > 0]
        losers = [(p_, combo_index(c), 0 if early else (1 if last_aggr == players.index(p_) else 2))
                  for p_, c in zip(pl, g["cards"]) if win[players.index(p_)] == 0]
        if winners and losers:
            cand[h] = (ids, winners, losers)
    if not cand:
        return 0
    hs = list(cand)
    R, _ = hand_ranks(torch.tensor([cand[h][0] for h in hs]))
    hidden = 0
    for i, h in enumerate(hs):
        _, winners, losers = cand[h]
        best = max(int(R[i, k]) for k in winners)
        for p_, k, c in losers:
            gap = best // 13 ** 5 - int(R[i, k]) // 13 ** 5
            a, b, g_ = SYN_RULE[c]
            s = 1 / (1 + math.exp(-(a + b * gap / 8 + g_ * (gap == 0))))
            u = zlib.crc32(f"{h}|{p_}".encode()) / 2 ** 32
            if u >= s:
                info.loc[(h, p_), "cards"] = None
                hidden += 1
    return hidden


def pd_unique(a):
    import pandas as pd

    return pd.unique(pd.Series(a))


def hand_info(files: list[str]):
    """From ALL rows (any split): per (hand, player) showdown flag and shown cards; per hand all showdown cards."""
    import pandas as pd

    df = pd.concat([pd.read_parquet(f, columns=["hand_id", "player", "action", "hole_cards"]) for f in files],
                   ignore_index=True)
    df["fold"] = df["action"].eq("fold")
    g = df.groupby(["hand_id", "player"], sort=False).agg(folded=("fold", "any"), hole=("hole_cards", "first"))
    alive = (~g["folded"]).groupby(level=0).transform("sum")
    g["sd"] = ~g["folded"] & (alive >= 2)
    known = g["hole"].notna() & ~g["hole"].astype(str).str.contains("?", regex=False)
    g["cards"] = np.where(g["sd"] & known, g["hole"], None)
    return g[["cards", "sd"]]


def bitmask(cards: list[str]) -> int:
    from poker_player.combos import card_ids

    m = 0
    for c in cards:
        for i in card_ids(c):
            m |= 1 << i
    return m


def work(files: list[str], cutoff: str, stats_dir: str, hide: bool = False, size_stats: str = "") -> dict:
    import pandas as pd

    import torch

    from build_features import load_features
    from poker_player.combos import card_ids, combo_index, hand_ranks

    from build_card_data import join_size_stats
    from poker_player.sizing import SIZE_FEATURES, size_bucket

    X, y, split, extra, cats, n_read = load_features(files, cutoff, stats_dir,
                                                     extra_cols=("hand_id", "player", "board", "amount_to_bb",
                                                                 "put_in_bb", "is_allin"))
    # bet sizes (raw stacks: iPoker all-ins are known, so is_allin is fine) and sizing tendencies on bet/raise rows
    y_ = np.asarray(y)
    size = size_bucket(X["street"].to_numpy() == 0, extra["amount_to_bb"].to_numpy(), extra["put_in_bb"].to_numpy(),
                       X["to_call_bb"].to_numpy(), X["pot_bb"].to_numpy(), extra["is_allin"].to_numpy(bool))
    size = np.where(y_ == 2, size, -1).astype(np.int8)
    sstat = np.full((len(y_), len(SIZE_FEATURES)), np.nan, np.float32)
    if size_stats:
        r = np.flatnonzero(y_ == 2)
        sstat[r] = join_size_stats(files, size_stats, extra["hand_id"].to_numpy()[r],
                                   extra["player"].to_numpy()[r]).to_numpy(np.float32)
    info = hand_info(files)
    raw = raw_outcomes(info.index.get_level_values(0).unique().to_numpy())
    n_hidden = synthetic_hide(info, raw) if hide else 0
    hand = extra["hand_id"].astype(str).to_numpy()
    player = extra["player"].astype(str).to_numpy()
    key = pd.MultiIndex.from_arrays([hand, player])
    cards = info["cards"].reindex(key).to_numpy()
    # other players' showdown cards per hand
    sd = info["cards"].dropna()
    by_hand = sd.groupby(level=0).apply(list).to_dict()
    by_hand_players: dict[str, list] = {}
    for (h, pl), c in sd.items():
        by_hand_players.setdefault(h, []).append((pl, c))

    # group rows into trajectories: stable sort by first appearance of (hand, player)
    codes, uniq = pd.factorize(pd.Series(hand) + "|" + pd.Series(player))
    order = np.argsort(codes, kind="stable")
    arr = X.to_numpy(dtype=np.float32)[order]
    yy = np.asarray(y, np.int8)[order]
    size, sstat = size[order], sstat[order]
    sp = np.asarray(split)[order]
    codes = codes[order]
    boards = extra["board"].astype(object).to_numpy()[order]
    cards, hand = cards[order], hand[order]
    B = np.full((len(order), 5), -1, np.int8)
    for i, b in enumerate(boards):
        if isinstance(b, str) and b:
            ids = card_ids(b)
            B[i, :len(ids)] = ids
    first = np.r_[True, codes[1:] != codes[:-1]]
    starts = np.flatnonzero(first)
    # showdown outcomes (per trajectory start row): status, best winner combo, situation, final board, site
    traj_sd = np.zeros(len(order), np.int8)
    traj_beat = np.full(len(order), -1, np.int16)
    traj_cond = np.zeros(len(order), np.int8)
    traj_fb = np.full((len(order), 5), -1, np.int8)
    traj_site = np.zeros(len(order), np.int8)
    player_o = player[order]                                  # (indexing player[order][a] in the loop was O(n^2))
    sd_flag = info["sd"].reindex(pd.MultiIndex.from_arrays([hand, player_o])).to_numpy()
    need_rank = {}
    for a in starts:
        h = hand[a]
        traj_site[a] = SITES.index(h.split("-", 1)[0])
        r = raw.get(h)
        if r is None:
            continue
        players, win, fboard, early, last_aggr = r
        ids = card_ids(fboard)
        traj_fb[a, :len(ids)] = ids
        if not sd_flag[a]:
            continue
        seat = players.index(player_o[a])
        won = win[seat] > 0
        traj_cond[a] = 0 if early else (1 if last_aggr == seat else 2)
        if won:
            traj_sd[a] = 1
            continue
        winners = [c for pl, c in by_hand_players.get(h, []) if win[players.index(pl)] > 0]
        if len(ids) < 5 or not winners:
            traj_sd[a] = 3
            continue
        traj_sd[a] = 2
        if len(winners) == 1:                                     # one winner: theirs is the best hand
            traj_beat[a] = combo_index(winners[0])
            continue
        need_rank[h] = (ids, winners)
        traj_beat[a] = -2                                         # filled below with the best winner's combo
    if need_rank:
        hs = list(need_rank)
        R, _ = hand_ranks(torch.tensor([need_rank[h][0] for h in hs]))
        best = {}
        for i, h in enumerate(hs):
            ks = [combo_index(c) for c in need_rank[h][1]]
            best[h] = max(ks, key=lambda k: int(R[i, k]))
        for a in starts:
            if traj_beat[a] == -2:
                traj_beat[a] = best[hand[a]]

    out = {"columns": list(X.columns), "categories": cats, "n_read": n_read, "n_hidden": n_hidden}
    for k, name in enumerate(SPLITS):
        tr = starts[sp[starts] == k]
        ends = np.r_[starts[1:], len(codes)][sp[starts] == k]
        idx = np.concatenate([np.arange(a, b) for a, b in zip(tr, ends)]) if len(tr) else np.zeros(0, np.int64)
        lens = ends - tr
        combo = np.array([combo_index(cards[a]) if isinstance(cards[a], str) else -1 for a in tr], np.int16)
        dead = np.array([bitmask([c for c in by_hand.get(hand[a], []) if c != cards[a]]) for a in tr],
                        dtype=np.uint64).view(np.int64)
        out[name] = {"X": np.ascontiguousarray(arr[idx]), "y": yy[idx], "board": B[idx], "len": lens.astype(np.int64),
                     "size": size[idx], "sstat": np.ascontiguousarray(sstat[idx]),
                     "combo": combo, "dead": dead, "sd": traj_sd[tr], "beat": traj_beat[tr], "cond": traj_cond[tr],
                     "fboard": traj_fb[tr], "site": traj_site[tr]}
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--input", default="data/processed/decisions_v2")
    ap.add_argument("--output", default="data/processed/traj_v1")
    ap.add_argument("--stats", default="data/processed/player_stats_v1")
    ap.add_argument("--sites", nargs="+", default=["ABS", "ONG", "PTY"],
                    help="PS / FTP / IPN can be added now that showdown outcomes are recorded")
    ap.add_argument("--cutoff", default="2009-07-18")
    ap.add_argument("--chunk-files", type=int, default=20)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--limit-files", type=int, default=None)
    ap.add_argument("--synthetic-hide", action="store_true", help="hide showdown losers by SYN_RULE (method check)")
    ap.add_argument("--size-stats", default="data/processed/sizing_stats_v1",
                    help="sizing tendencies dir for sstat.f32 ('' = leave NaN)")
    args = ap.parse_args()

    files = sorted(f for s in args.sites for f in glob.glob(f"{args.input}/{s}-*/*.parquet"))
    random.Random(args.seed).shuffle(files)
    files = files[: args.limit_files]
    chunks = [files[i: i + args.chunk_files] for i in range(0, len(files), args.chunk_files)]
    out = Path(args.output)
    out.mkdir(parents=True, exist_ok=True)
    dec_kinds = {"X": "X.f32", "y": "y.i8", "board": "board.i8", "size": "size.i8", "sstat": "sstat.f32"}
    traj_kinds = {"combo": "combo.i16", "dead": "dead.i64", "sd": "sd.i8", "beat": "beat.i16", "cond": "cond.i8",
                  "fboard": "fboard.i8", "site": "site.i8"}
    handles = {s: {k: open(out / f"{s}.{e}", "wb") for k, e in {**dec_kinds, **traj_kinds}.items()} for s in SPLITS}
    lens = {s: [] for s in SPLITS}
    columns = categories = None
    n_hidden = 0
    t0 = time.time()
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        wave = args.workers * 2
        for w in range(0, len(chunks), wave):
            batch = chunks[w: w + wave]
            for res in pool.map(work, batch, [args.cutoff] * len(batch), [args.stats] * len(batch),
                                [args.synthetic_hide] * len(batch), [args.size_stats] * len(batch)):
                n_hidden += res["n_hidden"]
                columns, categories = columns or res["columns"], categories or res["categories"]
                assert res["columns"] == columns and res["categories"] == categories
                for s in SPLITS:
                    for k, h in handles[s].items():
                        h.write(res[s][k].tobytes())
                    lens[s].append(res[s]["len"])
            n = {s: (len(np.concatenate(lens[s])) if lens[s] else 0) for s in SPLITS}
            print(f"  {min(w + wave, len(chunks))}/{len(chunks)} chunks | trajectories {n} | {time.time() - t0:.0f}s",
                  flush=True)
    for hs in handles.values():
        for h in hs.values():
            h.close()
    rows, trajs = {}, {}
    for s in SPLITS:
        L = np.concatenate(lens[s]) if lens[s] else np.zeros(0, np.int64)
        np.r_[0, np.cumsum(L)].astype(np.int64).tofile(out / f"{s}.start.i64")
        rows[s], trajs[s] = int(L.sum()), int(len(L))
    (out / "meta.json").write_text(json.dumps({
        "columns": columns, "categories": categories, "rows": rows, "trajectories": trajs, "cutoff": args.cutoff,
        "seed": args.seed, "files": len(files), "sites": args.sites, "stats": args.stats, "size_stats": args.size_stats,
        "synthetic_hide": bool(args.synthetic_hide), "synthetic_rule": SYN_RULE if args.synthetic_hide else None,
        "n_hidden": n_hidden,
        "y": ["fold", "check/call", "bet/raise"], "sites_index": SITES,
        "sd": ["no showdown", "won", "lost", "lost, no winner cards known"],
        "cond": ["all-in before river", "river, last aggressor", "river, called"]}, indent=2))
    print("Done.", rows, trajs)


if __name__ == "__main__":
    main()
