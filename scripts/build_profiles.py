"""Real players' tendency profiles for the simulator (task 10.2): who sits at a real table, and for how long.

    python scripts/build_profiles.py --site PS --stakes 100NLH --players 6 --workers 8

For one site x stakes folder:
  * per player, the summed event counts over all their hands (EVENT_COLS from features.hand_events and
    SIZE_EVENT_COLS from sizing.size_events, the counts the stats are built from), and `weight` = the number of
    hands they were dealt at full --players tables (seat_count == num_players == --players; for sites without a
    table size, num_players == --players). A seat at such a table is filled by a player with probability ~ weight.
  * sessions (sessions.parquet): runs of consecutive recorded hands of one table that a player is dealt into (raw
    .phhs `table` / `players` lines, files in numeric order), at the same kind of tables, each with its player, the
    player's hands before it (start_seen, any table size) and the player's total hands. The simulator seats whole real
    sessions, so a player with 5 hands in the data plays 5 hands as a newcomer (drawing players and session lengths
    separately made such players play ~21 hands with growing history: brand-new players were 1.2% of simulated
    decisions vs 4.9% real, and they limp most). sessions.npy keeps the lengths alone.
  * starting stacks: each player's stack (in big blinds, raw `starting_stacks`) in every such hand, so the simulator
    can give a profile the stacks that player really played with. Not written when fewer than --min-stack-share of
    stacks are known (iPoker: stacks are 'inf' except for players who later go all-in); the simulator then uses fixed
    stacks. Sessions need real table names; iPoker's are all 'HandHQ', so pass --sessions-from.

Writes data/processed/profiles_v1/<site>_<stakes>_<players>max/{profiles.parquet, sessions.npy, stacks.parquet,
summary.json}.
"""

from __future__ import annotations

import argparse
import glob
import json
import re
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from poker_player.features import EVENT_COLS, hand_events  # noqa: E402
from poker_player.sim import SEAT_COUNT_SITES, STAT_ROW_COLS  # noqa: E402
from poker_player.sizing import SIZE_EVENT_COLS, size_events  # noqa: E402

NUM = re.compile(r"_(\d+)-OBFUSCATED")


def file_key(p: str) -> int:
    m = NUM.search(Path(p).name)
    return int(m.group(1)) if m else 0


def counts(path: str, n: int, seat_sites: bool) -> pd.DataFrame:
    d = pd.read_parquet(path, columns=STAT_ROW_COLS + ["num_players", "seat_count"])
    d["hand_idx"] = pd.factorize(d["hand_id"])[0]
    ev = hand_events(d)
    full = d["num_players"] == n
    if seat_sites:
        full &= d["seat_count"] == n
    full_hands = set(d.loc[full, "hand_idx"])
    ev["weight"] = ev["hand_idx"].isin(full_hands) & (ev["hands"] > 0)
    a = ev.groupby("player")[EVENT_COLS + ["weight"]].sum()
    z = size_events(d).groupby("player")[SIZE_EVENT_COLS].sum()
    return a.join(z, how="outer").fillna(0)


def raw_hands(path: str, n: int, seat_sites: bool) -> list[tuple[str, list[str], list[float], bool]]:
    """(table, players, starting stacks in bb, is a full --players table) of every hand of one raw file, in file
    order (all hands are needed to count each player's earlier hands; only full-table hands give sessions/stacks)."""
    inf = float("inf")  # noqa: F841 (iPoker writes inf stacks; used by eval below)
    out, table, players, seats, blinds, stacks = [], None, None, None, None, None
    for line in open(path, encoding="utf-8", errors="replace"):
        if line.startswith("["):
            table = players = seats = blinds = stacks = None
        elif line.startswith("blinds_or_straddles = "):
            blinds = eval(line.split("=", 1)[1])  # noqa: S307 (number lists from our own data)
        elif line.startswith("starting_stacks = "):
            stacks = eval(line.split("=", 1)[1])  # noqa: S307
        elif line.startswith("table = "):
            table = line.split("=", 1)[1].strip().strip("'")
        elif line.startswith("seat_count = "):
            seats = int(line.split("=", 1)[1])
        elif line.startswith("players = "):
            players = eval(line.split("=", 1)[1])  # noqa: S307 (a list literal of strings from our own data)
        if table and players is not None and (seats is not None or not seat_sites):
            full = len(players) == n and (not seat_sites or seats == n)
            bb = max(blinds) if blinds else 0
            out.append((table, players, [v / bb if bb > 0 else np.nan for v in stacks] if full else [], full))
            table = players = None
    return out


def sessions(hands: list[tuple[str, list[str], list[float], bool]]) -> pd.DataFrame:
    """Real sessions: runs of consecutive full-table hands of one table that a player is in. Per session: player,
    start_seen (the player's hands in the folder before the session, any table size, in time order: files in
    numeric order, hands in file order) and length. Also each player's total hands (`total` column)."""
    seen: dict[str, int] = {}
    open_runs: dict[str, dict[str, list[int]]] = {}         # table -> player -> [start_seen, length]
    out = []
    for t, ps, _, full in hands:
        if full:
            runs = open_runs.setdefault(t, {})
            cur = set(ps)
            for p in list(runs):
                if p not in cur:
                    out.append((p, *runs.pop(p)))
            for p in cur:
                if p in runs:
                    runs[p][1] += 1
                else:
                    runs[p] = [seen.get(p, 0), 1]
        for p in ps:
            seen[p] = seen.get(p, 0) + 1
    out += [(p, *r) for runs in open_runs.values() for p, r in runs.items()]
    df = pd.DataFrame(out, columns=["player", "start_seen", "length"])
    df["total"] = df["player"].map(seen)
    return df


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--site", default="PS")
    ap.add_argument("--stakes", default="100NLH")
    ap.add_argument("--players", type=int, default=6)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--sessions-from", default=None,
                    help="profiles_v1 folder to copy session lengths from when this site's cannot be measured "
                         "(iPoker: every hand's table is 'HandHQ')")
    ap.add_argument("--min-stack-share", type=float, default=0.9,
                    help="write stacks only if at least this share of player-hands has a known stack (iPoker: "
                         "~2%%, and only for players who later go all-in, so they are not used)")
    a = ap.parse_args()
    t0 = time.time()
    seat_sites = a.site in SEAT_COUNT_SITES
    folder = [f for f in glob.glob(str(ROOT / "data/processed/decisions_v2/*"))
              if Path(f).name.startswith(f"{a.site}-") and f"_{a.stakes}_" in Path(f).name]
    if len(folder) != 1:
        raise SystemExit(f"expected one decisions_v2 folder for {a.site} {a.stakes}, got {folder}")
    name = Path(folder[0]).name
    dec_paths = sorted(glob.glob(f"{folder[0]}/*.parquet"))
    raw_paths = sorted(glob.glob(str(ROOT / f"data/raw/handhq/{name}/**/*.phhs"), recursive=True), key=file_key)
    with ProcessPoolExecutor(a.workers) as ex:
        parts = list(ex.map(counts, dec_paths, [a.players] * len(dec_paths), [seat_sites] * len(dec_paths),
                            chunksize=8))
        raws = list(ex.map(raw_hands, raw_paths, [a.players] * len(raw_paths), [seat_sites] * len(raw_paths),
                           chunksize=8))
    prof = pd.concat(parts).groupby(level=0).sum()
    prof = prof[prof["hands"] > 0]
    hands = [h for r in raws for h in r]
    full_hands = [h for h in hands if h[3]]
    tables = len({t for t, *_ in full_hands})
    sess_df = None
    if tables >= max(10, len(full_hands) // 1000):     # table names identify tables: sessions can be measured
        sess_df = sessions(hands)
        sess_df = sess_df[sess_df["player"].isin(prof.index[prof["weight"] > 0])]
        sess, sess_src = sess_df["length"].to_numpy(np.int32), "measured"
    elif a.sessions_from:
        sess, sess_src = np.load(ROOT / a.sessions_from / "sessions.npy"), f"copied from {a.sessions_from}"
    else:
        raise SystemExit(f"only {tables} table names for {len(hands):,} hands: sessions cannot be measured; "
                         "pass --sessions-from <profiles_v1 folder>")
    st = pd.DataFrame({"player": [p for _, ps, _, _ in full_hands for p in ps],
                       "stack_bb": np.array([v for _, _, sv, _ in full_hands for v in sv], dtype=np.float32)})
    known = np.isfinite(st["stack_bb"]) & (st["stack_bb"] > 0)
    stack_share = float(known.mean()) if len(st) else 0.0
    st = st[known] if stack_share >= a.min_stack_share else st.iloc[:0]

    out = ROOT / f"data/processed/profiles_v1/{a.site}_{a.stakes}_{a.players}max"
    out.mkdir(parents=True, exist_ok=True)
    prof.reset_index(names="player").to_parquet(out / "profiles.parquet")
    np.save(out / "sessions.npy", sess)
    (out / "sessions.parquet").unlink(missing_ok=True)
    if sess_df is not None:
        sess_df.to_parquet(out / "sessions.parquet")
    (out / "stacks.parquet").unlink(missing_ok=True)
    if len(st):
        st.to_parquet(out / "stacks.parquet")
    w = prof["weight"]
    seated = prof[w > 0]
    summary = {
        "folder": name, "players": int(len(prof)), "players at full tables": int(len(seated)),
        "full-table player-hands": int(w.sum()), "raw full-table hands": len(full_hands),
        "hands per player (seat-weighted) p10/p50/p90": [float(np.percentile(
            np.repeat(seated["hands"].to_numpy(), seated["weight"].to_numpy().astype(int)), q)) for q in (10, 50, 90)],
        "table names": tables, "sessions source": sess_src, "share of player-hands with a known stack": stack_share,
        "sessions": int(len(sess)), "session hands mean / p50 / p90": [
            float(sess.mean()), float(np.median(sess)), float(np.percentile(sess, 90))],
        "player-hands with a stack": int(len(st)),
        "stack bb p5/p25/p50/p75/p95": [float(np.percentile(st["stack_bb"], q)) for q in (5, 25, 50, 75, 95)]
        if len(st) else None,
        "minutes": round((time.time() - t0) / 60, 1),
    }
    (out / "summary.json").write_text(json.dumps(summary, indent=1))
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
