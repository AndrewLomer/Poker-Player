"""Raw-data checks over every hand in data/raw/handhq (task 3.3).

1. Chips: the pot built from blinds, antes and actions, minus the uncalled part of the last bet, minus what the
   hand history says was paid out (`winnings`), is the rake. It must not be negative (chips created) and should be a
   small share of the pot. Where finishing stacks are recorded (ONG), start - put in + winnings must equal them.
2. Duplicates: the same hand id twice within a site, and the same content (players, stacks, actions, table, time)
   twice among hands that reached a flop (preflop-only hands repeat by chance: on iPoker ~3% of them, which have no
   stacks, one table name and a coarse clock).

Reads the .phhs text directly (no pokerkit: ~10x faster). Writes reports/checks/hand_checks.md and, for anomalies,
reports/checks/hand_checks_examples.csv.

    python scripts/check_hands.py [--workers 8] [--limit-files N]
"""
from __future__ import annotations

import argparse
import glob
import hashlib
import re
import time
from collections import Counter, defaultdict
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
QUOTED = re.compile(r"'([^']*)'")
NEG_TOL = 0.005          # rounding: amounts are in cents


def nums(v: str) -> list[float]:
    v = v.strip().strip("[]")
    return [float(x) for x in v.split(",")] if v.strip() else []


def hands(path: str):
    """Yield one dict of raw field strings per hand."""
    cur: dict[str, str] = {}
    key = None
    with open(path, encoding="utf-8") as f:
        for line in f:
            if line.startswith("["):
                if cur:
                    yield cur
                cur, key = {}, None
                continue
            if " = " in line and not line.startswith(" "):
                key, val = line.split(" = ", 1)
                cur[key] = val.rstrip("\n")
            elif key and line.strip():                 # list continued on the next line
                cur[key] += line.strip()
    if cur:
        yield cur


def chips(h: dict) -> tuple[float, float, float, bool | None]:
    """(pot, paid out, rake, finishing stacks match or None if not recorded)."""
    start = nums(h["starting_stacks"])
    n = len(start)
    stacks = list(start)
    total = [0.0] * n                                   # all chips in, dead antes included
    live = [0.0] * n                                    # chips that count toward matching bets
    contrib = [0.0] * n
    antes = (nums(h.get("antes", "[]")) + [0.0] * n)[:n]
    # a negative blind is a live post by a player joining or returning (pokerkit: bet of -x)
    blinds = [abs(b) for b in (nums(h.get("blinds_or_straddles", "[]")) + [0.0] * n)[:n]]
    if n == 2:                                          # heads-up: pokerkit applies blinds and antes reversed
        antes, blinds = antes[::-1], blinds[::-1]
    for i, a in enumerate(antes):
        a = min(a, stacks[i]); stacks[i] -= a; total[i] += a
    for i, b in enumerate(blinds):
        b = min(b, stacks[i]); stacks[i] -= b; total[i] += b; live[i] += b; contrib[i] = b
    level = max(contrib)
    for act in QUOTED.findall(h["actions"]):
        p = act.split("#")[0].split()
        if not p:
            continue
        if p[0] == "d":
            if p[1] == "db":
                contrib = [0.0] * n
                level = 0.0
            continue
        i = int(p[0][1:]) - 1
        if p[1] == "cc":
            put = min(max(level - contrib[i], 0.0), stacks[i])
        elif p[1] == "cbr":
            put = float(p[2]) - contrib[i]
            level = max(level, float(p[2]))
        else:
            continue
        stacks[i] -= put; total[i] += put; live[i] += put; contrib[i] += put
    top = sorted(live, reverse=True)
    returned = top[0] - top[1] if n > 1 else 0.0       # the uncalled part goes back to the biggest live bettor
    pot = sum(total) - returned
    win = nums(h["winnings"])
    paid = sum(win)
    fin = None
    if "finishing_stacks" in h:
        big = live.index(top[0])
        exp = [start[i] - total[i] + win[i] + (returned if i == big else 0.0) for i in range(n)]
        got = nums(h["finishing_stacks"])
        fin = all(abs(a - b) < NEG_TOL or (np.isinf(a) and np.isinf(b)) for a, b in zip(exp, got))
    return pot, paid, pot - paid, fin


def scan(path: str):
    site = Path(path).relative_to(ROOT / "data/raw/handhq").parts[0].split("-")[0]
    folder = Path(path).relative_to(ROOT / "data/raw/handhq").parts[0]
    ids, content, pots, rakes, bbs, posts = [], [], [], [], [], []
    fin_ok = fin_bad = errors = 0
    examples = []
    for h in hands(path):
        try:
            pot, paid, rake, fin = chips(h)
        except Exception as e:                           # noqa: BLE001
            errors += 1
            if len(examples) < 3:
                examples.append((folder, Path(path).name, h.get("hand", "?"), "parse error: " + repr(e)[:80], 0, 0))
            continue
        hid = h.get("hand", "").strip().strip("'")
        ids.append(int.from_bytes(hashlib.blake2b(f"{site}|{hid}".encode(), digest_size=8).digest(), "little", signed=True))
        body = "|".join(h.get(k, "") for k in ("players", "starting_stacks", "actions", "table", "time", "day"))
        if "'d db" in h["actions"]:                    # preflop-only hands repeat by chance (iPoker: no stacks, same time)
            content.append(int.from_bytes(hashlib.blake2b(body.encode(), digest_size=8).digest(), "little", signed=True))
        bl = nums(h.get("blinds_or_straddles", "[1]")) or [1.0]
        bb = max(bl)
        posts.append(any(b < 0 for b in bl))
        pots.append(pot); rakes.append(rake); bbs.append(bb)
        if fin is True:
            fin_ok += 1
        elif fin is False:
            fin_bad += 1
        if (rake < -NEG_TOL or fin is False or rake > 3.5 + NEG_TOL) and len(examples) < 5:
            why = "chips created" if rake < -NEG_TOL else "finishing stacks" if fin is False else "rake above the site caps"
            examples.append((folder, Path(path).name, hid, why, round(pot, 2), round(rake, 2)))
    return dict(site=site, folder=folder, file=path, ids=np.array(ids, np.int64), content=np.array(content, np.int64),
                pot=np.array(pots, np.float64), rake=np.array(rakes, np.float64), bb=np.array(bbs, np.float64), post=np.array(posts, bool),
                fin_ok=fin_ok, fin_bad=fin_bad, errors=errors, examples=examples)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--limit-files", type=int, default=0)
    ap.add_argument("--out", default="reports/checks")
    a = ap.parse_args()
    t0 = time.time()
    files = sorted(glob.glob(str(ROOT / "data/raw/handhq/*/**/*.phhs"), recursive=True))
    if a.limit_files:
        files = files[:: max(1, len(files) // a.limit_files)][: a.limit_files]
    per_site = defaultdict(list)
    ex, errors, fin_ok, fin_bad = [], 0, 0, 0
    with Pool(a.workers) as pool:
        for k, r in enumerate(pool.imap_unordered(scan, files, chunksize=8)):
            per_site[r["site"]].append(r)
            ex += r["examples"]; errors += r["errors"]; fin_ok += r["fin_ok"]; fin_bad += r["fin_bad"]
            if (k + 1) % 2000 == 0:
                print(f"{k + 1:,}/{len(files):,} files, {time.time() - t0:.0f}s", flush=True)

    rows, dup_rows = [], []
    all_content = []
    for site, rs in sorted(per_site.items()):
        ids = np.concatenate([r["ids"] for r in rs]); cont = np.concatenate([r["content"] for r in rs])
        pot = np.concatenate([r["pot"] for r in rs]); rake = np.concatenate([r["rake"] for r in rs])
        bb = np.concatenate([r["bb"] for r in rs]); post = np.concatenate([r["post"] for r in rs])
        all_content.append(cont)
        _, c = np.unique(ids, return_counts=True)
        _, cc = np.unique(cont, return_counts=True)
        # files that share hand ids: which folders
        if (c > 1).any():
            dup = set(_[c > 1].tolist())
            where = Counter(r["folder"] for r in rs for x in r["ids"].tolist() if x in dup)
            dup_rows += [(site, f, n) for f, n in where.most_common(10)]
        live = pot > 0
        share = np.where(live, rake / np.where(live, pot, 1), 0)
        rows.append({
            "site": site, "hands": len(ids), "posted blind %": round(float(post.mean() * 100), 2),
            "dup hand ids (extra copies)": int((c - 1).sum()),
            "dup content, hands with a board": int((cc - 1).sum()),
            "chips created (rake < 0)": int((rake < -NEG_TOL).sum()),
            "rake 0": round(float((np.abs(rake) <= NEG_TOL).mean() * 100), 1),
            "rake > 10% of pot": int((rake > 0.1 * pot + NEG_TOL).sum()),
            "rake > $3": int((rake > 3 + NEG_TOL).sum()),
            "median rake % (raked pots)": round(float(np.median(share[rake > NEG_TOL]) * 100), 2) if (rake > NEG_TOL).any() else 0,
            "max rake (bb)": round(float((rake / bb).max()), 2),
            "max rake ($)": round(float(rake.max()), 2),
        })
    cont = np.concatenate(all_content)
    _, c = np.unique(cont, return_counts=True)
    df = pd.DataFrame(rows).set_index("site")
    out = ROOT / a.out
    out.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(ex, columns=["folder", "file", "hand", "issue", "pot", "rake"]).to_csv(
        out / "hand_checks_examples.csv", index=False)
    lines = [
        "# Raw hand checks (scripts/check_hands.py)", "",
        f"{len(files):,} files, {int(df['hands'].sum()):,} hands, {time.time() - t0:.0f}s. Parse errors: {errors}.", "",
        "Rake = pot from blinds, antes and actions, minus the uncalled part of the last bet, minus `winnings`. "
        "Negative rake = more paid out than went in.", "",
        "```", df.to_string(), "```", "",
        f"Finishing stacks recorded (ONG): {fin_ok + fin_bad:,} hands, {fin_bad:,} differ from start - put in + won.", "",
        f"Same content across sites: {int((c - 1).sum())} extra copies.", "",
    ]
    if dup_rows:
        lines += ["Folders holding duplicated hand ids (top 10 per site):", "", "```",
                  pd.DataFrame(dup_rows, columns=["site", "folder", "hands"]).to_string(index=False), "```", ""]
    lines += [f"Examples of each issue: {a.out}/hand_checks_examples.csv ({len(ex)} rows)."]
    (out / "hand_checks.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
