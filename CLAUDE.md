# Poker Player

Model that imitates what human No-Limit Hold'em **cash-game** players actually do
(behavioral cloning), NOT what GTO says. Switched from tournaments to cash because
public cash data is far easier to get.

## Environment
- Work happens in WSL (Ubuntu), not the Windows copy at C:\Users\andre\Poker-Player.
- Conda env: `poker` (Python 3.12, conda-forge). `conda activate poker` before anything.
- Tests: `pytest` from the project root (pytest.ini sets pythonpath). 14 tests should pass.
- RAM is limited (~16-24 GB in WSL): never load the full decisions table into pandas. Read only
  needed columns, file by file; text -> category, numbers -> float32.

## Data
- Source: Zenodo "A Dataset of Poker Hand Histories" (PHH format), HandHQ subset only.
  The ACPC hands in that archive are bot-vs-bot and must NOT be used.
- Raw: `data/raw/handhq/<SITE>-<dates>_<stakes>NLH_OBFU/<bb>/*.phhs`
  36,210 files, ~36M hands, July 1–26 2009, 25NL–1000NL, 6 sites. Load with
  `pokerkit.HandHistory.load_all(f)`.
- `data/`, `data.7z` must never be committed.

## Pipeline
- `poker_player/replay.py`: pure-Python replay → one row per decision (state before
  the action + action taken). PHH quirks handled:
  - players ordered from SB; button is last
  - **heads-up blinds are reversed**: files list `[SB, BB]` but pokerkit applies blinds AND antes
    reversed, so p1 posts BB and p2 is BTN/SB and acts first (fixed 2026-12-04;
    `scripts/check_headsup.py` verifies on real data)
  - history codes: F fold, X check, C call, B<to> bet, R<to> raise; lone `/` = new street
    (positions like `BTN/SB` contain a slash, so never split history on `/`)
  - `cbr X` = bet/raise TO X; `????` = hidden cards; showdown `sm` fills hole cards
  - iPoker `inf` stacks → NaN
- `scripts/build_decisions.py --input "data/raw/handhq/*" --workers 8`
  → `data/processed/decisions_v2/<folder>/*.parquet` (adds date, time, seat_count); skips finished
  files, so delete outputs after changing replay logic. `decisions/` (v1) has wrong heads-up
  positions and no dates: do not use.
- `poker_player/features.py`: public-info features (no cards). `scripts/train_main.py`: LightGBM
  fold/call/raise model -> `models/main/`.
- Player tendencies (`scripts/build_player_stats.py` -> `data/processed/player_stats_v1/`, 10 min):
  VPIP, PFR, 3-bet, limp, fold-to-3-bet, c-bet, AF, hands_seen from EARLIER hands only, shrunk toward
  the folder's pre-cutoff population rate (K = 10 or 5 opportunities). Player ids are per site x stakes
  folder; time order = file number, then hand index (timestamps unused). Every dealt player comes
  from the raw `players = [...]` line, so a BB who never acts (walks) is still an opponent: using
  only decision rows would leak that everyone folded. Features: hero_*, opp_* (mean over opponents
  not yet folded), vil_* (last aggressor still in, else the only opponent left).
- `scripts/build_features.py` now writes `features_v3` (70 cols = v2's 46 + 24 player cols, 56 GB,
  same rows/order as v2). `features_v2` is still needed to evaluate `models/main*` without players.

## Decisions made
- Hidden cards: only ~14% of decisions have hole cards (showdowns), and none are folds.
  Plan = two models: (1) main model on ALL decisions with public info only;
  (2) card model later, on showdown decisions.
- Split train/val/test by player and by date, never by random row: train = player buckets 20-99
  (crc32 % 100) up to 2009-07-18; val = buckets 10-19 after; test = buckets 0-9 after.
- Labels: fold / call (check or call) / raise (bet or raise).

## Status / next
- Done: decisions_v2 for all folders (292.7M decisions, 35.6M hands, 199 bad hands);
  `scripts/build_features.py` -> `data/processed/features_v2/` (float32 on disk, 37 GB; train 202.9M,
  val 4.1M, test 4.0M rows); main model trained on 30M train rows -> `models/main/`
  (test log loss 0.6596, acc 72.1%; lookup-table baseline 0.7314). 10M rows gave 0.6608.
- Memory: `train_main.py` streams train rows from disk (lgb.Sequence). 30M rows peaked at 12 GB
  RSS (memmap pages included); lowest MemAvailable 15 GB. All 203M rows will NOT fit this way.
- EDA done (`scripts/eda.py` -> `reports/eda/`, see FINDINGS.md). Key: val/test period is skewed
  vs train (PS 29%->8%, iPoker 21%->32%, higher stakes), so report metrics per site/stakes;
  iPoker (~20% of rows, 32% of test) has no stack info; seat_count missing for 63% of rows.
- Player features: `models/main_10M_players` (features_v3) test log loss 0.6146 vs 0.6608 (-7.0%),
  acc 72.95% vs 72.01%; preflop unraised -11.0%, BTN/SB -11.3%, 2-handed -7.6%
  (`reports/eval/compare_main_10M_players.md`). Top features: hero_limp, hero_vpip.
- Eval: `scripts/eval_main.py --model M --features F` -> `reports/eval/<model>/` (slices vs lookup table,
  calibration). Calibration is good (ECE <= 0.3 pts). Weakest: preflop unopened spots (46% of loss,
  only 6.7% better than table: needs cards), heads-up BTN/SB (0.846), BTN, 2-handed tables.
- Next: iPoker stack lower bound; maybe 60M rows;
  card model on showdown decisions.
- Full to-do list lives in a Claude Sheet (task IDs like 3.5, 4.2 refer to it).