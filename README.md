# Poker Player

[![tests](https://github.com/AndrewLomer/Poker-Player/actions/workflows/tests.yml/badge.svg)](https://github.com/AndrewLomer/Poker-Player/actions/workflows/tests.yml)

Model that imitates what human No-Limit Hold'em **cash-game** players actually do
(behavioral cloning), NOT what GTO says. Switched from tournaments to cash because
public cash data is far easier to get.

## Setup

```bash
conda env create -f environment.yml
conda activate poker
python scripts/download_models.py   # trained models (~100 MB) from the models-v7 GitHub release into models/
pytest
pre-commit install   # once: lint (ruff) and the no-data guard run on every commit
```

## Usage

```bash
python -m poker_player.cli predict --players 6 --stakes 100NLH --actions "p3 f, p4 f, p5 cbr 3" --hero AhKd
python -m poker_player.cli predict ... --explain --vs-hands AsKd,7c2d   # what changes the decision (what-ifs)
python -m poker_player.cli play     # interactive ('why' = what-ifs for the current spot)
#   in play: 'cards p5 Js9s' keeps p5's cards for the whole hand; 'hero AhKd' = the next decision only
#   'show' = actions plus every player's stack, chips in this street, folded / all-in, and the pot
#   the prompt names the player to act ('p6 (BTN) to act, stack 100, 3 to call >'); 'f' / 'cc' / 'cbr X' alone act for them
#   'auto p5' = the model plays everyone else until p5 is to act (or the street / hand ends); 'argmax' = most
#   likely action instead of a random draw, for players with cards only ('a' / 'auto'; without cards the most
#   likely action is nearly always a preflop fold, so those players still draw)
python -m poker_player.cli predict ... --styles "?,loose-passive,?,?,?,?"   # players play real-data styles
python -m poker_player.cli practice --players 6 --seat 4   # you play seat 4 vs the model; stacks reset each hand
python -m poker_player.cli session --players 6 --seat 4    # same, stacks carry over, busted players rebuy
#   your actions: f, c, b X / r X (TO X), allin; also hint, show, session, help, quit. Opponents play their own
#   hidden cards, the board is dealt for you, showdowns are revealed, and each hand ends with a short review.
#   Opponents: --style / --styles (seat 1 first), else a random mix of real styles revealed when you quit.
#   Hands are saved to sessions/<date-time>-<mode>.phhs (--save FILE, --no-save); on quit: your stats and closest style.
python -m poker_player.cli play --load sessions/X.phhs --hand 3   # step through a saved hand: next, goto K, end
python -m poker_player.cli stats    # all saved sessions: results, your stats, by position, spots you were often rare
python -m poker_player.cli practice --web    # play in the browser: http://127.0.0.1:8765 (session --web too)
#   in the page, ⚙ Table settings: seat styles, stacks, pace (next hand) or players / seat / site / stakes / mode
#   (new table); the last settings are kept in sessions/web_settings.json, options typed on the command line win
python -m poker_player.cli stats --web       # browser: result chart, your stats, by position, leaks, hand replays
```

Styles (from clusters of real players): tight-aggressive, tight-passive, loose-aggressive, loose-passive, maniac;
`--style X` = everyone, play mode `style pN X`. A table of chosen styles in the simulator:
`python scripts/style_table.py --styles tight-aggressive,loose-passive,... --out reports/styles/x` (needs no data).

From Python: `poker_player.predict.Predictor().predict(GameState(...))`.
Simulate model players at a table: `python scripts/simulate.py --site PS --stakes 100NLH --hands 30000 --out reports/sim/x`
(needs the data for real-player profiles; see docs/data.md).
Blind review, can you tell the model from real players: `python scripts/review_hands.py make`, then
`python scripts/review_hands.py review`, then `python scripts/review_hands.py score` (each takes `--out reviews/r1`;
needs the data; spots go to reviews/, which is gitignored).

## Rebuilding the data and models

```bash
python scripts/train.py configs/v0.1.yaml --dry-run   # the 27 steps, raw hand histories -> every released model
python scripts/train.py configs/v0.1.yaml             # runs the steps whose outputs are missing
python scripts/train.py configs/v0.1.yaml --var models=models_repro --force   # rebuild models into another folder
python scripts/train.py configs/smoke.yaml            # whole chain on one folder with tiny runs (~10 min)
```

Needs the raw data in data/raw/handhq (docs/data.md), ~215 GB of disk for data/processed and about 12.5 hours on this
machine (8-core CPU, one GPU, 2026-12-10 run; the card-model chain is 7.6 h of it). Settings are the ones recorded in each
released model's meta.json. Not bit-exact (GPU training is not deterministic), but the full rebuild reproduced every
released model's test metrics to 3-4 decimals or exactly (notes: "Full rebuild").

## Documentation (v0.1)

- [docs/spec.md](docs/spec.md): goal, whose behaviour is modelled, inputs and outputs, models, scope.
- [docs/metrics.md](docs/metrics.md): success metrics and where v0.1 stands on each.
- [docs/data.md](docs/data.md): source and licence, splits, processed datasets, decisions data dictionary, validation.
- [docs/model_card.md](docs/model_card.md): intended use, results, limitations.

Data: "A Dataset of Poker Hand Histories" by Juho Kim, Zenodo, doi:10.5281/zenodo.24632964, CC BY 4.0 (HandHQ
subset). For study and simulation only, not for real-time assistance in online play.

License: code under the MIT License (LICENSE). The released models are trained on the CC BY 4.0 dataset above, so
credit it when you redistribute them.

The rest of this README is the project's working notes (decisions, experiments, results in order).

## Environment
- Work happens in WSL (Ubuntu), not the Windows copy at C:\Users\andre\Poker-Player.
- Conda env: `poker` (Python 3.12, conda-forge). `conda activate poker` before anything.
- GPU: RTX 5060 Laptop (8 GB, Blackwell) -> torch must be a cu128+ build (in environment.yml).
- Tests: `pytest` from the project root (pytest.ini sets pythonpath). 145 tests should pass (API tests skip without models/).
- Lint: `ruff check .` (settings in ruff.toml; also in pre-commit and the GitHub run). No `ruff format`.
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
- `scripts/build_features.py` now writes `features_v4` (70 cols, 56 GB, 14 min; same rows/order as v2/v3) =
  features_v3 (v2's 46 + 24 player cols) with stack_bb, eff_stack_bb, spr, call_is_allin set to NaN on iPoker
  (leak, see below). v3 is kept only to reproduce the leaky models; `features_v2` = no player cols.

## Decisions made
- Hidden cards: only ~14% of decisions have hole cards (showdowns), and none are folds.
  Plan = two models: (1) main model on ALL decisions with public info only;
  (2) card model later, on showdown decisions.
- Split train/val/test by player and by date, never by random row: train = player buckets 20-99
  (crc32 % 100) up to 2009-07-18; val = buckets 10-19 after; test = buckets 0-9 after.
- Labels: fold / call (check or call) / raise (bet or raise).
- No class weights or resampling (task 6.2, 2026-12-09): the target is real action frequencies, and reweighting would
  bias them. Rare actions are predicted at their real rates (action calibration 0.1-0.3 pts per class; limps
  calibrated by player type; size buckets incl. min-raises and all-ins within 1 pt of real shares).
- Storage: data/, models/, logs/, dist/ are gitignored. Raw data from Zenodo, processed data rebuilt locally
  (configs/v0.1.yaml), models shipped as a tar.gz on GitHub releases with a SHA256 check (scripts/download_models.py).

## Status / next
- Done: decisions_v2 for all folders (292.7M decisions, 36.0M hands, 199 bad hands);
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
- `models/main` = `main_30M_v4` (features_v4, 30M rows): test log loss 0.6228, acc 72.55%
  (reports/eval/main_30M_v4). `main_30M_players` (v3, 0.6126) was inflated by the iPoker leak: other sites
  are identical, iPoker 0.581 -> 0.613. Always pass `--out reports/eval/<model>` to eval_main.py.
  Peak RSS 18 GB with 70 features: 60M rows will NOT fit with the current streaming approach.
- Card model v1 (preflop, naive): `scripts/build_card_data.py` -> `data/processed/cards_v1/` (shown
  preflop rows, features_v3 columns + hand class 0-168 from `poker_player/cards.py`; 8.8M train),
  `scripts/train_cards.py` (torch MLP, P(class | action, spot), 3 min on GPU) -> `models/cards_v1/`:
  test CE 4.263 nats vs table 4.411 vs dealing odds 5.215. `scripts/card_consistency.py` ->
  `reports/cards/consistency.md`: Bayes with the main model gives hand-class ORDER right but SCALE
  wrong (implied raise AA 159% in unopened CO): showdown bias. Shown rates: call 23%, raise 15%,
  call all-in 94%, raise all-in 59% (shown iff called, which is independent of the shover's cards,
  so all-in rows are unbiased anchors).
- Selection correction (`scripts/fit_selection.py`, `poker_player/cards.correct_range`, 2 tries; NOT
  usable yet). Shown-rate model rho(a,x) (LightGBM on `cards_v1_all` = build_card_data --mode all,
  4,000 files) is fine: log loss 0.412 vs 0.493. Selection s(c) = sigmoid(alpha + g(c)), alpha solved
  per row from rho, g fitted on VAL as the smallest correction with no negative implied folds:
  (1) `--form equity` (g = beta * equity-vs-random z; models/selection_v1, reports/cards/selection.md):
  misspecified, neg. fold mass 3.6% -> 2.0%; pairs over-corrected, AK/AQ and suited connectors not.
  (2) `--form class` (free offset per class x spot type x action; models/selection_v2,
  reports/cards/selection_v2.md): neg mass 3.6% -> 1.1% but ranges implausible (AA folds 38% in an
  unopened CO spot) and anchors fit worse. Lesson: fixing P(c|a,x) after the fact with a shared
  selection term cannot absorb spot-to-spot errors; "minimum correction" is the wrong criterion.
- Direct policy model (`scripts/train_policy.py`): one MLP gives pi(a | c, x) for all 169 classes (softmax,
  folds >= 0) plus a shown-rate model s_a(c,x) = sigmoid(alpha(x) + g[spot,a,c]); cards are latent on hidden
  rows. Data: `cards_v2_preflop` (build_card_data --mode preflop --limit-files 6000: every preflop decision incl.
  folds) + `--shown-data data/processed/cards_v2` (all shown rows; hidden rows weighted 36210/6000) +
  `--first-only` (dealing-odds prior holds only on a player's first preflop decision). Current:
  `models/policy_v4` (reports/cards/policy_v4.md, 7 min): implied action loss 0.6098 vs main 0.6109 on the same
  rows; shown rates calibrated; all-in anchors now consistent (implied strength of all-in callers 1.00 vs shown
  0.91; all-in raisers <=15bb 1.14 vs 1.10, 15-30bb 1.68 vs 1.63). Remaining oddity: AA "folds" 12% unopened CO.
  policy_v1-v3 were fit on leaky features: superseded. Card model `models/cards_v2` (cards_v2, leak-free):
  test CE 4.270 (v1 4.263).
- iPoker leak (found and fixed 2026-12-05): iPoker stacks are known only for players who later go all-in
  (0% of fold rows, ~7% of call/raise rows), so a known stack gave away the action. Fixed in
  `features.build_features` (STACK_DERIVED -> NaN on IPN; test_ipoker_stacks_masked).
- AA-fold oddity (looked into 2026-12-05): NOT a data problem, an identification problem. Shown rows only pin
  down pi(a|c,x) * s_a(c,x); where shown rates are low (unopened opens ~15-28%, BB vs raise) the split between
  "plays more" and "shown more" for one class is set by model shape, not data. Held-out NLL is identical for
  `--g-form free|strength|both` (0.9728/0.9728/0.9727) yet premium folds range 10-20% (models/policy_v5_*).
  Where s ~ 1 (facing an all-in) it is identified and the model is about right: AA call 94% vs data ~100%
  (95% CI 97-152%), QQ 97% vs 97%, AQo 50% vs 51%; KK/AKs/AKo somewhat too high (98/90/80% vs 86/67/63%).
  Fix needs a prior, not more data. policy_v4 stays current.
- Monotone-fold prior (`--mono-penalty`, `MonotoneFold` in train_policy.py: fold(c) <= min fold of hands >= 1.5 sd
  weaker, equity vs random) tried 2026-12-05, NOT adopted. Without detaching the weaker side (policy_v6_mono1/10):
  premiums fold ~0.1-1% but small suited hands get pushed to fold (54s unopened CO 31% -> 85%). Detached
  (policy_v7, current code): premiums ~3% but other strong hands drift up (AKo unopened CO 14%, BB vs raise 27%).
  Action loss identical in all (0.6097-0.6098), val NLL 0.9728-0.9736. Lesson: in low-showdown spots the WHOLE
  strength -> fold shape is weakly identified, not just AA; any prior picks a point on a flat ridge, and
  equity-vs-random is a poor strength order (undervalues suited connectors).
- Structural shown rate s = q(x) * t(c) (q = chance an opponent continues, card-independent) checked first and
  NOT built: q for a 6-handed CO open = 0.565 (300 files; shown | open 0.128, shown | contested 0.224, only 13 of
  1,599 shown hands uncontested). The bound s <= q only forces raise(AA) >= 0.246 / 0.565 = 0.44; policy_v4 has
  s(AA) = 0.28, far below q, so it cannot bind. Identifying the preflop strength -> fold shape in low-showdown
  spots needs a card-conditional model of LATER streets (same hidden-card problem) or an explicit prior.
- Premium rule (`poker_player/policy.py`, a PRIOR, not learned): fold = 0 for AA KK QQ JJ AKs AKo on a player's
  first preflop decision facing <= 1 raise when calling is not all-in (`premium_rule_rows`, `apply_premium_rule`);
  call/raise keep their ratio. Applies to 98% of first preflop decisions; policy_v4 action loss 0.60977 -> 0.60981.
- Bet sizing (task 1.2): `poker_player/sizing.py` = 15 buckets, valid set depends on context: preflop raise as a
  multiple of the bet faced (min <=2.05x, ~2.5, ~3, ~3.5, ~4, 4.5x+), postflop bet as a fraction of the pot (<0.4,
  ~0.5, ~0.7, ~pot 0.85-1.15, overbet), postflop raise multiple (min, 2-3.25x, 3.25x+), all-in anywhere. Bet level
  faced = amount_to - put_in + to_call. `build_card_data.py --mode sizing` -> `data/processed/sizing_v1` (every
  bet/raise, features_v4 columns + size.i8; train 37.1M, val 0.79M, test 0.77M; 11 GB, 10 min).
  `scripts/train_sizing.py` (LightGBM multiclass, impossible classes zeroed at prediction) -> `models/sizing_v1`
  (6M rows, stopped at 76 rounds, 12 min), reports/sizing/sizing_v1.md: test log loss 1.127 vs lookup table 1.481
  (-24%), accuracy 53.8% vs 41.9%, within one bucket 79.6% vs 73.1%, calibration error 0.42 pts, bucket shares
  within 1 pt per context. Weakest: river (1.31). Top features: to_call_bb, board_n, pot_bb, hero_limp.
- Player sizing tendencies (`scripts/build_sizing_stats.py --workers 3` -> `data/processed/sizing_stats_v1/`, 53 min;
  resumable, skips complete folders; 6 workers crashed WSL on memory): hero open_mult, open_min_rate, reraise_mult,
  bet_frac, postflop_raise_mult, allin_rate (+ opens_seen, bets_seen) from EARLIER hands only, shrunk to the folder
  population (K 5, all-in K 10). `build_card_data.py --mode sizing --size-stats data/processed/sizing_stats_v1`
  -> `data/processed/sizing_v2` (78 cols, 12 GB, 10 min). `models/sizing_v2` (same settings as v1, 8.5 min):
  test log loss 0.909 vs v1 1.127 (-19.4%), acc 64.4% vs 53.8%, within one bucket 85.9% vs 79.6%, ECE 0.14 pts.
  Preflop -28%, flop -10%, turn -7%, river -3%. Leak check: gain is ~0 for players with no history (opens_seen 0:
  1.8%, bets_seen 0: 0.2%) and grows with history (500+ earlier opens: -34%). sizing_v2 is current.
- Card-dependent preflop sizing probe (`scripts/sizing_cards_probe.py`, 7 min, NAIVE: shown rows only;
  reports/sizing/sizing_cards_probe.md): on 66K shown preflop raises, adding the hand class improves log loss
  0.930 -> 0.910 (-2.1%; opens -2.4%, 3-bets -1.4%, 4-bets -2.2%). hand_class is only 5% of gain. Strong hands open
  a bit bigger (AA-QQ 3.41x, AK 3.46x) than small pairs (3.24x), suited connectors (3.14x) and weak offsuit (2.78x,
  31% min-raises vs ~9% for premiums). Showdown selection shifts sizes MORE than cards do: sizing_v2 scores 0.961 on
  these rows vs 0.930 for the same no-cards model fit on shown rows (+3.3%), mostly from all-ins (shown far more
  often); excluding all-ins the gap is 0.5%. So a naive shown-row card model would over-predict all-ins.
  Proposed fix (not built): card tilt r(size,c,x) = P_cards / P_public (both fit on shown rows, so size-only
  selection cancels) applied to sizing_v2, then rescaled (Sinkhorn, per spot) so the policy_v4 raise range
  averages back to sizing_v2's P(size|x). Unidentified part: card x size interaction in showing.
- Preflop card sizing fix BUILT: `poker_player/models.py` `CardSizer` = the tilt above with `models/sizing_cards_v1`
  (= the probe's public/cards LightGBMs) + `ipf` rescaling on first preflop decisions (range = `Policy.raise_range`).
  Eval (`scripts/eval_sizing_cards.py` -> reports/sizing/sizing_cards_v1.md, 12 min): shown test raises log loss
  sizing_v2 0.958 -> fixed 0.942 (-1.7%; naive 0.906 but it is fit to the shown selection: its all-in loss 0.558 vs
  0.801). All-in anchor (unbiased): log P(shown class | all-in) range only -3.798, fixed -3.775, naive -3.771; implied
  shover equity 0.639 vs truth 0.643 (range only 0.652). All-in share of opens: fixed 0.69% = sizing_v2, naive 1.27%
  (1.8x too many). Model view (all unopened first-decision opens): AA-QQ 3.27x / min-raise 9%, 88-22 3.21x / 11%,
  suited connectors 3.13x / 14%, weak offsuit 3.10x / 16%; small pairs and weak hands shove ~2-3x as often as AA-QQ.
  Small effect, consistent with the data; adopted for the API.
- Inference API (tasks 8.1/8.2): `poker_player/predict.py`. `GameState` (pydantic; PHH order SB first, button last,
  heads-up p1 = BB; actions "pN f|cc|cbr X", "d db Cards"; chips; site/stakes; optional hero_cards, PlayerStats) ->
  `Predictor().predict(state, mode="sample"|"argmax")` -> `Decision` (action, raise-to amount, action_probs, size
  buckets with representative amounts clipped to the legal range, legal ranges, main-model SHAP reasons). Replays
  with pokerkit one action at a time (rejects out-of-turn, illegal sizes, no actor, hero cards on board), then
  replay_hand + build_features with a dummy action, so features = training path. Action: main model, or policy_v4 +
  premium rule preflop with hero_cards; size: sizing_v2, or CardSizer preflop / PostCardSizer postflop with hero_cards.
  Unknown player stats -> `models/population_v1.json` (`scripts/build_population_defaults.py`: value of each stat for
  players with no history, per site x stakes). `poker_player/nets.py` now holds Prep and PolicyNet (moved from
  train_cards/train_policy, which import them). `scripts/check_predict_features.py`: API features = training features
  on 300 real 6-max hands (2,347 decisions) and 200 heads-up hands (754), all 46 public columns, actor always right.
  pydantic added to environment.yml.
- Postflop hand strength (task 4.1): `poker_player/handstrength.py` `hand_features(hole, board)` -> HS_COLS (14: made
  category, board category, improves, pair kind (over/top/2nd/lower/underpair), top-pair kicker, set, trips, two pair
  with both, flush draw, nut flush draw, backdoor FD, straight outs (2 = OESD, 1 = gutshot), overcards, nut flush).
  Pure Python, lru_cache, ~24K rows/s uncached; tests/test_handstrength.py. `build_card_data.py --mode sizing
  --size-stats data/processed/sizing_stats_v1 --hand-strength` -> `data/processed/sizing_v3` (= sizing_v2 + HS_COLS,
  92 cols, 14 GB, 14 min; HS NaN when cards hidden or preflop). Probe: `scripts/sizing_cards_probe_postflop.py`.
  Probe result (models/sizing_cards_post_probe, reports/sizing/sizing_cards_post_probe.md, 18 min, 5M shown rows,
  NAIVE): shown-row log loss public 1.012 -> cards 0.995 (-1.7%); flop -0.7%, turn -1.1%, river -3.9% (1.187 ->
  1.141). River bets are polarized: straight+ 0.68 pot, sets 0.65, air 0.62 vs two pair 0.54, top pair 0.52, weak
  pair 0.49; overbet/all-in 12% for sets/straights vs 5-6% for one pair. Flop sizes barely depend on hand (0.63-0.69).
  hand_class (5%) carries more gain than any hs_* column (hs_cat 0.9%). Selection as preflop: sizing_v2 scores 1.040
  on shown rows vs 1.012 public-on-shown. Caveat: river "air" shown = bluffs that got called; big bluffs get called
  less, so if anything the true air sizes skew larger.
- Postflop card sizes in the API (2026-12-05): `models.PostCardSizer` = tilt r = P_cards/P_public from
  `models/sizing_cards_post_v1` (copy of the probe models) applied to sizing_v2 and renormalized, NO rescaling (no
  postflop range); r clipped to [1/5, 5], `strength` shrinks the log-tilt (default 1). Used by `Predictor` postflop
  when hero_cards are given (board from the "d db" actions). Postflop ACTIONS still ignore cards. Example river
  (Ks8h4d2c7s, single-raised pot, checked to hero): mean bet 0.61 pot without cards; 65 straight 0.74, set 0.70,
  air 0.65-0.66, AK top pair 0.61, K9 0.57. Strength uncertain (card x size selection not corrected).
- CLI (task 8.3): `python -m poker_player.cli predict --players 6 --stakes 100NLH --actions "p3 f, p4 cbr 3" --hero
  AhKd [--json] [--samples N] [--state spot.json]` and `python -m poker_player.cli play` (interactive: type PHH
  actions, `hero AhKd`, `?` predict, `a` let the model act, undo/show/reset). Table options: --players --stack
  --stacks --bb --sb --ante --site (PS FTP IPN ONG PTY ABS) --stakes. tests/test_cli.py.
- Postflop card-dependent actions, started 2026-12-05 (task 4.x). KEY FINDING (missing-at-random check, 36 files):
  share of players reaching showdown whose cards are shown: ABS 100%, ONG 100%, PTY 99.5% on every street; FTP and
  IPN ~100% except river (79% / 59%: losers muck); PS ~75% everywhere (even preflop all-ins). Players not reaching
  showdown: shown <= 0.7% (ONG 3%, voluntary). So on ABS/ONG/PTY hidden cards are missing at random GIVEN THE WHOLE
  HAND's public sequence: model each player-hand with ONE latent combo across all decisions and the plain likelihood
  is valid, no shown-rate model. This should also identify the preflop strength -> fold shape (policy_v4's AA-fold
  problem came from looking at one decision at a time).
  * `poker_player/combos.py`: 1,326 combos (card id = rank*4 + suit, rank 0 = deuce), `combo_features(boards)` =
    HS_COLS for every combo on many boards in torch (tests/test_combos.py: equal to handstrength.hand_features);
    ~7K boards/s on GPU, ~2.9 GB per 1,024 boards.
  * `scripts/build_traj_data.py` -> `data/processed/traj_v1` (4,000 of 13,684 ABS/ONG/PTY files, 2 min, 6.5 GB):
    per split X.f32 (features_v4), y.i8, board.i8 (card ids at decision), start.i64 (trajectory offsets), combo.i16
    (-1 hidden; set only when the player reached showdown), dead.i64 (other players' showdown cards). Train 13.9M
    trajectories / 22.1M decisions, val 352K / 534K, test 310K / 478K. 6.7% of trajectories shown, mean 1.6 decisions.
  * `poker_player/trajnet.py` TrajNet: x -> MLP -> A h; card input (class embedding + class numerics, + HS one-hots
    postflop) -> MLP -> g; log pi = log_softmax(out(gelu(A h + g)) + base(h)), fold masked when not facing a bet.
    Preflop scores 169 classes, postflop 1,326 combos (unique boards per batch).
  * `scripts/train_traj.py`: hidden -log sum_c prior pi..., shown -log prior(c*) pi(c*); prior uniform over combos not
    clashing with final board / dead cards. Eval: predictive P(a_t | x_t, earlier own actions) vs main model by street,
    hand reading on shown hands, preflop class table. ~8.5K trajectories/s (27 min per 13.9M epoch), 2.7 GB GPU.
    Smoke (1.1M traj, 4 min): predictive 0.633 vs main 0.622 (undertrained).
  * `models/traj_v1` (8M traj, 3 epochs, 54 min, lr 1e-3; reports/traj/traj_v1.md): PREFLOP IS NOW IDENTIFIED with no
    prior: AA/KK/QQ/AK fold 0.00-0.1% unopened CO/BTN and <= 3% facing one raise; 72o folds 98-99%; K9o CO 79% vs BTN
    52%; facing 2+ raises AA folds 1%, AKo 34%. Hand reading on shown val hands: +1.14 nats on the true combo.
    But predictive action loss 0.6304 vs main 0.6270 (+0.5%; preflop +0.1%, flop +1.1%, turn +1.4%, river +2.1%):
    the public part is weaker than the 30M-row LightGBM. Val loss noisy (1.33-1.48).
  * `--main-offset` (main model log probs added as a fixed logit offset, so the net learns only card effects):
    models/traj_v2 (lr 5e-4, 58 min): 0.6293 vs main 0.6270; hand reading +1.18 nats; preflop table as v1.
  * `scripts/diag_traj.py` found the cause: v1/v2 masked fold when not facing a bet, but such folds exist in the data
    (preflop 0.2%, postflop 0.06-0.15%), each costing ~27 nats. Facing a bet, traj_v2 already beat main preflop
    (0.6266 vs 0.6269), flop (0.8165 vs 0.8190), turn (0.7891 vs 0.7907); river facing a bet slightly worse
    (0.8088 vs 0.8064, over-predicts river folds 0.580 vs actual 0.549). Mask removed -> models/traj_v3.
  * `models/traj_v3` (no fold mask, --main-offset, lr 5e-4, 8M traj x 3 epochs, 57 min;
    reports/traj/traj_v3.md). Predictive action log loss vs main, val: all 0.6257 vs 0.6270 (-0.20%), preflop first
    -0.05%, preflop later -1.5%, flop -0.23%, turn -0.47%, river -0.75%; TEST: all 0.6347 vs 0.6360 (-0.21%),
    preflop -0.10%, flop -0.26%, turn -0.42%, river -0.98%. Better than main in every street x facing slice (river
    facing a bet 0.8020 vs 0.8064) and gains grow with the number of earlier own decisions. Hand reading on shown
    hands +1.35 nats val / +1.32 test. Preflop table (no prior): AA/KK/QQ/AK fold <= 0.1% unopened, 72o 98%.
    The gains are small because cards are unknown in this test; the point is pi(a | cards, x) for the API.
  * IN THE API (2026-12-05): `models.TrajModel` (preflop(X) -> n x 169 x 3; predict(X, hole, boards) -> n x 3 for
    known cards, combo features computed for the hero's combo on the current board; main-model offset). Predictor uses
    it for ACTIONS whenever hero_cards are given, on every street, replacing policy_v4 + premium rule (policy_v4 is
    only a fallback if traj files are missing); its 169-class preflop output also gives the raising range for the
    CardSizer rescaling. Applied to all sites (trained on ABS/ONG/PTY; site feature + main offset carry the rest).
    Spot checks (100NL 6-max, K84 flop single-raised pot): BB vs c-bet folds set 1%, AK 4%, K9 6%, 65 (gutshot+BDFD)
    31%, T9/QJ air 81-83%; river checked to the raiser on K842 7: straight/set bet 94-96%, AK 83%, K9 61%, air 22-29%,
    33 13%; river BB facing 2/3 pot: straight raises 68%, AK/K9 call 77-85%, air folds 93-95%. Preflop BTN vs CO open:
    AA fold 0.1%, AK 3.5%, 76s 56%, 72o 99%. Sizes unchanged (sizing_v2 + card tilts).
  * `train_traj.py --chunk-traj N`: trains on N-trajectory chunks loaded one at a time (next one prefetched in a
    thread), for data larger than RAM.
  * `models/traj_v4` (2026-12-06): same settings as v3 on ALL clean-site data
    (data/processed/traj_full: 13,684 files, 47.4M train trajectories / 75.5M decisions, 22 GB; built in 8 min),
    --chunk-traj 6000000 --epochs 2 (~95M trajectories seen, 213 min; reports/traj/traj_v4.md). Same traj_full sets,
    `diag_traj.py --data data/processed/traj_full --n 400000` (logs/diag_v3_v4.log), change vs main:
    TEST all v4 -0.39% / v3 -0.21%; preflop -0.23/-0.11, flop -0.52/-0.30, turn -0.74/-0.41, river -1.28/-0.84;
    VAL all -0.39/-0.23, river -1.20/-0.76. Hand reading test 1.377 vs 1.340 nats. v4 better in every street x facing
    slice. Both over-predict river folds facing a bet (test actual 0.544, v4 0.563, v3 0.562, main 0.558).
    BUT v4 is softer on preflop premiums: AA fold unopened 2-10% (v3 0-0.1%), vs a 3-bet 20-43% (v3 1.5-3%), and AA
    folds MORE than QQ. The scores can't catch this: the preflop predictive test has no cards (only marginal
    fold rates) and hand reading only scores showdown hands, which never folded, so pi(fold | premium) is weakly
    identified by the latent-card likelihood. So the API then used v3 preflop, v4 postflop (Predictor traj_preflop / traj).
    Postflop spot checks v4 ~ v3, slightly sharper (flop vs c-bet K9 folds 3% vs 6%, QJ air 92% vs 88%).
  * Preflop fold monotonicity (2026-12-06): `trajnet.dominance_edges` = 364 (strong, weak) pairs of the 169 classes
    (RR > (R-1)(R-1), RR > R(R-1)s, suited > offsuit, same gap both cards higher, better kicker except A6 > A5), NOT an
    equity order (that earlier pushed suited connectors to fold, see policy_v6/v7). `mono_penalty` = summed
    max(0, log P(fold|strong) - log P(fold|weak)) per preflop row; `train_traj.py --mono W` adds W * that per
    trajectory, `--init` fine-tunes. `scripts/preflop_mono_check.py` prints premium folds + violations in 6 API spots
    per site (unknown 6-max table). Violations: v3 4.2 total (all edges <= 0.14), v4 10.4 (AA > KK +0.25..+0.51).
    Fine-tune of v4 with --mono 1 (12M traj, 1 epoch, lr 2e-4, 32 min; models/traj_v5_mono): violations 0, AA fold
    unopened 0.1-0.7% (v4 1.8-9.6%), vs 3-bet 1.9-4.9% (v4 23-43%); val loss vs main -0.406% (v4 -0.399%): the
    constraint costs nothing. tests/test_trajnet.py.
    From scratch on all data with --mono 1 (models/traj_v6, v4 settings, 221 min; logs/diag_v5_v6.log): NOT better.
    Test vs main v6 -0.38% / v5_mono -0.39% / v4 -0.39% (streets within 0.03 pts), hand reading 1.376 / 1.378 / 1.377.
    Violations 0, but the whole premium range drifts up (flat ridge again): PS AA fold UTG 1.6%, vs 3-bet 15%, AKo
    UTG 18% (v5_mono 0.7% / 4.9% / 5.2%, v3 0.1% / 3.0% / 1.9%); ABS/PTY AA 0.2-0.8% unopened, 5% vs 3-bet. So the
    order is fixed by the penalty but the premium fold LEVEL is still weakly identified and differs between runs
    (why the fine-tune landed lower is not known).
  * In the API 2026-12-06 to 12-07 (replaced by traj_v7_river): `models/traj_v5_mono` for actions on EVERY street (Predictor traj = traj_preflop =
    models/traj_v5_mono; the two options remain so preflop can point elsewhere). Test vs main -0.39% (= v4; preflop
    -0.23% vs v3's -0.11%), no monotonicity violations, premiums near v3 (worst case PS: AA fold UTG 0.7%, vs 3-bet
    4.9%, AKo UTG 5.2%). Postflop spot checks = v4 within 1-3 pts. v3/v4/v6 kept on disk, unused.
  * Next: other sites (FTP/IPN need a river muck model).
  River sizing is still weakest (1.27).
- End-to-end API eval (task 7.1, 2026-12-06): `scripts/eval_api.py --files-per-folder 4 --max-dec-per-file 300
  --cards` -> reports/eval/api (report.md, decisions.parquet; 24 min). Test-player decisions rebuilt from raw hands as
  GameStates with every player's earlier-hand stats (player_stats_v1 by hand_idx, sizing_stats_v1 by hand_id) and
  scored through Predictor.predict. iPoker skipped (API needs stacks); FTP 100/200NL, ONG 50/100NL, PS 25NL have no
  post-cutoff hands. 30,970 decisions, 28 folders: action loss 0.6275, acc 72.3%; size loss 0.865 (acc 65.6%) on 6,178
  bets/raises; joint 0.800 per decision. River weakest (size 1.21, size acc 46%, action acc 66%). Per site joint: FTP
  0.749, PS 0.799, ABS 0.806, PTY 0.807, ONG 0.847. API = components: action 0.6275 vs main 0.6262, size 0.8649 vs
  sizing_v2 0.8650; the whole action gap is the fold-for-free rule (6 folds in 7,088 free-check spots get p = 0;
  without them API 0.62493 vs main 0.62511).
  DECISION (user, 2026-12-06): keep P(fold) = 0 when checking is free (costs 0.0026 nats/decision; cleaner play).
  With hero cards on shown hands (selected on later actions, so the action loss there is biased): size loss
  0.912 vs 0.921 public. Profiling found Predictor.reasons ran SHAP even for n_reasons=0 (0.35 s/call): fixed.
- Spot-check tests (task 7.4, 2026-12-06): `tests/test_spots.py`, 30 tests on all 6 sites (100NL 6-max, unknown
  players): premiums rarely fold preflop (AA < 2% unopened, < 10% vs a 3-bet), 72o folds > 80%, zero preflop
  monotonicity violations, flop defence and river value-bet/fold behaviour follow hand strength, no folding when
  checking is free. Bounds leave room around traj_v5_mono (measured values in comments); traj_v4 fails 13 of them.
  Found a weakness (fixed by traj_v7_river, below): facing a 2/3-pot river bet on K8427, the nut straight folded
  6-15% and a set 6-10%.
- River fold monotonicity (2026-12-07): with v5_mono strong river hands sat on a fold floor out of order with pairs
  (river vs bet, ABS / PS: best pair 7% / 7%, two pair 12-18% / 11-15%, set 6-8% / 10-14%, nut straight 6% / 13%):
  rare strong hands' fold rates are weakly identified (folded cards are never shown), as preflop premiums were.
  On the river the made-hand category is an exact showdown order, so `trajnet.river_mono_penalty` (`train_traj.py
  --river-mono W`) penalises log P(fold) of a combo above the lowest log P(fold) in any LOWER category, on river rows
  facing a bet (flop/turn excluded: draws). Fine-tune of v5_mono with --mono 1 --river-mono 1 (12M traj, 1 epoch,
  lr 2e-4, 39 min) -> `models/traj_v7_river`: river vs bet ABS / PS two pair 3% / 5%, set 1% / 2%, nut straight
  0.4% / 0.9% (IPN, never trained on: 3% / 5%); the turn improved too (two pair 2-3%, was 11-16% on PS). Test loss
  unchanged (all -0.39% vs main, river 0.6468 vs 0.6465; val -0.41% vs -0.40%; hand reading 1.376 vs 1.378;
  logs/diag_v7_river.log). IN THE API on every street (2026-12-07); spot test `test_strong_river_hands_rarely_fold`
  (nuts < 5%, set < 8%, nuts <= set <= top pair) fails v5_mono on all 6 sites. Models release: models-v2
  (dist/poker-player-models-v2.tar.gz, traj_v7_river instead of traj_v5_mono; scripts/download_models.py).
- PokerStars / Full Tilt showdown visibility (2026-12-07, 40-120 raw files per site; scripts in the session, not kept):
  at showdown WINNERS are always shown (PS, FTP, ABS 100%); LOSERS: ABS 100%, PS 46%, FTP 65%. So a hidden showdown
  hand on PS/FTP is always a loser: hidden cards are NOT missing at random, and the ABS/ONG/PTY likelihood would be
  biased there. Winnings are public, so the loss itself is known. FTP follows the rules: losers are shown 100% if they
  were last aggressor or all-in before the river, else 44% (river mucks). PS does not: losers all-in before the river
  are shown only 52% (real PS always tables all-ins), so much PS hiding is a recording artifact.
  Card-dependence test (2-way, single winner; winners' cards are always visible): if hiding ignored the loser's
  cards, winners would look the same whether the loser was shown or hidden. PS all-in before river: same (winner two
  pair+ 71.7% vs 70.7%, preflop equity 0.663 vs 0.658) -> card-independent there. River, loser CALLED: hidden losers
  lost to far stronger winners (PS two pair+ 70% vs 42%; FTP 64% vs 43%) -> beaten callers muck, close losers show:
  card-dependent. River, loser was last aggressor (PS): mild (51% vs 59%).
  Plan: (1) exact 7-card hand ranks for all 1,326 combos on a board (torch) so the likelihood can require a hidden
  loser's combo to LOSE to the winner's shown hand; (2) a loser show-rate model s(shown | loser combo vs winner, public)
  inside the latent-card likelihood (hidden loser: sum_c prior pi 1[c loses] (1 - s); shown loser: pi s), anchored by
  ABS/ONG/PTY where everything is shown; (3) check it on ABS by hiding losers with a known PS-like rule and confirming
  the fit recovers the full-data model; (4) rebuild traj data with outcomes for all sites, train with PS/FTP(/IPN).
  Step 1 DONE (2026-12-07): `combos.hand_ranks(boards)` -> (B, 1326) exact showdown rank (category * 13^5 + five
  tie-break ranks; equal = split) + ok mask, complete boards only. Every pair order matches pokerkit's StandardHighHand
  on 70 boards x 35 combos incl. wheel, straight flushes, quads, two trips, three pairs (tests/test_combos.py).
  1,024 boards in 0.18 s on GPU, ~1 GB peak.
  Step 2 DONE (2026-12-07): `build_traj_data.py` now also writes per trajectory sd.i8 (0 no showdown, 1 won, 2 lost,
  3 lost with no winner cards known), beat.i16 (best winner's combo), cond.i8 (0 all-in before river, 1 river last
  aggressor, 2 river called), fboard.i8 (final board) and site.i8, from the raw .phhs (TOML; table key = hand idx + 1;
  winnings). Smoke build PS/ABS/FTP 60 files (24 s): winners shown 100% everywhere, PS losers 46.2%; all 4,616 shown
  losers rank below the recorded winner. `trajnet.ShowModel` (alpha/beta/gamma per site x cond: logit = alpha +
  beta * category gap / 8 + gamma * same category) + `trajnet.showdown_logterm` (-inf for combos that collide with the
  final board or do not lose to the winner; log s / log(1 - s) otherwise); `train_traj.py --showdown [--show-lr 1e-2]`
  adds it for lost trajectories; alpha starts at the observed show share (with zeros and the network's lr it did not
  move in 700 steps). show.pt saved next to model.pt; learned rates in the report. Smoke fine-tune of v7_river (2 min):
  ABS and FTP all-in/last-aggressor losers ~100%; FTP river callers 22% (same category) .. 16% (3 below); PS all-in
  50-52% flat; PS river last aggressor 64-66%; PS river callers 41% / 29% / 23%: matches the winner-strength test.
  Step 3 DONE (2026-12-07), result MIXED. `build_traj_data.py --synthetic-hide` hides ABS showdown losers by a known
  PS-like rule (SYN_RULE: all-in 50%, river last aggressor 65%, river callers 41% / 29% / 23% for same category / 1 /
  3 below; deterministic per hand x player; also removed from others' dead cards; features identical).
  data/processed/traj_abs_full and traj_abs_hide (all 1,266 ABS files, 4.8M train trajectories, 130,979 losers
  hidden). Three models trained identically from scratch (--main-offset --mono 1 --river-mono 1, lr 5e-4, 3 epochs,
  ~46 min each): A models/syn_full (full data), B models/syn_hide_naive (hidden, plain likelihood), C
  models/syn_hide_sd (hidden, --showdown). `scripts/synthetic_check.py` scores them on the FULL val/test
  (reports/traj/synthetic_check_val.md, _test.md; ~1,900 shown winners and 1,900 shown losers per split).
  * Show rates: C recovers the rule almost exactly (all-in 0.48-0.51 vs 0.50; last aggressor 0.65-0.66 vs 0.65;
    river callers 0.415 / 0.289 / 0.252 / 0.219 / 0.162 vs 0.410 / 0.290 / 0.259 / 0.230 / 0.179 for gap 0/1/2/3/5).
  * Losers (where hiding bites): C closes about 2/3 of B's gap to A. Hand reading val A 1.024 / B 0.988 / C 1.013,
    test 1.115 / 1.080 / 1.102; river callers val 1.068 / 1.015 / 1.053, test 1.142 / 1.094 / 1.130. Card-conditional
    action loss of losers val 0.530 / 0.539 / 0.532, test 0.504 / 0.513 / 0.507; on river decisions C = A.
  * BUT winners are read worse by C than by A and B on both splits (val 1.319 / 1.325 / 1.303, test 1.414 / 1.421 /
    1.395; card-conditional loss 0.505 / 0.504 / 0.509 val), so over all shown hands C ~ B (val 1.175 / 1.160 /
    1.161, test 1.267 / 1.253 / 1.250).
  * Seed repeat (2026-12-07; models/syn_full_s1 = A2, models/syn_hide_sd_s1 = C2, seed 1, same settings) and paired
    differences vs A on the same trajectories (+- 1.96 SE; synthetic_check.py): REPLICATED. A2 - A is within noise
    everywhere (|diff| <= 0.007, all shown +0.002 / +0.001 val / test). C2 - A matches C - A: winners -0.016 / -0.014
    (C -0.016 / -0.019), losers -0.010 / -0.014 (C -0.012 / -0.013; B -0.037 / -0.035), all shown -0.013 / -0.014
    (C -0.014 / -0.016; B -0.015 / -0.014). So the showdown model's winner deficit is real (~4 SE), it removes ~2/3 of
    the loser bias, and over all shown hands it ties the naive model. Card-conditional action loss over all shown
    hands A 0.5174 / A2 0.5175 / B 0.5213 / C 0.5203 / C2 0.5208 (val). Predictive action loss differs by seed as much
    as by model (val A -0.230% vs A2 -0.203% vs main), so it cannot rank B and C.
  * Winner deficit DIAGNOSED (2026-12-07; scripts/syn_diag_winners.py, scripts/syn_diag_decisions.py; val + test
    pooled, paired vs A): NOT a bug; it is the information hiding destroys. (1) C's deficit is uniform: winners whose
    opponent was hidden -0.017 vs shown -0.018, same across situations, hand categories and hand lengths; losers
    shown / hidden -0.011 / -0.014. B's error is local instead (hidden losers -0.044, river-caller winners +0.035).
    (2) Joint gradient clipping ruled out: show-model gradient 0.003 vs network 0.17-14, clip never binds on it.
    (3) Card-conditional action loss by street x action: C's extra loss is only on CALLS facing a bet before the
    river (C / C2: preflop +0.006 / +0.010, flop +0.010 / +0.014, turn +0.009 / +0.013), i.e. the lines of later
    losers, whose cards are hidden; on the river, raises and checks C = A within noise. B has the same early-call cost
    (+0.004 / +0.012 / +0.010) PLUS bias where hiding depends on cards: raises flop +0.019, turn +0.066, river +0.080,
    river calls +0.028, checks -0.010..-0.015 (over-confident). Its bias toward reading showdown lines as strong is
    what makes it look good on winners. Conclusion: the showdown model is unbiased and keeps the information that is
    left; hidden losers are worth less than shown ones, but naive training would add systematic river errors.
  Step 4 DONE (2026-12-07/08). Visibility check (150 files per site): winners shown 100% on FTP/IPN/PS/ONG, PTY 99%;
  IPN losers: all-in before river 100%, river last aggressor 40%, river callers 1.5% (almost all muck). All 6 sites in.
  `data/processed/traj_all` (build_traj_data.py --sites ABS FTP IPN ONG PS PTY, 36,210 files, 60 GB, 5.3 h: the raw
  .phhs outcome parse is slow): train 131.1M trajectories (PS 40.9M, PTY 26.5M, IPN 25.7M, FTP 17.2M, ONG 16.0M, ABS
  4.8M), val 2.7M, test 2.6M; 3,820 lost with no winner cards known.
  FOUND: traj_v7_river (in the API) never saw FTP/IPN/PS, so their site embeddings are still RANDOM INIT: on traj_all
  test its predictive action loss is WORSE than main there (FTP +10.4%, PS +9.0%, IPN +4.0%; preflop FTP +14.9%, PS
  +13.2%). The API uses it on every site with hero cards. Spot tests did not catch it (they test orderings/extremes).
  Fixes in train_traj.py: (1) a fine-tune (--init) now reuses the starting model's Prep (it refitted on the new data:
  127 vs 125 inputs here; earlier fine-tunes only worked because the data were the same); (2) the showdown term is
  dropped for inconsistent records (a shown "loser" whose cards beat the recorded winner, e.g. PTY split/side pots;
  log 0 made the loss NaN at step 500); (3) --sites to train on a subset. tests/test_trajnet.py covers (2).
  Fine-tunes of v7_river, 24M trajectories x 1 epoch, --showdown --mono 1 --river-mono 1, lr 2e-4, chunks of 6M:
  `models/traj_v8_all` (all sites, 60 min) and control `models/traj_v8_clean` (ABS/ONG/PTY only, 67 min).
  `scripts/eval_traj_sites.py` (reports/traj/sites_v8.md, test, up to 150K trajectories per site), change vs main:
  all sites pooled v7 +4.04%, v8_clean +4.35%, v8_all -0.373%. v8_all beats main on EVERY site and street (all: ABS
  -0.43, FTP -0.36, IPN -0.28, ONG -0.46, PS -0.36, PTY -0.37; river -0.92 .. -1.56). On the clean sites v8_all =
  v8_clean (within 0.02 pts, both a bit better than v7), so the other sites' data cost nothing there. Hand reading on
  shown hands PS 1.10 -> 1.26, IPN 1.20 -> 1.43, FTP 1.34 -> 1.42 (selected samples: model comparison only).
  Learned show rates (400K-trajectory check): FTP river callers 20%, IPN river callers 0.5-1%, IPN last aggressor
  37-40%, PS all-in 53-54%, PS river callers 39% / 31% / 27%, clean sites ~99-100%.
  Spot tests: v8_all passes all 36 and is more even across sites (AA fold vs 3-bet: v7 IPN 5.7%, PS 4.7% -> v8_all
  0.7%, 1.6%; AKo UTG fold IPN 8.9% -> 1.7%; river vs bet nut straight 0.7% / set 1.5-1.8% everywhere, v7 0.4-2.6% /
  1.1-5.3%).
  IN THE API (2026-12-08): Predictor traj = traj_preflop = models/traj_v8_all, TrajModel default; spot-test brackets
  re-measured (worst site: AA fold vs 3-bet 2.2%, river vs bet nuts 0.8% / set 1.8%; closest to a bound: 33 folds to
  a river bet 54% on IPN vs > 50%). Models release models-v3 (dist/poker-player-models-v3.tar.gz, same files as v2
  with traj_v8_all incl. show.pt instead of traj_v7_river; scripts/download_models.py TAG/NAME/SHA256 updated).
- End-to-end API eval re-run with traj_v8_all (2026-12-08, same settings; reports/eval/api): public part unchanged
  (main model / sizing_v2). With hero cards on shown hands (biased sample, model comparison only) action loss 0.523
  (v7_river) -> 0.511; PS 0.577 -> 0.520, FTP 0.538 -> 0.521, others within 0.002. Size loss unchanged (0.912; sizes
  still come from sizing_v2 + CardSizer / PostCardSizer).
- build_traj_data.py speed-up (2026-12-08): the traj_all build took 5.3 h because of an O(n^2) `player[order][a]` in
  the showdown loop (re-sorted the whole player array per trajectory: 55 of 75 s per mixed 20-file chunk) and a full
  TOML parse of the raw files (now `read_phhs`, a line reader equal to tomllib on 29,938 hands, 8x faster; hand ranks
  only for pots with 2+ winners). Now ~0.9 s per chunk with 8 workers: all 36,210 files in ~30 min.
  It also writes size.i8 (bet-size bucket of each bet/raise, poker_player.sizing) and sstat.f32 (the player's sizing
  tendencies on those rows; X + sstat = sizing_v2's inputs). `data/processed/traj_all2` (67 GB) = traj_all + these,
  otherwise identical (rows, trajectories, labels, outcomes checked); traj_all can go.
- Card-dependent sizing in the latent-card model (2026-12-08): TrajNet(sizes=True) adds a size head, logits =
  size_out(gelu(A h + g)) + size_base(h) + log sizing_v2 (offset; impossible buckets masked; zero-init, so untrained =
  sizing_v2). The hidden-card likelihood adds log P(size | combo) on bet/raise rows (train_traj.py --sizes --sizer).
  models/traj_v9_sizes = v8_all fine-tuned with it (24M trajectories of traj_all2, lr 2e-4, 82 min). Test, 150k
  trajectories per site (reports/traj/sites_v9.md): action loss vs main -0.42% pooled (v8_all -0.37%), better on every
  site and street except ABS flop (-0.52 vs -0.54%); hand reading +0.02-0.03 nats on every site; predictive size loss
  vs sizing_v2 -0.09 to -0.20% per site, river -0.30 to -0.74%. API eval with hero cards (reports/eval/api_v9,
  scripts/eval_api.py --traj): card size loss 0.891 vs 0.913 with CardSizer/PostCardSizer, better on every site
  (FTP 1.000 -> 0.968, ABS 0.933 -> 0.902); card action loss 0.511 -> 0.510. Spot tests 36/36. Size effect in spots
  is mild (river checked to on PS: nut straight mean bet 10.9, 33 8.7). Predictor uses the size head whenever the card
  model has one.
- API on traj_v9_sizes (2026-12-08): actions and sizes with hero cards on every street (CardSizer / PostCardSizer only
  as fallback for card models without a size head). Models release models-v4 (dist/poker-player-models-v4.tar.gz =
  v3 files with traj_v9_sizes instead of traj_v8_all; download_models.py checked from the local archive in a clean
  copy: 92 tests pass). Spot brackets re-measured (all within 0.005 of v8_all, AK-air river bet gap 0.53 -> 0.49).
- Disk cleanup (2026-12-08, ~86 GB): deleted data/processed/traj_all (= traj_all2 minus size fields), traj_full,
  traj_abs_full / traj_abs_hide, models/syn_*, dist v1-v3 archives (still on the GitHub releases). To re-run the
  synthetic check, rebuild the ABS sets with build_traj_data.py (--synthetic-hide for the hidden one) and retrain.
- iPoker stacks (task 4.7, 2026-12-08). Recovery NOT feasible: iPoker shows a stack only for players who go all-in
  (1.5% of player-hands); tracking it forward through later hands of the same file (net = winnings - chips put in)
  would give a stack for only 2.8% of player-hands, and on re-reveal it was exact only 12% of the time (rebuys /
  top-ups are not recorded). Instead the API accepts unknown stacks on iPoker: Player.stack may be None (site IPN
  only; GameState rejects it elsewhere), replayed as 1e9 bb (training replayed iPoker with inf; features_v4 NaN all
  stack features on IPN), so probabilities are identical to any given stack; the all-in size gets raise_to None and
  legal max_raise_to None. CLI: --stack '?' / --stacks 100,?,... Checked: IPN 3-bet all-in share 15.8% vs < 1% on
  sites with 100 bb stacks is right (data: 10.7% of IPN 3-bets vs a 2-4 bb open are all-in; PS 14%, FTP 13%; the
  model cannot see that iPoker shovers are short). tests: test_unknown_stacks_only_on_ipoker,
  test_ipoker_unknown_stacks_change_only_amounts.
  API eval now includes iPoker (eval_api.py: actor's stack always unknown, others only where the data shows one;
  each folder sampled with its own seed, so earlier reports' samples differ; rejected decisions counted): 37,294
  decisions, 33 folders, 52 min (reports/eval/api). Action loss 0.6378 (main 0.6373; the free-fold rule costs 0.0014),
  acc 71.3%; size loss 0.898 (sizing_v2 0.898) on 7,425 raises; joint 0.817. IPN: 5,875 decisions, action 0.625, size
  0.910, joint 0.810, 0 rejected (others 15-66 per site, also before: not counted then). With hero cards (shown
  hands, biased): card size loss 0.975 vs 0.994 public; IPN 1.084 vs 1.113.
- Neural main model (2026-12-08; poker_player/seqnet.py, scripts/build_seq_tokens.py, scripts/train_seq.py): MLP over
  features_v4 plus a 2-layer transformer over the last 24 action tokens (position, action, street, hero, log raise-to,
  chips added / pot), tokens aligned row-for-row with features_v4 (labels checked). Test, all 3,979,206 rows, vs main
  LightGBM 0.62284: A no tokens 30M rows +0.341%; B tokens 30M +0.163%; B2 tokens 100M rows (1 epoch, 24 min)
  0.62182, -0.163% +- 0.013% (turn -0.40%, river -0.46%, preflop -0.10%, every site better, IPN least -0.07%);
  C2 main model as offset + learned residual, trained on rows 30M-100M: -0.035%. Lesson: an offset from the main model
  must not be trained on the main model's own training rows (C on rows 0-30M looked like -0.009% only because the
  offset was overconfident there: train 0.606 vs val 0.621). B2 was still improving (val 0.6202 at end, flat over the
  last 3k steps); more epochs / a bigger net are untried.
  Heavy jobs: scripts/watch_mem.sh <cmd> kills the process group when MemAvailable < 2 GB (WSL crashed once mid-run;
  the train.mainlp.f16 cache was truncated to whole 2M-row blocks and resumed).
- API on seq_B2 (2026-12-08): actions WITHOUT hero cards come from models/seq_B2 (models.SeqMainModel; the token
  parser moved to poker_player.seqnet.parse, fed with the replayed row's history/position). Predictor(main_net=None)
  gives the LightGBM main back. LightGBM models/main stays the card models' offset and the source of `reasons` (SHAP),
  which therefore only approximately explain the neural probabilities. Full-precision inference on 500k test rows:
  0.62346 vs LightGBM 0.62453 (-0.17%, same as the bf16 training eval). API eval (reports/eval/api_seq, public path
  only, 36,115 decisions; the sample differs from reports/eval/api's 37,294, cause not checked): API action 0.6363,
  raw net 0.6358 vs LightGBM 0.6369 on the same rows (-0.18% +- 0.14%; PS -0.46%, river -0.84%, flop +0.15%, all
  per-site/street differences within noise); free-fold rule still costs 0.0015; size loss unchanged (0.877).
  Thin-data caveat: for players with NO history (hands_seen 0, the API default without stats) the models disagree
  more on single spots (UTG unopened 100NL PS: limp 18% net vs 6.5% LightGBM). On real hands_seen=0 unopened rows
  both match the data equally (limp/complete 55% vs 25% for players with history; log loss 0.7184 vs 0.7186), so
  neither is clearly wrong; pass real stats where known. Models release models-v5 (dist/poker-player-models-v5.tar.gz
  = v4 files + models/seq_B2). Tests: test_action_tokens_pot_fractions, test_neural_main_model_is_the_public_action_model
  (96 pass).
- Simulator (task 10.1, 2026-12-08; poker_player/sim.py, scripts/simulate.py): model players play whole hands against
  each other. Real shuffled cards, the API with hero cards on every decision (traj_v9_sizes actions + sizes), sampled
  actions, pokerkit plays out boards / all-ins / showdown, stacks topped up to 100 bb each hand, button rotates.
  Players' stats (VPIP ... and sizing stats) are rebuilt after every hand with the training code (replay_hand ->
  hand_events / size_events, shrunk to the population) and fed to their next decisions; players start with no
  history. Tables run in lockstep through the new Predictor.predict_batch (features and model calls batched; predict()
  is now a batch of one; 3.3 vs 27.6 ms per state). Output: report.md (sim vs real decisions_v2 hands with the same
  number of players, same metric code), hands.phhs (PHH with hole cards and showdown 'sm' lines; loads in pokerkit
  and replays to the same chips), decisions/hands parquet (gitignored). Bug found on the way: amounts must be applied
  exactly as written (rounded), else float drift makes the table's and the API's replays disagree on legal raises.
  `python scripts/simulate.py --profiles none --hands 100000 --out reports/sim/ps_100nl` (28 min, blank players):
  postflop action shares within ~1-5 pts of real on every street; PFR 15.8% vs 14.3%, 3-bet 5.4 vs 5.2, c-bet 67 vs 65,
  AF 2.37 vs 2.19, bet size 0.63 vs 0.60 pot. Off: far too few limps (2.2% vs 10.7%) and min-opens (3.0 vs 10.0%), so
  fewer flops (35% vs 53% of hands) and showdowns (9.8 vs 18.4%); fold to 3-bet 58% vs 49%; all-in share 1.9 vs 4.9%
  (real stacks vary, sim always 100 bb). Win rates by position are sensible (BTN +25, CO +20, HJ +14, UTG +8, SB -27,
  BB -41 bb/100). Cause of the passive-play gap: one model with average stats is not the real MIX of player types, and
  the stats feedback loop amplifies it: limp 6.7% in players' first 5 hands -> 2.1% after 300; fold to 3-bet 35% -> 58%;
  the table drifts to a tight-reg style.
- Real-player profiles in the simulator (task 10.2, 2026-12-08; scripts/build_profiles.py ->
  data/processed/profiles_v1/<site>_<stakes>_<n>max/, 15 s; now the simulate.py default, `--profiles none` = old).
  Per real player: summed event counts (hand_events + size_events) and weight = hands at full n-max tables; sessions =
  runs of consecutive recorded hands of a table a player is in (raw `table`/`players` lines; PS 100NL 6-max: 16,379
  players, session mean 32 / median 21 hands; a hand sat out ends a session, so slightly short). Each seat draws a
  profile ~ weight, seeds its history with u ~ U(0,1) x the real counts (stats at a random point of their timeline),
  plays a real session length, then a new profile sits. 100k hands (reports/sim/ps_100nl_profiles, 36 min, 19,711
  profiles seated, 0 mismatches), sim vs real (blank-player run in brackets): limp 8.4% vs 10.7 (2.2), min-open 7.4 vs
  10.0 (3.0), hands reaching the flop 49% vs 53 (35), showdown 13.8 vs 18.4 (9.8), fold to 3-bet 52 vs 49 (58), VPIP
  25.8 vs 26.4, PFR 14.8 vs 14.3, 3-bet 4.8 vs 5.2, c-bet 66 vs 65, AF 2.30 vs 2.19; all-in share 2.1 vs 4.9 (stacks
  always 100 bb). So most of the passive-play gap was the missing player mix. Players do play to their profiles: grouped
  by real VPIP, sim VPIP 14/18/22/27/36/50% vs real 13/18/22/29/41/60%, limp 1-31% vs 2-42%, fold to 3-bet tracks too.
  Extremes are compressed (loose players play tighter than their real stats, AF lower in every group; part of that is
  regression to the mean from grouping on noisy real rates, and the model sees stats shrunk to the population).
  Remaining gaps: showdowns (WTSD 25% vs 31%), all-ins, limps / min-opens of the loosest players.
- Real stacks in the simulator (2026-12-08; build_profiles.py also writes stacks.parquet = every real player's
  starting stack in bb at full tables, PS 100NL 6-max p5/p50/p95 20/101/220 bb; simulate.py --stacks real is the default
  with profiles, --stacks fixed = --stack-bb for all). Each hand a profile's stack is drawn from that player's own
  real stacks (short-stackers stay short; within a session stacks do not carry over). Needed exact chips: pokerkit with
  floats left an all-in player 3.6e-15 behind (31.55 stack) and kept them in the betting; the simulator's table and
  the API's replay now use Decimal amounts (predict._dec; API features re-checked equal to training on 3,000 hands,
  same 2 errors as before on one odd real hand). 100k hands (reports/sim/ps_100nl_stacks, 38 min, 0 mismatches,
  saved hands replay in pokerkit): every metric within 13% of real. Sim vs real (profiles with 100 bb in brackets):
  all-in share 5.4% vs 4.9 (2.1), showdown 17.1% vs 18.4 (13.8), WTSD 29.6 vs 30.8 (25.4), flops 51% vs 53 (49), limp
  9.8 vs 10.7 (8.4), min-open 8.8 vs 10.0 (7.4), VPIP 26.2 vs 26.4, PFR 14.5 vs 14.3, 3-bet 4.9 vs 5.2, fold to 3-bet
  49.4 vs 48.8, c-bet 65.1 vs 64.8, AF 2.27 vs 2.19. Largest gaps left: postflop raise size 2.70x vs 3.10x, preflop
  raises when unopened 15.0% vs 13.5%, loosest profiles still play tighter (VPIP 52% vs 61%), AF lower than the
  profiles' in every VPIP group.
- Real sizes inside each size bucket (2026-12-09; scripts/build_size_within.py -> models/size_within_v1, models-v6).
  Simulated postflop raises were too small (2.70x vs 3.10x): the API turned a bucket into ONE fixed size ('raise
  3.25x+' -> always 4.0x; real ones average 4.8x at PS 100NL, ~5-6x overall with a long tail; '~2-3x' -> 2.5x vs real
  2.72x; 'bet <40% pot' -> 0.33 vs real 0.26, why bets were a bit large). The size model itself is calibrated (test:
  'raise 3.25x+' 27.9% predicted vs 27.5% actual). Fix: 100 real values per site x bucket x street (training rows
  only, 1,200 decisions_v2 files; quantiles 0.005..0.995, real data points so round sizes keep their frequency;
  fallback all sites but iPoker, whose unmarked all-ins inflate the big buckets, then postflop pooled). mode='sample'
  draws one; argmax and the `sizes` list use the median; 'min' buckets stay the legal minimum. Predictor(size_within=
  None) = old fixed sizes. 100k hands (reports/sim/ps_100nl_within, 37 min): postflop raise multiple 3.09x vs real
  3.10x (was 2.70x), bet size 0.611 vs 0.596 pot (was 0.626), open size 3.36x vs 3.35x, 3-bet size 3.28x vs 3.31x; the
  share of 'raise 3.25x+' among postflop raises also moved to 22.3% vs 23.2% real (was 18.9%). Other metrics unchanged
  (VPIP 26.2 vs 26.4, PFR 14.5 vs 14.3, showdowns 17.4 vs 18.4%). Largest gaps now: preflop raises when unopened 15.1%
  vs 13.5%, limp 9.7 vs 10.7%, min-open 9.1 vs 10.0%, all-in share 5.3 vs 4.9%.
- Simulator on other sites x stakes (2026-12-09; reports/sim/summary.md via scripts/compare_sims.py; 30k hands each,
  10-17 min, profiles built per site x stakes). Share of 15 key metrics within 10% of real: PS 100NL 100%, PS 25NL
  87%, PS 400NL 100%, FTP 100NL 93%, ONG 200NL 100% (5 players: Ongame has ~no 6-player hands, 53% are 5-handed;
  a first 6-player run had 18 real hands), PTY 50NL 80%, ABS 100NL 93%, iPoker 100NL 64%. Stakes effects come out
  right (PS 25NL -> 400NL: VPIP 27.7/25.3 vs real 28.1/25.1, 3-bet 4.0/6.3 vs 4.1/6.4, min-open 9.5/23.2 vs
  10.6/22.0, open size 3.67/2.92 vs 3.64/2.93). Consistent model gap on every site: limps 5-16% and min-opens 1-17%
  too low (the loose-player compression); all-in share +7 to +17% on PS 25NL / ABS. iPoker is the least comparable:
  table names are all 'HandHQ' (sessions copied from PS 100NL: build_profiles.py --sessions-from), only 1.6% of
  stacks known and only for later all-ins (not used: --min-stack-share 0.9, sim stacks 100 bb), all-ins unmarked in
  real data (real raise size 3.72x inflated); showdowns 13.6% vs 16.6%, limp -16%, min-open -16% there.
- Loose-player gap checked (2026-12-09; scripts/diag_loose.py -> reports/eval/loose_players.md). The model is
  calibrated on real test decisions: grouped by the stats it is given (hero_vpip, hero_limp), predicted unopened limp,
  open-raise, cold-call and 3-bet rates are within ~1-4% of actual, also for the loosest (limp stat 55%+: 66.5%
  predicted vs 66.1% actual), per site (unopened limp traj/real 0.95-1.03, FTP 1.00) and per hands_seen. The
  "loosest players play too tight" result was a measurement artifact: profiles were grouped by VPIP over ALL their
  hands, but the model only sees earlier hands shrunk toward the population (K=10); for profiles with real VPIP > 50%
  those inputs average 51% VPIP and the sim played 52%. Real simulator bug found on the way: a profile and a session
  length were drawn independently, so a player with 5 real hands played ~21 and new players were under-represented
  (hands_seen < 10: 1.2% of sim unopened decisions vs 4.9% real). Fix: build_profiles.py writes sessions.parquet
  (player, hands seen before the session, length) and each seat plays one whole real session with the history that
  player had at that point; a table's first seats start part-way into a length-biased session so short sessions are
  not over-represented (tests/test_sim.py::test_profiles_seat_whole_real_sessions). New-player share now 6.4% (data
  5.9%). PS 100NL unopened limp still 9.97% vs 10.56% (-6%), matching the model's 3-4% under-prediction on PS 100NL
  test rows plus noise. All 8 setups rerun (30k hands; reports/sim/summary.md, PS 100NL in ps_100nl_sessions), share
  within 10%: PS 100NL 100%, PS 25NL 93% (87), PS 400NL 93% (100; min-open +15%), FTP 100NL 93%, ONG 200NL 5p 100%,
  PTY 50NL 80%, ABS 100NL 100% (93), iPoker 79% (64). Open: FTP and PTY limps stay 13-14% low in the sim although the
  model is calibrated on their real rows, so the cause is in the simulated setting (who sits, opponents, stacks), not
  the model; not yet found. [2026-12-12: found: the real side counted posted-blind checks as limps; see the rerun
  note below.]
- One-command rebuild (task 6.5, 2026-12-09): scripts/train.py runs configs/v0.1.yaml, 27 steps from raw hands to every
  released model (11 data builds, 14 trainings, 2 copies), settings from each shipped model's meta.json; skips steps
  whose outputs exist unless they failed last time (logs/train/<config>/<stage>.failed). configs/smoke.yaml = the same
  chain on ABS 100NL with tiny runs: all 27 steps pass in ~8 min, and the resulting models load and predict through
  Predictor (card model chain and fallbacks). Fixes found by it: train_policy.py crashed on empty anchor/chart subsets
  (small data); sizing_cards_probe.py now writes the meta.json CardSizer reads (models/sizing_cards_v1's was written
  by hand); build_size_within.py got --input. Not bit-exact: traj_v4..v8_all were trained on traj_full / traj_all
  built by older code (rebuilt here from current code; traj_all2 = traj_all + size fields) and GPU training is not
  deterministic.
- Full rebuild (task 6.5, 2026-12-10): ran configs/v0.1.yaml end to end into data/rebuild (215 GB processed, ~12.5 h).
  Same as shipped: decisions_v2 (36,210 files), features_v4 test split byte-identical, all card/sizing/traj datasets
  same rows and columns; main test logloss 0.622838 / accuracy 0.725458 / best iteration 686 exactly; sizing_v2 all
  14 metrics exactly; cards_v2, sizing_cards_post_v1, population_v1.json and size_within_v1 exactly; seq_B2 test
  0.621823 (same), diff vs main -0.00101; policy_v4 val nll 0.9727679 (same); sizing_cards_v1 0.930 -> 0.910 (same);
  traj_v4..v9 info gained within 0.0002 nats (v9 1.4046 vs 1.4048). End to end through Predictor (eval_api.py, one
  file per folder): API action loss 0.6374 vs 0.6374, size 0.9114 vs 0.9114, with hero cards 0.5250 vs 0.5249.
  Found and fixed: seq_tokens defaulted to --max-train 40M, so seq_B2 first trained on 40M rows (test 0.62327);
  the config now builds 100M and train_seq.py stops if asked for rows the tokens do not cover. eval_api.py had been
  broken since predict() moved to features_batch (AttributeError _last_x); its hook is now on features_batch.
  The watchdog killed the run once in the policy step (MemAvailable 1.99 GB; peak RSS 18.6 GB); it then passed with
  MIN_GB=1. Retraining does not regenerate the leak-check section of reports/sizing/sizing_v2.md (separate script).
- Disk cleanup 2 (2026-12-10, 128 GB): deleted data/processed/features_v2, features_v3 (iPoker leak), sizing_v1,
  cards_v1, cards_v1_all, cards_v1_preflop, decisions (v1) and traj_v1; nothing current reads them. data/processed is
  now 191 GB = exactly what configs/v0.1.yaml builds, minus traj_full (22 GB, rebuilt on demand). Default --data /
  --features of train_main, train_sizing, train_cards, train_traj now point at current datasets. fit_selection.py
  (an abandoned approach) still defaults to cards_v1 / cards_v1_all: rebuild them with build_card_data.py to rerun it.
  The Linux disk is a file on C: (ext4.vhdx), which does not shrink by itself.
- Raw hand checks (task 3.3, 2026-12-11; scripts/check_hands.py -> reports/checks/hand_checks.md, all 36,015,442
  hands in 2.5 min, own line parser): chips balance on every hand of every site (pot from blinds/antes/actions minus
  the uncalled bet minus `winnings` = rake, never negative, <= $3, ABS/PTY $3.50; 4 PTY split pots above); all 5.1M
  Ongame finishing stacks match; no duplicate hand ids and no duplicate hands with a board. The hand count is 36.0M
  (earlier notes said 35.6M: typo). FOUND: 2.9% of hands have a live posted blind written as a negative blind
  (-1.00); pokerkit reads -x as a post of x, but replay_hand used the raw value, so in decisions_v2 those hands (4.1%
  of decisions) have the pot 2 x post too small, and the poster's to-call / stack are off (0.9% of decisions; a
  poster's check of his option became a 2 bb call). The uncalled part must be computed from live chips only (a dead
  SB post is in antes). replay_hand fixed (tests/test_replay.py); data and models rebuilt with it (next note).
- Rebuild with the posted-blind fix (2026-12-12, models-v7): configs/v0.1.yaml into data/processed_fix / models_fix,
  then swapped into data/processed and models/ (old copies deleted). ~15 h in three runs: the policy step was killed
  twice by the memory watchdog (MemAvailable < 1 GB; fixed by loading its rows in chunks from memmaps, train_policy.py
  gather(); min free 8.5 GB, 12.7 min), and a WSL restart stopped traj_v5_mono once (resumed with --from).
  Test results on the fixed data (old models in brackets where scored on the same fixed rows): main 0.62275 (0.62284
  on its own old test set), table 0.7270 (was 0.7314: posted blinds had looked like raises); seq_B2 0.62152, -0.20% vs
  main (-0.16%); policy_v4 val 0.972766 (0.972768); sizing_v2 0.9099 (0.9089), calibration 0.18 pt (0.14), largest
  bucket-share gap 1.1 pt (0.9; preflop ~3x); sizing_cards_post_v1 0.9930 (0.9946). Card models on the same fixed
  test trajectories (150k per site): v9 action loss vs main -0.447% (old v9 -0.402%), hand reading per site within
  -0.004..+0.001 nats of old v9, size loss better on 4 of 6 sites. End to end (eval_api, 1 file per folder, same
  rows): action 0.63743 (0.63739), accuracy 71.11% (70.98%), size 0.9143 (0.9114), with hero cards 0.5231 (0.5250).
  Spot tests 36/36. Reports regenerated: reports/eval/main_30M_v4, api_seq (API 0.6362 vs neural 0.6357, size
  0.881), reports/traj/sites_v9.md (v9 -0.41% vs main), training reports; sizing_v2.md's leak check is the pre-fix
  one (sizing_v1 deleted). Simulator profiles rebuilt (data/processed/profiles_v1): real limp counts -3 to -6% per
  site, VPIP -0.5 to -2% (a poster checking their option had counted as a limp); PTY sessions are now copied from PS
  100NL like iPoker (only 269 table names for 1.2M hands; the old PTY profile predates that check). Simulator rerun
  (next note). models-v7 archive: same files as v6 plus sizing_cards_v1/metrics.json;
  checked in a clean copy with download_models.py --url file://... (110 tests pass).
- Simulator rerun after the posted-blind fix (2026-12-12; all 8 setups, same settings: 30k hands, seed 0, 15-23 min
  each; reports/sim/summary.md). Share of 15 key metrics within 10% of real: PS 100NL 100%, PS 25NL 100% (was 93),
  PS 400NL 93%, FTP 100NL 100% (93), ONG 200NL 5p 100%, PTY 50NL 87% (80), ABS 100NL 93% (100), iPoker 79%. THE LIMP
  GAP IS GONE: sim / real limp PS 100NL 10.4/10.2, 25NL 16.6/15.3, 400NL 7.3/6.9, FTP 9.6/10.2, ONG 12.2/12.2,
  PTY 12.3/12.5, ABS 17.2/17.3, iPoker 8.3/9.2 (before: 3-16% low everywhere, FTP/PTY 13-14%). It was in the real
  reference: a poster checking their option counted as a limp. The sim side barely moved (limps +0-1 pt). Largest
  gaps now: min-open (PS 400NL +14%, PTY -15%, PS 100NL -10%), all-in share +8-11% (most sites), iPoker showdown
  -19% / WTSD -14% (no real stacks). ABS fell to 93% on all-in share (+11%, was +9%).
- Sim and sizing gaps (tasks 10.1 / 1.5, 2026-12-12). (1) sizing_v2 is calibrated: on 1.6M unfitted train rows
  (rows 6M+ of the shuffled 37.1M) predicted/real min-open 0.99-1.03 and all-in 1.00-1.04 per setup; the small test
  slices (PS 100NL -13%, PS 400NL +12%) were noise. (2) The sim's 60-file real reference was noisy: against 600 files
  the min-open gaps shrink (PS 400NL +14 -> +5.5%, PTY -15 -> -7%); simulate.py --real-files now defaults to 600.
  (3) Sim bug: seats were seeded with u x whole-month counts (fractional, no sampling noise), unlike training stats.
  Profiles.history now draws a random whole-count subset (binomial hands, hypergeometric made/opp counts, sizing
  counts scaled). PS 100NL 15k: min-open 8.9 -> 9.25% (real 9.6), showdown 17.5 -> 17.9 (= real). (4) All-in share
  stays +5-11%: rejected stack clipping of within-bucket sizes (+0.14 pt), card head vs sizing_v2 (identical on sim
  states), stat feedback (frozen stats same), street / raise level / stack mix (excess inside every cell). Domain
  classifier at raises: neutralising player stats to population takes sim/real P(all-in) 1.14 -> 1.09 (~1/3);
  reweighting table features explains 40-58% (bigger pots, last_raise_to 6.7 vs 6.3 bb). Diffuse closed-loop drift,
  documented as a limitation. (5) Size-bucket share check (<= 1 pt): unfitted train rows max 0.21 pt, val 0.53,
  test 1.10 (preflop ~3x 41.9 vs 40.8%, a few high-volume test players): test-player specific, model unchanged;
  threshold choice left to the user. Rerun (all 8 setups, new seeding + 600 files): within 10% PS 100NL 93% (all-in
  +11%), PS 25NL 93% (limp +10%), PS 400NL / FTP / ONG / PTY / ABS 100%, iPoker 86%. Min-open now within 7% everywhere.
- Metrics approved by the user (task 1.5, 2026-12-12): docs/metrics.md kept as written; the size-bucket share miss
  (1.1 pt vs <= 1 pt, test only) is accepted.
- Docs approved by the user (2026-12-14): docs/spec.md (tasks 1.1, 1.3, 1.4), docs/data.md incl. licensing (2.2),
  docs/model_card.md (9.1).
- Blind human review tool (task 7.4, 2026-12-12; poker_player/review.py, scripts/review_hands.py, tests/test_review.py).
  make: test-split decisions rebuilt as GameStates like eval_api.py (stats from earlier hands), model samples one
  action, spots where model and real read the same are dropped and counted (~40-60% per street), streets balanced;
  review: terminal, two options in random order, a / b / t (can't tell), undo, resumable (answers.json); score:
  share of decided spots where the reviewer picked the real player, Wilson 95% CI, by street / site / model action;
  aggregate report only. Fairness found while building it: (1) card status is selected on how the hand ended: shown
  cards = reached showdown (real action never a fold, lines passive: model raised in 17 of 40 card spots vs real 6),
  hidden on ABS/ONG/PTY = did not (real folded 11 vs model 3 of 40). Default --cards hide: all spots, no cards, model
  without cards (unbiased); --cards show keeps card spots with the model resampled until it does not fold (lower
  bound). (2) Amounts: model sizes are not round (postflop < 10 bb on a half bb: real 15%, model 45%), so both
  options are rounded the same way (preflop 0.5 bb under 10 bb, else 1 bb, 5 bb above 50 bb); the API now rounds
  its own sampled amounts too (next note). (3) Preflop check: an apparent fold
  deficit in a 147-spot set was noise; on 1,657 preflop test spots P(fold) 65.7% vs real 66.4%, raise 15.6 vs 15.4%.
  Result r1 (2026-12-14, one reviewer, 80 spots, cards hidden; aggregate in reports/review/r1.md): picked the real
  player in 34 of 80 = 42.5% (95% CI 32-53%), so the reviewer could not tell the model from real players. No street
  or site differs from 50% beyond noise. One slice does: when the model bet, the reviewer picked the real player 6 of
  25 (24%, CI 11-43%); in 16 of those the real player checked and the reviewer took the model's bet 13 times. Across
  all 69 pairs with different aggression the reviewer took the more aggressive option 37 times (54%), so this reads
  as the reviewer expecting a bet there, not a model tell. Limits: one reviewer, 80 spots, ~half the spots dropped
  because the two options read the same (those count as indistinguishable but are not in the score).
- Round bet amounts (2026-12-12; scripts/build_size_rounding.py -> poker_player/size_rounding.json, shipped with the
  code, no model release). Real non-all-in bets / raises (739,740 training rows, 20 files per folder): ~70-80% a
  whole number of bb, ~15% a half, the rest finer; PS 86-95% whole, PTY postflop 45-65%, ONG postflop 30% halves;
  less round as amounts grow. The table holds, per site x preflop/postflop x amount band (<=5, 10, 20, 50, more bb),
  the share whose coarsest grid is 5 / 1 / 0.5 / 0.1 bb / none. In mode='sample' Predictor draws a grid with those
  shares and snaps the drawn amount to it if it stays legal, short of all-in and in the same bucket (else the next
  finer grid, else unchanged); Predictor(size_rounding=None) = old. Buckets are unchanged (same draws, same bucket in
  every checked spot); PS flop c-bets 90% whole bb (unrounded 4%; real 91%). Test:
  test_sampled_amounts_are_rounded_like_real_ones. The simulator picks it up; not rerun (bucket mix unchanged, mean
  sizes move by < 0.5 bb rounding).
- Explainability (task 7.5, 2026-12-12; poker_player/explain.py, CLI `predict --explain [--vs-hands ...]` and
  play `why [hands]`, tests/test_explain.py). What-ifs through the model that actually decides (card model with
  hero cards, neural main without; the old `reasons` are LightGBM SHAP, only approximate for those): one input
  changed at a time: cards removed / other hands, the acting player as a new player or one of four illustrative
  types (tight/loose x aggressive/passive, hands_seen 500), opponents unknown / all one type, everyone 30 or 200 bb,
  the bet faced halved / doubled (dropped when illegal), 25NL / 400NL. Shows the change in fold / call / raise and
  the share of decisions that move (total variation). ~0.7 s per spot. Global view: scripts/explain_importance.py
  -> reports/eval/explain (2,000 test decisions, 500 per street, 8 min): mean share of decisions moved, all streets:
  cards 19.9% (preflop 37.6%, selected showdown sample, n 619), bet faced x2 12.2%, the player's own stats 8.9%
  (preflop 16.2%, postflop 6-7%), stacks -> 100 bb 1.4%, opponents' stats 1.0%, 25NL <-> 400NL 0.8%. So the model
  mostly reads the player's own tendencies and the bet size, and barely the opponents' stats or the stakes (stacks
  move little partly because most real stacks are near 100 bb already; opponents: next note).
- Opponent tendencies (2026-12-14; scripts/opponent_effect.py -> reports/eval/opponents, test split, non-IPN, 1 min).
  Why does the model barely react to opponents' stats? Not missing information: the villain is known on 86-94% of
  postflop decisions with a median of ~800-1,000 earlier hands (preflop ~2,100). It is how real players played:
  they barely adjust. BB facing a steal folds 72.0% vs the tightest openers' quintile and 67.3% vs the loosest (own
  VPIP quintiles: 81.0% -> 56.0%); facing a c-bet, fold 49.9% -> 48.1% from low to high c-bettors; c-bet chance vs
  tight / loose callers 70.2% -> 67.7%; river facing a bet vs passive / aggressive bettors 54.6% -> 51.2%. Even vs
  extreme villains (>= 500 hands) the gap is 1-6 pts. The model (LightGBM main probabilities on the same rows) tracks
  every bin within ~1 pt, and real-minus-model fold rate over all heads-up postflop spots facing a bet shows no trend
  by villain AF, VPIP or c-bet decile (-1.3 .. +0.5 pts). So the model is not under-using the stats; no retraining.
  Small miss: river vs passive bettors (AF < 1.2) model folds 59.5% vs real 56.0 +- 3.8 (the known river fold
  over-prediction). Caveats: marginal comparisons (bins also differ in site / stakes; the residual check controls
  for those), checked on LightGBM, which the neural model starts from and which the explain what-ifs on the neural
  model agree with in size (~1% of decisions moved).
- Player styles from real data (tasks 6.3 / 10.2, 2026-12-14; scripts/build_styles.py -> poker_player/styles.json,
  shipped with the code, no model release; poker_player/styles.py; reports/styles/report.md; tests/test_styles.py).
  Players with >= 300 hands in the 8 six-max profiles_v1 folders (33,612), month stats VPIP, PFR, limp, 3-bet, log AF,
  standardised; k-means k = 5, folders weighted equally; clusters named by nearest (VPIP, PFR) archetype. Styles are
  a continuum (silhouette 0.45 at k = 2, 0.24 at k = 5), so a style is a typical point, not a type. Pooled stats
  (VPIP / PFR / limp / 3-bet / AF): tight-aggressive 16.1 / 12.1 / 2.9 / 4.7 / 3.46 (43% of 6-max hands by classified
  players), tight-passive 19.9 / 8.4 / 11.8 / 2.5 / 1.84 (23%), loose-aggressive 28.5 / 20.0 / 5.4 / 7.2 / 2.50 (26%),
  loose-passive 46.9 / 10.0 / 41.1 / 3.2 / 1.80 (8%), maniac 57.9 / 43.2 / 7.4 / 15.6 / 2.58 (0.6%). Presets are per
  site x stakes where a folder has >= 30 players of the style, else pooled; stats count all table sizes, as the
  model's stat inputs do in training. FOUND: the maniac cluster is mostly heads-up specialists (8% of their hands at
  full 6-handed tables; PS 100NL sample: 126K of 134K hands heads-up, VPIP 61% there vs 32% at 6-handed tables).
  Uses: CLI `--style X` / `--styles "?,loose-passive,..."` (`?` = unknown; a leading '-' would be read as an option),
  play `style pN X`; explain's player-type what-ifs now use these presets (were made-up stats); simulator
  `Profiles.from_styles` + `Table(seat_profiles=...)` seat fixed styles (history = the style's per-hand counts x 1000
  hands, then updated by play). Check (scripts/style_table.py -> reports/styles/sim_ps_100nl; PS 100NL, seats TAG,
  TP, LAG, LP, maniac, TAG; 30k hands, 100 bb, 17 min) vs real players of each style at full 6-handed tables (400
  files): VPIP sim / real TAG 15.9 / 17.8, TP 18.5 / 20.9, LAG 25.7 / 24.9, LP 47.5 / 44.7, maniac 40.9 / 33.5; PFR
  11.4 / 13.9, 10.8 / 10.9, 20.0 / 17.8, 11.9 / 10.2, 27.0 / 22.5; 3-bet within 1 pt everywhere; limp low for TP
  (5.3 / 8.2) and LAG (1.2 / 3.6); c-bet within 4 pts; AF TP 2.14 / 1.75 (others within 0.25). Order of every stat
  across styles kept. Win rates at that table: TAG +7.5 +- 6.9 bb/100, LAG +6.8 +- 12.4, maniac -1.7 +- 16.4, TP
  -4.2 +- 9.5, LP -15.8 +- 13.7. Caveat: the maniac at a 6-max table is +7 pts VPIP looser than those players at 6-max
  (its preset is mostly heads-up play, only 3,754 real 6-handed hands).
- GitHub test runs (task 0.6, 2026-12-12): .github/workflows/tests.yml runs pytest on every push to main and every pull
  request (also by hand: Actions tab -> tests -> Run workflow). Ubuntu, Python 3.12, CPU-only torch, packages pinned
  in requirements-ci.txt to this machine's versions; models from the release in download_models.py, cached per release.
  No hand data needed (no test reads data/). Checked locally in a fresh venv + clean checkout: 110 pass, 19 s. Found:
  PyYAML (scripts/train.py) was missing from environment.yml (added). tabulate is optional (train_sizing.py falls back).
- Tooling (task 0.4, 2026-12-14): ruff.toml (pyflakes, pycodestyle errors, bugbear, import order, pyupgrade; house
  style kept: long lines and `a; b` allowed, no reformatting), .pre-commit-config.yaml (ruff, large files > 1.5 MB,
  merge markers, YAML/JSON, and a hook that refuses data/, data.7z, models/, logs/, reviews/), a lint job in
  .github/workflows/tests.yml (ruff pinned in requirements-ci.txt), .vscode/ (poker interpreter, pytest, ruff
  extension, data folders out of search). First run: 83 findings, all fixed: 59 automatic (import order, unused
  imports, quoted annotations), dead locals, loop variables bound in closures (all were called in the same iteration,
  so no behaviour change), `fut` / `V` scoping in train_traj / train_policy (false positives, made explicit). One real
  bug, found by running every script's --help: build_profiles.py --help crashed on an unescaped % (fixed).
- Play mode `cards pN AhKd` (2026-12-14, user request): a player's cards for the whole hand, used whenever that
  player is to act (`hero` stays one decision and overrides); clashes with other players' cards or the board are
  rejected; 'reset' clears them. Test: test_play_cards_stay_for_the_whole_hand.
- Practice and session modes (2026-12-14, user request; poker_player/practice.py, CLI `practice` / `session`,
  tests/test_practice.py). You take one seat; the others are model players on the simulator's Table (real shuffled
  cards, card-model actions sampled with each player's own cards, board and showdown by pokerkit, button moves, stats
  update after each hand, your own included). You see only your cards plus whatever is shown at showdown. `practice`
  resets stacks to --stack bb every hand; `session` carries them over and a player with 0 chips rebuys for the
  starting stack (counted; a player left with a few chips plays them). Opponents default to a random draw of the
  real-data styles weighted by their share of 6-max hands, revealed at the end. After each hand: result per player
  and a review of your decisions with the model's probabilities for the spot (`<- rare` when your action had < 10%).
  sim.Table got a `hand_stacks()` hook and seats with no history (seat_profiles entry None).
  Session stats and hand history (2026-12-14): on quit (and with `session`) your VPIP / PFR / 3-bet / limp / c-bet /
  fold to 3-bet / AF over the session, the closest real style (styles.classify on your stats as the model sees them,
  shrunk to the population, so short sessions read as average) and every seat's hands / VPIP / PFR / 3-bet / AF / net
  (styles' seeded history excluded; random styles shown as '?' until the end). Every hand is appended to a .phhs file
  (gitignored sessions/) with all hole cards and players named You / Seat N; each replays in pokerkit to its
  finishing stacks. `play --load FILE --hand N` loads one with every player's cards set; next / goto K / end step
  through it, and ?, why, auto work at any point.
- Stack options and long-run stats (2026-12-14, user request). `--stack 1000,960,...` (a list) is read as --stacks
  instead of failing; play / predict print a note when a stack is over 250 bb (real stacks: mostly 20-250 bb, the
  model extrapolates beyond), reminding that stacks are chips with --bb as the unit; practice --stack refuses a
  list (one starting stack in bb). `cli stats [files]` (default sessions/*.phhs; practice.session_stats) reads saved
  hands and the per-decision review each session now writes next to them (<file>.review.jsonl: street, position,
  to call, your action, the model's probabilities): total and per-file results in bb and bb/100 (with a luck warning
  under 1,000 hands), your VPIP / PFR / 3-bet / limp / c-bet / fold to 3-bet / AF over all hands, closest real
  style, results by position, and the street x facing-a-bet x action groups where you most often took an action
  typical players take < 10% of the time. Sessions saved before this have no review file (stats still work).
- Browser view for practice / session (2026-12-14, user request; poker_player/web.py, poker_player/practice_web.html,
  tests/test_web.py; `--web [--port 8765] [--delay 0.6] [--no-browser]`). Standard library only: a local server
  bound to 127.0.0.1 runs the unchanged Practice engine in a thread; a Bridge passes the page's clicks to the engine's
  input() and keeps its output as the log; the engine holds a lock except while it waits for you or pauses between
  opponents' actions, so /state (Practice.snapshot: seats in physical order with position, stack, bet, folded, button,
  your cards and only cards shown at showdown; board; pot; your pending decision with legal range and the hint)
  never reads a hand mid-update. Page: felt table with seats around it (you at the bottom), 4-colour cards, bets,
  dealer button, pot and board; Fold / Check-Call / Bet-Raise (slider, amount box, preflop 2.5x / 3x / 4x or
  postflop pot fractions, rounded to half / whole big blinds, all-in), hint panel (the model's probabilities and
  common sizes for your hand), keys F / C / B / A / H (Enter only for the next hand or in the amount box, so a stray
  key never bets), log with the review, Session stats, Quit with a summary. Hands are saved as in the terminal
  mode. Checked with headless Chrome screenshots (in a hand and after a showdown) and over HTTP in the test.
  Your own lines now read "You (BTN) raise to 9" (verbs agree).
- Stats page and hand replays in the browser (2026-12-14, user request; poker_player/sessions.py,
  poker_player/review_web.html, tests/test_web.py). `stats --web [files]` serves /review alone; during practice /
  session --web the page header links to it (same server, the session's save folder, re-read on each request, read
  under the engine lock so a hand being written is never half-read). Stats tab: tiles (hands, result, bb/100 with the
  luck caveat, closest style, share of rare decisions), cumulative result line chart (one series, hairline grid,
  dashed zero line, crosshair tooltip; click a hand to replay it), your stats table, bb/100 by position (bars + the
  same numbers as a table), leak list, per-file table. Hands tab: every saved hand of yours (newest first, grouped by
  file; filters showdowns / rare plays / +-20 bb / won / lost) and a replay: the table at each step (stacks, bets,
  folded seats, board, pot, results at the end), step list, buttons / slider / arrow keys / space to play, "reveal
  all cards" (off: only your cards and those shown at showdown), and at each of your decisions the model's
  probabilities for the spot with your action marked (rare < 10%). Links: /review?file=X.phhs&hand=N&step=K.
  The stats code moved from practice.py to sessions.py (stats_data = numbers, stats_text = the terminal lines;
  `cli stats` output unchanged, now also expands quoted patterns); replay_steps is built from pokerkit's states.
  Fixed on the way: a quick second click could be refused (the old prompt stayed visible until the engine woke;
  Bridge.send now clears it at once). Checked with headless Chrome screenshots of both tabs on 56 saved hands.
- Table settings in the browser (2026-12-15, user request; Practice.settings / queue_changes / apply_changes,
  web.Game, cli._web_practice, tests/test_web.py::test_table_settings_from_the_page). The ⚙ panel edits the table
  without restarting the command. Same table, from the next hand (a hand in progress is never changed): each seat's
  style (a real-data style, random = drawn by real share and hidden until the end, or no history), each seat's stack
  in bb (practice: starting stack; session: the chips they have now, also their rebuy) and the pace. A changed style
  is a NEW player in that seat (fresh stats and results), as when someone sits down; a style is not switched on a
  player mid-history. Players, your seat, site, stakes or mode start a new table: the session ends (summary in the
  log, its hands saved), the new one gets its own save file; bad settings are refused and the table goes on.
  Practice now takes a stack per seat and per-seat random styles (seeded deals unchanged: random styles are drawn
  in the same order as before); seats show their style (or "style hidden") under the name. Settings are remembered
  in sessions/web_settings.json; `practice --web` starts from them unless options are typed (`session` / `practice`
  always sets the mode). `/?settings` opens the panel. Fixed on the way: every click started an extra polling loop
  (requests grew over a session); now one loop. Checked: HTTP test (changes, refusals, new table, remembered file),
  a headless Chrome screenshot of the panel, and the real CLI (new table over HTTP, Ctrl-C summary).
- 25NL small blind (2026-12-15, user request): the simulator / practice table and the play / predict default used
  half the big blind at every stake, so 25NL posted $0.125 (shown 0.12). The raw data (2 files per folder, all 38
  folders) has bb/2 at every stake except 25NL: $0.10/$0.25 on FTP, PS and PTY. Now sim.stakes_small_blind
  (25NL 0.10, else bb/2) sets Table.sb, and play / predict default --sb to the same ratio (25NL: 0.4 x --bb).
  Test: tests/test_sim.py::test_blinds_follow_the_real_stakes. Not rerun: the PS 25NL simulator report
  (reports/sim, 2026-12-12) was made with a $0.125 small blind (+25% on one blind; small effect expected).
- Full to-do list lives in a Claude Sheet (task IDs like 3.5, 4.2 refer to it).
