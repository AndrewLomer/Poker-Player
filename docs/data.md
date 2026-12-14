# Data

v0.1 (drafted 2026-12-09, approved 2026-12-14). Sheet tasks 2.2, 2.5, 2.6, 3.3 and 3.4.

## Source and licence

**Dataset:** "A Dataset of Poker Hand Histories" by Juho Kim (University of Toronto). Zenodo, DOI
[10.5281/zenodo.24632964](https://doi.org/10.5281/zenodo.24632964); all versions:
[10.5281/zenodo.10796885](https://doi.org/10.5281/zenodo.10796885). It is distributed as `data.7z`, with the URL
in `urls.txt`.

**Licence:** Creative Commons Attribution 4.0 (CC BY 4.0), as stated in the Zenodo record's metadata. Use,
redistribution and derived works are allowed with attribution. This project uses only the **HandHQ** subset. The
archive also contains bot-vs-bot ACPC hands, which must not be used.

**Not checked: the poker sites' terms.** The HandHQ hands were collected in 2009 from PokerStars, Full Tilt, iPoker,
Ongame, Party and Absolute. I have not checked whether those sites' terms at the time restricted this data. The
dataset is published openly and its player ids are anonymised. This project:
- never commits the data (`data/` and `data.7z` are gitignored);
- publishes only trained models and aggregate reports.

Today most sites ban tools that assist a player during live play. This project is for study and simulation, not for
live play (see the model card).

## What is in it

- 36,210 `.phhs` files (PHH format) holding 36,015,442 hands, July 1–26 2009.
- No-Limit Hold'em cash games, 25NL to 1000NL. The big blind in dollars is stakes / 100, so 100NL is $0.50/$1.
- 39 site × stakes folders: `data/raw/handhq/<SITE>-<dates>_<stakes>NLH_OBFU/`.

What each site records differs:

| Site | Table size recorded | Stacks known | Cards shown at showdown | Table names |
|---|---|---|---|---|
| PokerStars (PS) | yes | yes | winners always; losers 46% | yes |
| Full Tilt (FTP) | yes | yes | winners always; losers 65% (river callers muck) | yes |
| iPoker (IPN) | no | **no** ('inf'; known only for players who later go all-in) | winners always; river callers ~1.5% | **no** (all 'HandHQ') |
| Ongame (ONG) | no | yes | ~100% | yes (tables are effectively 5-handed) |
| Party (PTY) | no | yes | ~99.5% | yes |
| Absolute (ABS) | no | yes | 100% | yes |

## Anonymisation (task 2.5)

The dataset already replaces screen names with obfuscated ids (the `_OBFU` folders). Ids are stable within a
site × stakes folder and never repeat across folders, so one real person playing two stakes appears as two players.
The project never sees or stores real names. Simulated hands use made-up names like `t3j17`.

## Filtering (task 2.6)

- Only the HandHQ NLHE cash files are used. All files in the subset are NLHE cash.
- Replay drops hands it cannot replay legally: 199 of 36.0M.
- No duplicate hands (checked 2026-12-11, `scripts/check_hands.py`; see Validation).
- Instead of a fixed 1M-hand prototype sample, every script takes a file sample, e.g. `--files` or `--limit-files`.

## Splits

Splits are by **player and date**, never by random row. A random-row split would leak each player's habits into the
test set.

| Split | Players (crc32(player) mod 100) | Dates | Decisions |
|---|---|---|---|
| train | 20–99 | up to 2009-07-18 | 202.9M |
| val | 10–19 | after 2009-07-18 | 4.1M |
| test | 0–9 | after 2009-07-18 | 4.0M |

Things to know about the splits:
- Decisions by val/test players before the cutoff, and by train players after it, are in no split.
- The test period is skewed toward iPoker and higher stakes (see reports/eda), so results are reported per site and
  stakes.
- Some folders have no hands after the cutoff (FTP 100/200NL, ONG 50/100NL, PS 25NL).

## Processed data (`data/processed/`, not committed)

| Dataset | Built by | Contents |
|---|---|---|
| decisions_v2 | scripts/build_decisions.py | one row per decision; dictionary below |
| features_v4 | scripts/build_features.py | 70 public features per decision (float32, same row order); stack features NaN on iPoker |
| player_stats_v1 | scripts/build_player_stats.py | tendency statistics from each player's earlier hands only |
| sizing_stats_v1 | scripts/build_sizing_stats.py | sizing tendencies from earlier hands only |
| sizing_v2 | scripts/build_card_data.py --mode sizing | every bet/raise with features, sizing stats and size bucket |
| traj_all2 | scripts/build_traj_data.py | whole-hand trajectories per player, shown cards, showdown outcomes (card model) |
| seq tokens | scripts/build_seq_tokens.py | last 24 action tokens per decision (neural main model) |
| profiles_v1 | scripts/build_profiles.py | per real player: event counts, stacks, session lengths (simulator) |

### decisions_v2 data dictionary (task 3.4)

One row per player decision, describing the state **before** the action, then the action taken. Amounts are in big
blinds (`_bb`).

| Column | Meaning |
|---|---|
| hand_id, player, seat | hand, obfuscated player id, seat index in PHH order (1 = small blind; the button is last) |
| num_players, seat_count | players dealt in; table size (PS/FTP only, else missing) |
| position | SB, BB, UTG, ..., CO, BTN; heads-up: BB and BTN/SB |
| street | preflop / flop / turn / river |
| hole_cards, board | acting player's cards if ever shown (else missing); board so far |
| stack_bb, eff_stack_bb | own stack; effective stack (own vs the largest opponent still in). Missing on iPoker |
| pot_bb | all chips put in so far, blinds included |
| to_call_bb, pot_odds | chips needed to call; to_call / (pot + to_call) |
| spr | effective stack / pot |
| num_active | players not folded |
| raises_this_street | bets and raises before this decision on this street (blinds excluded) |
| is_preflop_aggressor | this player made the last preflop raise (postflop rows) |
| history | earlier actions as `POS:CODE[size]` (F fold, X check, C call, B bet to, R raise to); a lone `/` separates streets |
| big_blind | big blind in dollars |
| action | fold / check / call / bet / raise |
| amount_to_bb | total bet on this street after the action (raise-to) |
| put_in_bb | chips added by this action |
| size_pct_pot | put_in / pot before the action (bets and raises) |
| is_allin | the action put the player all-in (never true on iPoker, where stacks are unknown) |
| site, stakes, date, time | from the file |

## Validation checks (task 3.3)

**Done:**
- Replay with pokerkit rules. Illegal sequences raise errors, and those 199 hands are dropped.
- Heads-up blind order: PHH lists [SB, BB], but pokerkit applies them reversed. Checked on real data with
  `scripts/check_headsup.py`.
- No future information in features:
  - player statistics use earlier hands only, in file order;
  - every dealt player comes from the raw `players` line, so a big blind who never acts is still counted as an
    opponent;
  - iPoker stack features are removed, because a known stack revealed a later all-in (leak found and fixed
    2026-12-05).
- The API rebuilds the same features as training (`scripts/check_predict_features.py`, 3,000 hands).
- Simulated hands conserve chips and replay in pokerkit (tests/test_sim.py).
- Exact chip arithmetic (Decimal) in the API replay and the simulator. With floats, an all-in player kept 3.6e-15
  chips and stayed in the betting.
- Showdown visibility per site was measured (table above), so that the card model's likelihood fits each site.
- Chips on real hands (2026-12-11, `scripts/check_hands.py` -> reports/checks/hand_checks.md, all 36,015,442 hands,
  2.5 min): the pot built from blinds, antes and actions, minus the uncalled bet, minus the recorded `winnings`
  leaves a rake that is never negative (no hand pays out more than went in, on any site) and at most $3 (ABS/PTY
  $3.50; 4 PTY hands above, split pots). Rake is 0 in 42-57% of hands (no flop, no drop) and a median 4.6-5.0% of
  raked pots; ABS and PTY take more from small pots (ABS ~$0.50 + 5%, PTY 15%). Ongame also records finishing
  stacks: all 5.1M equal start - chips put in + winnings.
- Duplicates: no hand id appears twice within a site, and no hand that reached a flop appears twice (same players,
  stacks, actions, table, time) within or across sites. Preflop-only hands do repeat by chance, mostly on iPoker
  (no stacks, one table name, coarse clock): different hand ids, not copies.
- Posted blinds (found by the chip check): 2.9% of hands have a player posting a blind to join the game, written as a
  negative blind (`-1.00` = a live post of 1 bb; a dead small blind posted with it is in `antes`). pokerkit reads it
  that way; `replay_hand` used the raw negative value, so in decisions_v2 those hands (4.1% of decisions) have the
  pot 2 x the post too small on every decision, and the poster's to-call and stack off by the same amount (0.9% of
  decisions; a poster checking his option is recorded as a call of 2 bb). Fixed in `replay_hand` 2026-12-11
  (tests/test_replay.py); the processed data, models (release `models-v7`) and simulator profiles were rebuilt
  with the fix on 2026-12-12.

**Not done:**
- Detecting disconnects and sit-outs. They appear only as folds or missing hands, which also shortens measured
  session lengths.
