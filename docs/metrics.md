# Success metrics

v0.1 (drafted 2026-12-09, approved 2026-12-12). Sheet task 1.5.

**Caveat on the thresholds:** they were written down only after the results were known. They record the level v0.1
reaches and set a floor for later versions not to fall below. They are not a target that was set in advance.

All scores are on the **test split**, unless noted. The test split holds players and dates the models never saw:
player buckets 0–9 (crc32 of the player id mod 100), hands after 2009-07-18, about 4.0M decisions. Log loss is in
nats per decision; lower is better.

## 1. Action prediction (fold / check-call / bet-raise)

| Metric | Threshold | v0.1 | Source |
|---|---|---|---|
| Log loss vs lookup table (street × facing × position × raises) | ≥ 10% lower overall and on every street | LightGBM 0.6228 vs 0.7270 (−14.3%); preflop −15.0%, flop −14.2%, turn −11.6%, river −10.5% | reports/eval/main_30M_v4 |
| Neural model vs LightGBM | not worse | 0.6215 vs 0.6228 (−0.20% ± 0.01%), better on every site | models/seq_B2/report.md |
| Accuracy | reported, not a goal (people mix actions, so probabilities matter more) | 72.6% vs 69.1% for the lookup table | reports/eval/main_30M_v4 |
| End-to-end through the API, as a user calls it | equal to the models it uses, apart from deliberate rules | 0.6362 vs neural model 0.6357 on the same 36,115 decisions; the 0.0005 difference is the no-free-fold rule | reports/eval/api_seq |

## 2. Bet sizes (15 buckets)

| Metric | Threshold | v0.1 | Source |
|---|---|---|---|
| Log loss vs lookup table | ≥ 20% lower | sizing_v2 0.910 vs 1.481 (−39%) | reports/sizing/sizing_v2.md |
| Exact bucket / within one bucket | reported | 64.4% / 85.9% | same |
| Bucket share per context, predicted vs actual | within 1 pt | **not met:** largest difference 1.1 pt (preflop ~3x opens, 42.0% predicted vs 40.8% real); 0.9 pt before the posted-blind fix. The miss is specific to the test players: 0.21 pt on 10.4M training-period rows the model never fit, 0.53 pt on validation. Kept as written and accepted. | same |
| Amount inside the chosen bucket | simulated average sizes within 5% of real | postflop raise 3.09× vs 3.10×, bet 0.61 vs 0.60 pot, open 3.36× vs 3.35× (PS 100NL) | reports/sim/ps_100nl_within |

## 3. Calibration

Calibration matters because human players mix their actions, so the probabilities themselves are the product.

| Metric | Threshold | v0.1 | Source |
|---|---|---|---|
| Calibration error per action class | ≤ 0.5 pt | 0.1–0.3 pt | reports/eval/main_30M_v4/reliability.csv |
| Predicted vs actual action share per street | within 1 pt | within 0.8 pt | same |
| Size calibration error | ≤ 0.5 pt | 0.18 pt | reports/sizing/sizing_v2.md |

## 4. Slices

Every street, position, stakes, pot type (single-raised, 3-bet, limped) and stack depth beats the lookup table.
v0.1 meets this.

The weakest slices are:
- preflop unopened spots: 43% of all loss, and the model gains least there over the lookup table without cards;
- heads-up BTN/SB;
- river sizes: loss 1.23, exact bucket 50%.

## 5. Behaviour with known cards

There are no fair log-loss scores for the card model. Cards are shown only for hands that reached showdown, and
those never folded. So its behaviour is checked with spot tests in `tests/test_spots.py`, on all 6 sites.

| Check | v0.1 |
|---|---|
| Premium hands (AA–JJ, AK) fold < 2% unopened and < 10% vs a 3-bet | pass, worst 2.2% vs a 3-bet |
| 72o folds > 80% unopened | pass |
| Preflop folds never increase with hand strength (364 hand pairs) | pass, 0 violations |
| Flop defence and river value bets follow hand strength | pass |
| Strong river hands rarely fold: nuts < 5%, set < 8%, in order | pass, nuts 0.8%, set 1.8% |
| No folding when checking is free | pass, by construction |

Total: 36 of 36 pass.

Where it can be scored, the card model also predicts actions without cards: −0.41% vs the LightGBM main model, better on
every site (reports/traj/sites_v9.md).

## 6. Whole-game realism (simulator)

Model players play full hands against each other. They are seated with real players' statistics, stacks and session
lengths, and the result is compared with real hands at the same site, stakes and table size.

**Threshold:** at least 80% of the 15 key metrics within 10% of real, on every setup where the real data allows a
fair comparison. The metrics are VPIP, PFR, 3-bet, limp, fold to 3-bet, c-bet, AF, open size, min-open rate, bet
size, postflop raise size, all-in share, hands reaching the flop, hands reaching showdown, and WTSD.

| Setup | Metrics within 10% |
|---|---|
| PS 100NL | 93% |
| PS 25NL | 93% |
| PS 400NL | 100% |
| FTP 100NL | 100% |
| ONG 200NL (5 players) | 100% |
| PTY 50NL | 100% |
| ABS 100NL | 100% |
| iPoker 100NL | 86% (not a fair comparison: no real stacks or sessions, all-ins not marked) |

v0.1 meets the threshold on all 7 comparable setups. Source: reports/sim/summary.md (rerun 2026-12-12 with the
models, profiles and real hands rebuilt after the posted-blind fix, players seeded with a random subset of their real
hands, and a real reference of 600 hand files instead of 60).

Limps were 3–16% too low on every site before the fix. That gap came from the real side: a player who had posted a
blind to join and then checked was counted as limping. Limps are now within 10% of real on every setup, with no
consistent direction: from −10% (iPoker) and −6% (Full Tilt) to +6% (PS 400NL) and +9% (PS 25NL). The largest
remaining gaps are the all-in share and, on PS 25NL, limps (+10%).

- **Min-open rate:** now within 7% of real everywhere (PS 100NL −7%, PS 25NL +7%, PS 400NL +5%, Party −4%). The
  earlier ±15% gaps were mostly noise in a 60-file real reference. The size model itself is calibrated: on 1.6M real
  rows it never saw, predicted min-open and all-in shares are within 1–4% of real on every setup.
- **All-in share:** 5–11% too high on most sites (PS 100NL 5.2% vs 4.7%). The model gives real all-in rates on real
  spots. Simulated spots drift slightly toward ones where all-ins are likelier: somewhat bigger pots and raises faced,
  and shove-prone players doing a bit more of the raising. Player statistics explain about a third of the excess and
  table situations about 40–58%. It is a small, diffuse effect of model players playing each other, not one bug.
  Ruled out: the size model, the card model's size head, raises clipped to the stack, feedback through the players'
  statistics, and the mix of streets, raise levels and stack depths.

Earlier the simulator seeded each player's history as their whole-month counts scaled down (fractional, low-noise
counts). Training statistics come from real earlier hands: whole counts, noisy, often empty. Seats now get a random
subset of the player's real hands (`Profiles.history`), which moved the PS 100NL min-open rate toward real (8.9% →
9.0–9.3% vs 9.7%) and the showdown rate to real.

## 7. Consistency checks, pass or fail

- **API features equal training features:** `scripts/check_predict_features.py` on 3,000 real hands. All public
  columns equal. Two errors come from one real hand that pokerkit rejects as illegal (a fold facing no bet).
- **Heads-up blind order:** correct on real data (`scripts/check_headsup.py`).
- **Simulated hands are complete:** every hand is zero-sum and replays in pokerkit to the same chips
  (`tests/test_sim.py`).
- **Test suite:** 122 tests pass (`pytest`).

## Not measured yet

- **Human blind test (7.4):** can a poker player tell model hands from real ones?
- **Drift to modern play (7.6):** there is no modern test set.
- **Per-player imitation:** how well the model plays as one specific player, beyond the stat groups above.
