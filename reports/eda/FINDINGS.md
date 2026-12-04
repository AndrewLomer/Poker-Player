# EDA findings (to-do 3.5), 2026-12-04

Tables: `summary.md` and the CSVs here, from `python scripts/eda.py --workers 8` (7 min, < 4 GB RAM).

## Volume
- 292.7M decisions, 36.0M hands, 431k (site, player) ids. 25NL exists only on PS, FTP, PTY;
  PS 25NL alone is 45M decisions (15%).
- Player concentration: median player 123 decisions, top 1% of players = 30.5% of decisions,
  players with >= 1,000 decisions = 76% of decisions. Enough per player for opponent stats (4.5)
  and player conditioning (6.3).

## Train vs val/test shift (important)
Hands per day fall from ~1.8M (early July) to < 0.4M after July 23, and the mix changes:

| share of hands | train (<= 07-18) | val/test (> 07-18) |
|---|---|---|
| PS | 29.3% | 8.4% |
| IPN | 20.6% | 32.2% |
| FTP | 12.6% | 19.4% |
| 25NL | 20.5% | 9.6% |
| 50NL | 19.5% | 6.4% |
| 200NL | 18.4% | 28.0% |
| 400NL | 12.2% | 21.7% |
| 1000NL | 5.4% | 10.2% |

So the test set is weighted toward iPoker and higher stakes. Overall test log loss is not
comparable to a train-period mix; report metrics per site and per stakes (7.2), and consider
a reweighted overall number.

## Missing data
- `stack_bb` / `eff_stack_bb` (and so `spr`, `call_is_allin`) are NaN for 57.6M rows: essentially
  all of iPoker (inf stacks in the source). iPoker is 32% of test hands, so the model plays
  "stackless" there. Possible fix: a lower bound on the stack from chips put in during the hand.
- `seat_count` (table size) exists only for PS and part of FTP: 63% of rows missing.
  `num_players` (dealt in, 2-10) is the usable proxy and is never missing.

## Behavior
- Class balance overall: fold 52%, call/check 29%, raise/bet 19%. Preflop is 68% of all
  decisions and 68% folds.
- Folding when no bet is faced is ~0.1-0.2% (free-check folds, probably sit-outs). Harmless but
  the model should be allowed to predict near-zero there.
- Preflop opens by position (no raise before) look like a sane 2009 6-max/full-ring field:
  UTG 11%, HJ 16%, CO 21%, BTN 28%, SB 22%; BB vs a limp raises 15%. Heads-up BTN/SB opens 56%.
- Short stacks (< 40bb) and 40-80bb call preflop much more often (22-28%) than 100bb (14%).
- Stakes: higher stakes are more aggressive (raise 22% at 1000NL vs 16% at 25NL), lower stakes
  call more (32% at 25-50NL vs 24% at 1000NL). Ongame and ABS are the most passive sites.
- Bet sizes (fraction of pot): flop bets cluster 40-85% pot; turn/river spread wider with more
  small (< 40%) bets. Raises are mostly 85%+ pot. All-in share of aggressive actions grows by
  street: 3.6% preflop to 7.6% river. Preflop sizes should be bucketed in bb, not % pot (1.2).
- In the size table, preflop "bet" means a raise with nothing to call (1.08M rows, mostly the BB
  raising limpers); the `action` column itself never says `bet` preflop.

## Hole cards (card model, step 2)
- Known for ~14% of decisions; near zero for folds (0.0-0.2%). On the river, 65% of calls and
  66% of checks have cards, so the card model sees mostly hands that went to showdown: expect
  strong bias toward made hands.
