# Simulation: PS 400NLH, 6 model players per table

Players: 7,920 real-player profiles from data/processed/profiles_v1/PS_400NLH_6max (real stats as their starting history, real session lengths).

Stacks: each profile's own real starting stacks, drawn every hand. Stack bb p5/p25/p50/p75/p95: sim 17/27/92/111/191, real 17/29/97/112/193.

30,000 hands on 128 tables (248,700 decisions, 10 min), seed 0. Metrics on 30,000 hands (first 0 per table left out). Real: 23,835 hands with 6 players dealt from 60 sampled decisions_v2 files. Raises the table could not play (made calls): 0. Built by scripts/simulate.py.

Stats are pooled over player-hands (made / opportunities), as the population values in training.

## Largest relative gaps

```
                                           sim   real  sim - real  ratio
sizing: open_min_rate                   0.2520 0.2199      0.0322 1.1464
actions preflop, not facing: bet/raise  0.1739 0.1549      0.0190 1.1224
actions river, facing a bet: bet/raise  0.0867 0.0816      0.0052 1.0633
stats: fold_to_3bet                     0.5442 0.5138      0.0304 1.0591
stats: limp                             0.0678 0.0716     -0.0038 0.9465
sizing: allin_rate                      0.0841 0.0799      0.0042 1.0520
flow: all-in share of bets/raises       0.0841 0.0799      0.0042 1.0520
actions turn, facing a bet: check/call  0.4219 0.4029      0.0190 1.0472
actions turn, facing a bet: fold        0.4644 0.4859     -0.0216 0.9556
actions river, facing a bet: check/call 0.3597 0.3724     -0.0127 0.9658
```

## All metrics

```
                                             sim   real  sim - real  ratio
stats: vpip                               0.2509 0.2506      0.0003 1.0011
stats: pfr                                0.1576 0.1562      0.0014 1.0090
stats: threebet                           0.0625 0.0637     -0.0012 0.9812
stats: limp                               0.0678 0.0716     -0.0038 0.9465
stats: fold_to_3bet                       0.5442 0.5138      0.0304 1.0591
stats: cbet                               0.6781 0.6605      0.0176 1.0267
stats: af                                 2.3436 2.3443     -0.0008 0.9997
sizing: open_mult                         2.8801 2.9350     -0.0548 0.9813
sizing: open_min_rate                     0.2520 0.2199      0.0322 1.1464
sizing: reraise_mult                      3.2963 3.3919     -0.0957 0.9718
sizing: bet_frac                          0.5953 0.5964     -0.0011 0.9982
sizing: postflop_raise_mult               3.1441 3.1443     -0.0002 0.9999
sizing: allin_rate                        0.0841 0.0799      0.0042 1.0520
flow: decisions per hand                  8.2900 8.2989     -0.0089 0.9989
flow: hands reaching the flop             0.4472 0.4541     -0.0068 0.9849
flow: hands reaching showdown             0.1655 0.1679     -0.0025 0.9852
flow: saw flop (per player-hand)          0.1725 0.1748     -0.0023 0.9866
flow: WTSD (showdown | saw flop)          0.3339 0.3347     -0.0008 0.9977
flow: all-in share of bets/raises         0.0841 0.0799      0.0042 1.0520
actions flop, facing a bet: bet/raise     0.1333 0.1307      0.0026 1.0200
actions flop, facing a bet: check/call    0.3306 0.3341     -0.0034 0.9897
actions flop, facing a bet: fold          0.5361 0.5353      0.0008 1.0015
actions flop, not facing: bet/raise       0.4019 0.3962      0.0057 1.0143
actions flop, not facing: check/call      0.5981 0.6035     -0.0054 0.9911
actions flop, not facing: fold            0.0000 0.0003     -0.0003 0.0000
actions preflop, facing a bet: bet/raise  0.1534 0.1524      0.0010 1.0066
actions preflop, facing a bet: check/call 0.1114 0.1126     -0.0012 0.9891
actions preflop, facing a bet: fold       0.7352 0.7350      0.0002 1.0003
actions preflop, not facing: bet/raise    0.1739 0.1549      0.0190 1.1224
actions preflop, not facing: check/call   0.8261 0.8451     -0.0190 0.9776
actions preflop, not facing: fold         0.0000 0.0000      0.0000    NaN
actions river, facing a bet: bet/raise    0.0867 0.0816      0.0052 1.0633
actions river, facing a bet: check/call   0.3597 0.3724     -0.0127 0.9658
actions river, facing a bet: fold         0.5536 0.5460      0.0076 1.0139
actions river, not facing: bet/raise      0.3827 0.3872     -0.0045 0.9883
actions river, not facing: check/call     0.6173 0.6117      0.0056 1.0092
actions river, not facing: fold           0.0000 0.0011     -0.0011 0.0000
actions turn, facing a bet: bet/raise     0.1138 0.1112      0.0026 1.0230
actions turn, facing a bet: check/call    0.4219 0.4029      0.0190 1.0472
actions turn, facing a bet: fold          0.4644 0.4859     -0.0216 0.9556
actions turn, not facing: bet/raise       0.3756 0.3864     -0.0108 0.9721
actions turn, not facing: check/call      0.6244 0.6131      0.0113 1.0184
actions turn, not facing: fold            0.0000 0.0005     -0.0005 0.0000
```

## Per-player spread (players with >= 200 hands)

Real players differ from each other; the model players are one model whose only individual input is their own history.

```
           players    p10    p50    p90
sim VPIP    4.0000 0.1862 0.2217 0.2379
sim PFR     4.0000 0.1043 0.1270 0.1488
sim AF      4.0000 0.9364 1.8384 2.3292
real VPIP 144.0000 0.1521 0.1978 0.2662
real PFR  144.0000 0.1209 0.1618 0.2090
real AF   137.0000 1.7150 3.6667 9.5333
```

## Do players play to their profile?

Seated profiles grouped by their real VPIP (all their hands in the data). Per group: each stat pooled over the group's simulated hands (sim) vs the same profiles' real rates, weighted by their simulated hands (real). Profiles with few real hands have noisy real rates (and the model sees them shrunk to the population).

```
          seated player-hands   players  VPIP sim  VPIP real  PFR sim  PFR real  limp sim  limp real  3-bet sim  3-bet real  fold to 3-bet sim  fold to 3-bet real  c-bet sim  c-bet real  AF sim  AF real
0%-15%              2791.0000  175.0000    0.1695     0.1332   0.1254    0.1087    0.0335     0.0163     0.0779      0.0588             0.5641              0.5502     0.8247      0.7590  3.0484   5.2879
15%-20%            49907.0000 2160.0000    0.1813     0.1804   0.1440    0.1462    0.0199     0.0178     0.0666      0.0718             0.5806              0.5349     0.6913      0.6765  2.9674   3.5944
20%-25%            58699.0000 2544.0000    0.2163     0.2212   0.1675    0.1765    0.0234     0.0215     0.0668      0.0741             0.6022              0.5831     0.6760      0.6688  2.7487   4.0942
25%-35%            32493.0000 1475.0000    0.2862     0.2882   0.1592    0.1685    0.0938     0.0908     0.0563      0.0615             0.5128              0.4933     0.6706      0.6489  2.1988   3.3068
35%-50%            23867.0000 1047.0000    0.3757     0.4138   0.1633    0.1748    0.1746     0.2085     0.0527      0.0584             0.4204              0.3679     0.6588      0.6695  1.9939   2.4220
50%-101%            8559.0000  507.0000    0.4381     0.5898   0.1564    0.1932    0.2637     0.3872     0.0593      0.0695             0.4216              0.2894     0.6838      0.6569  2.0119   2.3345
```

## Win rate by position (simulation; zero-sum, no rake)

```
          hands   bb/100     se
position                       
SB        30000 -22.4239 4.0014
BB        30000 -42.0881 4.2321
UTG       30000   8.7147 3.6471
HJ        30000  15.2682 3.9290
CO        30000  17.2768 3.9311
BTN       30000  23.2522 4.3259
```
