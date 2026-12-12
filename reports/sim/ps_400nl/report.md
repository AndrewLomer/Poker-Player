# Simulation: PS 400NLH, 6 model players per table

Players: 7,918 real-player profiles from data/processed/profiles_v1/PS_400NLH_6max (real stats as their starting history, real session lengths).

Stacks: each profile's own real starting stacks, drawn every hand. Stack bb p5/p25/p50/p75/p95: sim 17/27/90/110/189, real 17/29/97/112/193.

30,000 hands on 128 tables (250,907 decisions, 23 min), seed 0. Metrics on 30,000 hands (first 0 per table left out). Real: 23,835 hands with 6 players dealt from 60 sampled decisions_v2 files. Raises the table could not play (made calls): 0. Built by scripts/simulate.py.

Stats are pooled over player-hands (made / opportunities), as the population values in training.

## Largest relative gaps

```
                                             sim   real  sim - real  ratio
sizing: open_min_rate                     0.2511 0.2199      0.0312 1.1420
sizing: allin_rate                        0.0864 0.0799      0.0065 1.0814
flow: all-in share of bets/raises         0.0864 0.0799      0.0065 1.0814
actions river, facing a bet: bet/raise    0.0871 0.0816      0.0056 1.0681
stats: limp                               0.0733 0.0694      0.0039 1.0556
actions preflop, facing a bet: check/call 0.1147 0.1116      0.0032 1.0284
sizing: reraise_mult                      3.2969 3.3919     -0.0950 0.9720
actions turn, not facing: bet/raise       0.3759 0.3864     -0.0105 0.9729
actions river, facing a bet: check/call   0.3626 0.3724     -0.0099 0.9735
sizing: postflop_raise_mult               3.0627 3.1443     -0.0816 0.9741
```

## All metrics

```
                                             sim   real  sim - real  ratio
stats: vpip                               0.2523 0.2495      0.0029 1.0114
stats: pfr                                0.1565 0.1562      0.0004 1.0025
stats: threebet                           0.0639 0.0637      0.0002 1.0031
stats: limp                               0.0733 0.0694      0.0039 1.0556
stats: fold_to_3bet                       0.5167 0.5138      0.0029 1.0056
stats: cbet                               0.6606 0.6605      0.0001 1.0002
stats: af                                 2.3356 2.3443     -0.0087 0.9963
sizing: open_mult                         2.8868 2.9350     -0.0482 0.9836
sizing: open_min_rate                     0.2511 0.2199      0.0312 1.1420
sizing: reraise_mult                      3.2969 3.3919     -0.0950 0.9720
sizing: bet_frac                          0.5931 0.5963     -0.0032 0.9947
sizing: postflop_raise_mult               3.0627 3.1443     -0.0816 0.9741
sizing: allin_rate                        0.0864 0.0799      0.0065 1.0814
flow: decisions per hand                  8.3636 8.2989      0.0647 1.0078
flow: hands reaching the flop             0.4602 0.4541      0.0061 1.0134
flow: hands reaching showdown             0.1714 0.1679      0.0035 1.0206
flow: saw flop (per player-hand)          0.1779 0.1748      0.0031 1.0175
flow: WTSD (showdown | saw flop)          0.3365 0.3347      0.0018 1.0053
flow: all-in share of bets/raises         0.0864 0.0799      0.0065 1.0814
actions flop, facing a bet: bet/raise     0.1336 0.1307      0.0030 1.0229
actions flop, facing a bet: check/call    0.3341 0.3341      0.0000 1.0000
actions flop, facing a bet: fold          0.5323 0.5353     -0.0030 0.9944
actions flop, not facing: bet/raise       0.3937 0.3962     -0.0025 0.9936
actions flop, not facing: check/call      0.6063 0.6035      0.0028 1.0046
actions flop, not facing: fold            0.0000 0.0003     -0.0003 0.0000
actions preflop, facing a bet: bet/raise  0.1528 0.1523      0.0005 1.0033
actions preflop, facing a bet: check/call 0.1147 0.1116      0.0032 1.0284
actions preflop, facing a bet: fold       0.7324 0.7361     -0.0037 0.9950
actions preflop, not facing: bet/raise    0.1620 0.1589      0.0031 1.0197
actions preflop, not facing: check/call   0.8380 0.8408     -0.0028 0.9966
actions preflop, not facing: fold         0.0000 0.0003     -0.0003 0.0000
actions river, facing a bet: bet/raise    0.0871 0.0816      0.0056 1.0681
actions river, facing a bet: check/call   0.3626 0.3724     -0.0099 0.9735
actions river, facing a bet: fold         0.5503 0.5460      0.0043 1.0079
actions river, not facing: bet/raise      0.3833 0.3872     -0.0039 0.9899
actions river, not facing: check/call     0.6167 0.6117      0.0050 1.0081
actions river, not facing: fold           0.0000 0.0011     -0.0011 0.0000
actions turn, facing a bet: bet/raise     0.1096 0.1112     -0.0016 0.9856
actions turn, facing a bet: check/call    0.4062 0.4029      0.0034 1.0084
actions turn, facing a bet: fold          0.4842 0.4859     -0.0018 0.9963
actions turn, not facing: bet/raise       0.3759 0.3864     -0.0105 0.9729
actions turn, not facing: check/call      0.6241 0.6131      0.0110 1.0180
actions turn, not facing: fold            0.0000 0.0005     -0.0005 0.0000
```

## Per-player spread (players with >= 200 hands)

Real players differ from each other; the model players are one model whose only individual input is their own history.

```
           players    p10    p50    p90
sim VPIP    4.0000 0.1819 0.2109 0.2708
sim PFR     4.0000 0.1240 0.1428 0.1580
sim AF      4.0000 1.2868 2.0104 6.7250
real VPIP 144.0000 0.1521 0.1978 0.2662
real PFR  144.0000 0.1209 0.1618 0.2090
real AF   137.0000 1.7150 3.6667 9.5333
```

## Do players play to their profile?

Seated profiles grouped by their real VPIP (all their hands in the data). Per group: each stat pooled over the group's simulated hands (sim) vs the same profiles' real rates, weighted by their simulated hands (real). Profiles with few real hands have noisy real rates (and the model sees them shrunk to the population).

```
          seated player-hands   players  VPIP sim  VPIP real  PFR sim  PFR real  limp sim  limp real  3-bet sim  3-bet real  fold to 3-bet sim  fold to 3-bet real  c-bet sim  c-bet real  AF sim  AF real
0%-15%              2655.0000  166.0000    0.1687     0.1330   0.1168    0.1062    0.0485     0.0183     0.0677      0.0566             0.6000              0.5524     0.7439      0.7383  3.2203   5.0979
15%-20%            50243.0000 2149.0000    0.1815     0.1802   0.1446    0.1465    0.0197     0.0176     0.0677      0.0721             0.5536              0.5363     0.6569      0.6735  2.8740   3.5752
20%-25%            57902.0000 2547.0000    0.2155     0.2213   0.1657    0.1766    0.0256     0.0219     0.0695      0.0747             0.5708              0.5833     0.6687      0.6639  2.8229   4.1106
25%-35%            33100.0000 1500.0000    0.2898     0.2879   0.1600    0.1684    0.1024     0.0893     0.0591      0.0618             0.5054              0.4908     0.6817      0.6557  2.2521   3.2442
35%-50%            24492.0000 1071.0000    0.3773     0.4123   0.1625    0.1751    0.1893     0.2034     0.0557      0.0580             0.3878              0.3678     0.6280      0.6676  2.0051   2.4245
50%-101%            8039.0000  475.0000    0.4520     0.5856   0.1462    0.1913    0.2812     0.3772     0.0485      0.0707             0.3390              0.3181     0.6262      0.6610  1.8294   2.2688
```

## Win rate by position (simulation; zero-sum, no rake)

```
          hands   bb/100     se
position                       
SB        30000 -18.5454 4.0461
BB        30000 -40.8441 4.3566
UTG       30000   9.2523 3.6118
HJ        30000   8.5589 3.8199
CO        30000  16.6806 4.1312
BTN       30000  24.8976 4.4908
```
