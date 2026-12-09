# Simulation: PTY 50NLH, 6 model players per table

Players: 15,892 real-player profiles from data/processed/profiles_v1/PTY_50NLH_6max (real stats as their starting history, real session lengths).

Stacks: each profile's own real starting stacks, drawn every hand. Stack bb p5/p25/p50/p75/p95: sim 23/93/103/129/222, real 22/90/102/128/221.

30,000 hands on 128 tables (265,546 decisions, 15 min), seed 0. Metrics on 30,000 hands (first 0 per table left out). Real: 23,230 hands with 6 players dealt from 60 sampled decisions_v2 files. Raises the table could not play (made calls): 0. Built by scripts/simulate.py.

Stats are pooled over player-hands (made / opportunities), as the population values in training.

## Largest relative gaps

```
                                             sim   real  sim - real  ratio
sizing: open_min_rate                     0.1041 0.1256     -0.0215 0.8289
stats: limp                               0.1138 0.1312     -0.0174 0.8672
actions turn, facing a bet: bet/raise     0.0922 0.1059     -0.0137 0.8706
flow: hands reaching showdown             0.1642 0.1858     -0.0216 0.8838
actions preflop, facing a bet: check/call 0.1415 0.1578     -0.0163 0.8968
actions river, facing a bet: bet/raise    0.0856 0.0952     -0.0097 0.8986
stats: fold_to_3bet                       0.5141 0.4722      0.0419 1.0888
flow: saw flop (per player-hand)          0.2031 0.2218     -0.0187 0.9157
flow: hands reaching the flop             0.5073 0.5470     -0.0397 0.9275
sizing: postflop_raise_mult               3.0448 3.2000     -0.1553 0.9515
```

## All metrics

```
                                             sim   real  sim - real  ratio
stats: vpip                               0.2555 0.2658     -0.0103 0.9613
stats: pfr                                0.1348 0.1313      0.0035 1.0269
stats: threebet                           0.0446 0.0442      0.0004 1.0089
stats: limp                               0.1138 0.1312     -0.0174 0.8672
stats: fold_to_3bet                       0.5141 0.4722      0.0419 1.0888
stats: cbet                               0.6675 0.6732     -0.0057 0.9915
stats: af                                 2.2225 2.1489      0.0736 1.0343
sizing: open_mult                         3.6876 3.6614      0.0262 1.0072
sizing: open_min_rate                     0.1041 0.1256     -0.0215 0.8289
sizing: reraise_mult                      3.3330 3.2989      0.0341 1.0103
sizing: bet_frac                          0.6364 0.6180      0.0184 1.0297
sizing: postflop_raise_mult               3.0448 3.2000     -0.1553 0.9515
sizing: allin_rate                        0.0439 0.0438      0.0002 1.0037
flow: decisions per hand                  8.8515 9.1667     -0.3151 0.9656
flow: hands reaching the flop             0.5073 0.5470     -0.0397 0.9275
flow: hands reaching showdown             0.1642 0.1858     -0.0216 0.8838
flow: saw flop (per player-hand)          0.2031 0.2218     -0.0187 0.9157
flow: WTSD (showdown | saw flop)          0.2871 0.2970     -0.0099 0.9666
flow: all-in share of bets/raises         0.0439 0.0438      0.0002 1.0037
actions flop, facing a bet: bet/raise     0.1013 0.1039     -0.0027 0.9745
actions flop, facing a bet: check/call    0.3334 0.3402     -0.0067 0.9802
actions flop, facing a bet: fold          0.5653 0.5559      0.0094 1.0169
actions flop, not facing: bet/raise       0.3802 0.3727      0.0075 1.0201
actions flop, not facing: check/call      0.6198 0.6262     -0.0064 0.9898
actions flop, not facing: fold            0.0000 0.0011     -0.0011 0.0000
actions preflop, facing a bet: bet/raise  0.1306 0.1265      0.0041 1.0322
actions preflop, facing a bet: check/call 0.1415 0.1578     -0.0163 0.8968
actions preflop, facing a bet: fold       0.7279 0.7157      0.0122 1.0171
actions preflop, not facing: bet/raise    0.1374 0.1400     -0.0026 0.9813
actions preflop, not facing: check/call   0.8626 0.8537      0.0089 1.0104
actions preflop, not facing: fold         0.0000 0.0063     -0.0063 0.0000
actions river, facing a bet: bet/raise    0.0856 0.0952     -0.0097 0.8986
actions river, facing a bet: check/call   0.3464 0.3628     -0.0165 0.9546
actions river, facing a bet: fold         0.5681 0.5419      0.0261 1.0482
actions river, not facing: bet/raise      0.3593 0.3616     -0.0023 0.9936
actions river, not facing: check/call     0.6407 0.6365      0.0042 1.0066
actions river, not facing: fold           0.0000 0.0019     -0.0019 0.0000
actions turn, facing a bet: bet/raise     0.0922 0.1059     -0.0137 0.8706
actions turn, facing a bet: check/call    0.4325 0.4321      0.0004 1.0010
actions turn, facing a bet: fold          0.4752 0.4619      0.0133 1.0288
actions turn, not facing: bet/raise       0.3649 0.3666     -0.0017 0.9954
actions turn, not facing: check/call      0.6351 0.6325      0.0026 1.0041
actions turn, not facing: fold            0.0000 0.0009     -0.0009 0.0000
```

## Per-player spread (players with >= 200 hands)

Real players differ from each other; the model players are one model whose only individual input is their own history.

```
           players    p10    p50    p90
sim VPIP    5.0000 0.1686 0.2052 0.2639
sim PFR     5.0000 0.1357 0.1495 0.1679
sim AF      5.0000 1.2833 1.6667 8.0000
real VPIP 121.0000 0.1524 0.1858 0.2315
real PFR  121.0000 0.0945 0.1381 0.1772
real AF   121.0000 1.4815 2.7500 5.8333
```

## Do players play to their profile?

Seated profiles grouped by their real VPIP (all their hands in the data). Per group: each stat pooled over the group's simulated hands (sim) vs the same profiles' real rates, weighted by their simulated hands (real). Profiles with few real hands have noisy real rates (and the model sees them shrunk to the population).

```
          seated player-hands   players  VPIP sim  VPIP real  PFR sim  PFR real  limp sim  limp real  3-bet sim  3-bet real  fold to 3-bet sim  fold to 3-bet real  c-bet sim  c-bet real  AF sim  AF real
0%-15%              9729.0000  884.0000    0.1420     0.1347   0.1098    0.1067    0.0280     0.0222     0.0536      0.0501             0.6989              0.5548     0.7701      0.7586  3.6115   4.6817
15%-20%            52574.0000 4669.0000    0.1737     0.1798   0.1331    0.1369    0.0221     0.0253     0.0462      0.0490             0.6041              0.5752     0.6764      0.6759  2.7625   2.9949
20%-25%            47297.0000 4123.0000    0.2084     0.2200   0.1468    0.1568    0.0410     0.0470     0.0468      0.0529             0.5612              0.5701     0.6645      0.6768  2.5516   2.9181
25%-35%            29741.0000 2573.0000    0.2842     0.2931   0.1347    0.1377    0.1455     0.1556     0.0402      0.0412             0.4938              0.4362     0.6595      0.6487  2.1107   2.5109
35%-50%            24413.0000 2233.0000    0.3919     0.4165   0.1215    0.1313    0.2881     0.3118     0.0382      0.0404             0.3284              0.2831     0.6511      0.6739  2.0872   2.3875
50%-101%           12405.0000 1302.0000    0.5333     0.6006   0.1428    0.1596    0.4251     0.4841     0.0477      0.0547             0.2451              0.2110     0.6550      0.6865  1.7951   2.2953
```

## Win rate by position (simulation; zero-sum, no rake)

```
          hands   bb/100     se
position                       
SB        30000 -20.0396 5.5119
BB        30000 -43.6666 5.3334
UTG       30000   7.2492 4.9716
HJ        30000   6.3456 4.8941
CO        30000  22.9865 5.1901
BTN       30000  27.1250 5.6423
```
