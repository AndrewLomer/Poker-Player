# Simulation: PS 100NLH, 6 model players per table

Players: 6,352 real-player profiles from data/processed/profiles_v1/PS_100NLH_6max (real stats as their starting history, real session lengths).

Stacks: each profile's own real starting stacks, drawn every hand. Stack bb p5/p25/p50/p75/p95: sim 20/67/101/125/220, real 20/67/101/125/220.

30,000 hands on 128 tables (268,221 decisions, 15 min), seed 0. Metrics on 30,000 hands (first 0 per table left out). Real: 17,377 hands with 6 players dealt from 60 sampled decisions_v2 files. Raises the table could not play (made calls): 0. Built by scripts/simulate.py.

Stats are pooled over player-hands (made / opportunities), as the population values in training.

## Largest relative gaps

```
                                          sim   real  sim - real  ratio
actions preflop, not facing: bet/raise 0.1538 0.1342      0.0196 1.1461
sizing: open_min_rate                  0.0905 0.1003     -0.0098 0.9021
actions river, facing a bet: bet/raise 0.0954 0.0870      0.0084 1.0961
sizing: allin_rate                     0.0525 0.0485      0.0040 1.0824
flow: all-in share of bets/raises      0.0525 0.0485      0.0040 1.0824
stats: threebet                        0.0484 0.0515     -0.0031 0.9402
flow: hands reaching showdown          0.1745 0.1839     -0.0095 0.9486
actions turn, facing a bet: bet/raise  0.1091 0.1038      0.0053 1.0514
flow: WTSD (showdown | saw flop)       0.2927 0.3078     -0.0151 0.9509
actions river, not facing: bet/raise   0.3985 0.3825      0.0160 1.0418
```

## All metrics

```
                                             sim   real  sim - real  ratio
stats: vpip                               0.2661 0.2616      0.0044 1.0169
stats: pfr                                0.1446 0.1425      0.0022 1.0152
stats: threebet                           0.0484 0.0515     -0.0031 0.9402
stats: limp                               0.1036 0.1024      0.0012 1.0113
stats: fold_to_3bet                       0.4825 0.4877     -0.0051 0.9894
stats: cbet                               0.6553 0.6480      0.0073 1.0112
stats: af                                 2.2147 2.1906      0.0241 1.0110
sizing: open_mult                         3.3757 3.3475      0.0282 1.0084
sizing: open_min_rate                     0.0905 0.1003     -0.0098 0.9021
sizing: reraise_mult                      3.3128 3.3099      0.0029 1.0009
sizing: bet_frac                          0.6096 0.5957      0.0140 1.0235
sizing: postflop_raise_mult               3.0375 3.0984     -0.0609 0.9803
sizing: allin_rate                        0.0525 0.0485      0.0040 1.0824
flow: decisions per hand                  8.9407 8.9838     -0.0431 0.9952
flow: hands reaching the flop             0.5234 0.5264     -0.0030 0.9944
flow: hands reaching showdown             0.1745 0.1839     -0.0095 0.9486
flow: saw flop (per player-hand)          0.2091 0.2100     -0.0009 0.9959
flow: WTSD (showdown | saw flop)          0.2927 0.3078     -0.0151 0.9509
flow: all-in share of bets/raises         0.0525 0.0485      0.0040 1.0824
actions flop, facing a bet: bet/raise     0.1143 0.1167     -0.0024 0.9791
actions flop, facing a bet: check/call    0.3327 0.3410     -0.0083 0.9757
actions flop, facing a bet: fold          0.5530 0.5422      0.0107 1.0198
actions flop, not facing: bet/raise       0.3835 0.3719      0.0116 1.0313
actions flop, not facing: check/call      0.6165 0.6274     -0.0109 0.9826
actions flop, not facing: fold            0.0000 0.0007     -0.0007 0.0000
actions preflop, facing a bet: bet/raise  0.1401 0.1388      0.0013 1.0095
actions preflop, facing a bet: check/call 0.1430 0.1406      0.0025 1.0175
actions preflop, facing a bet: fold       0.7169 0.7206     -0.0038 0.9948
actions preflop, not facing: bet/raise    0.1538 0.1342      0.0196 1.1461
actions preflop, not facing: check/call   0.8462 0.8649     -0.0188 0.9783
actions preflop, not facing: fold         0.0000 0.0008     -0.0008 0.0000
actions river, facing a bet: bet/raise    0.0954 0.0870      0.0084 1.0961
actions river, facing a bet: check/call   0.3801 0.3833     -0.0031 0.9919
actions river, facing a bet: fold         0.5245 0.5297     -0.0052 0.9901
actions river, not facing: bet/raise      0.3985 0.3825      0.0160 1.0418
actions river, not facing: check/call     0.6015 0.6163     -0.0148 0.9760
actions river, not facing: fold           0.0000 0.0012     -0.0012 0.0000
actions turn, facing a bet: bet/raise     0.1091 0.1038      0.0053 1.0514
actions turn, facing a bet: check/call    0.4207 0.4226     -0.0019 0.9955
actions turn, facing a bet: fold          0.4702 0.4736     -0.0034 0.9928
actions turn, not facing: bet/raise       0.3845 0.3695      0.0150 1.0405
actions turn, not facing: check/call      0.6155 0.6302     -0.0146 0.9768
actions turn, not facing: fold            0.0000 0.0003     -0.0003 0.0000
```

## Per-player spread (players with >= 200 hands)

Real players differ from each other; the model players are one model whose only individual input is their own history.

```
           players    p10    p50    p90
sim VPIP    9.0000 0.1749 0.1970 0.5919
sim PFR     9.0000 0.0872 0.1299 0.1645
sim AF      9.0000 1.2359 2.0000 3.3857
real VPIP  51.0000 0.1234 0.1775 0.2368
real PFR   51.0000 0.0959 0.1387 0.1864
real AF    50.0000 1.3886 2.5357 4.6300
```

## Do players play to their profile?

Seated profiles grouped by their real VPIP (all their hands in the data). Per group: each stat pooled over the group's simulated hands (sim) vs the same profiles' real rates, weighted by their simulated hands (real). Profiles with few real hands have noisy real rates (and the model sees them shrunk to the population).

```
          seated player-hands   players  VPIP sim  VPIP real  PFR sim  PFR real  limp sim  limp real  3-bet sim  3-bet real  fold to 3-bet sim  fold to 3-bet real  c-bet sim  c-bet real  AF sim  AF real
0%-15%             11981.0000  441.0000    0.1559     0.1316   0.1122    0.1016    0.0270     0.0150     0.0451      0.0440             0.5625              0.5112     0.6180      0.6305  2.4611   3.2019
15%-20%            46739.0000 1442.0000    0.1893     0.1781   0.1353    0.1358    0.0307     0.0216     0.0478      0.0477             0.5810              0.5870     0.6719      0.6568  2.6158   3.2330
20%-25%            45019.0000 1454.0000    0.2220     0.2215   0.1562    0.1635    0.0384     0.0329     0.0528      0.0570             0.5465              0.5565     0.6590      0.6831  2.4876   3.1785
25%-35%            34464.0000 1253.0000    0.3019     0.2932   0.1497    0.1584    0.1352     0.1171     0.0477      0.0515             0.4499              0.4419     0.6538      0.6352  2.1249   2.6944
35%-50%            26181.0000 1083.0000    0.3865     0.4134   0.1482    0.1596    0.2318     0.2428     0.0437      0.0499             0.3347              0.3280     0.6363      0.6809  2.0389   2.5134
50%-101%           12217.0000  671.0000    0.4707     0.5994   0.1473    0.1833    0.3292     0.4149     0.0508      0.0640             0.2712              0.2288     0.6604      0.6385  1.9314   2.2729
```

## Win rate by position (simulation; zero-sum, no rake)

```
          hands   bb/100     se
position                       
SB        30000 -21.7421 5.2682
BB        30000 -51.1628 5.4226
UTG       30000   6.1691 4.8797
HJ        30000  14.0805 4.7328
CO        30000  18.0859 5.2731
BTN       30000  34.5694 5.7410
```
