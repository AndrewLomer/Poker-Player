# Simulation: PS 100NLH, 6 model players per table

Players: 19,728 real-player profiles from data/processed/profiles_v1/PS_100NLH_6max (real stats as their starting history, real session lengths).

Stacks: each profile's own real starting stacks, drawn every hand. Stack bb p5/p25/p50/p75/p95: sim 20/66/101/126/219, real 20/67/101/125/220.

100,000 hands on 128 tables (883,804 decisions, 37 min), seed 0. Metrics on 100,000 hands (first 0 per table left out). Real: 17,377 hands with 6 players dealt from 60 sampled decisions_v2 files. Raises the table could not play (made calls): 0. Built by scripts/simulate.py.

Stats are pooled over player-hands (made / opportunities), as the population values in training.

## Largest relative gaps

```
                                             sim   real  sim - real  ratio
actions preflop, not facing: bet/raise    0.1513 0.1352      0.0161 1.1194
stats: limp                               0.0967 0.1068     -0.0102 0.9050
sizing: allin_rate                        0.0530 0.0485      0.0045 1.0924
flow: all-in share of bets/raises         0.0530 0.0485      0.0045 1.0924
sizing: open_min_rate                     0.0911 0.1003     -0.0092 0.9086
stats: threebet                           0.0481 0.0515     -0.0034 0.9349
flow: hands reaching showdown             0.1736 0.1839     -0.0103 0.9438
actions river, facing a bet: bet/raise    0.0905 0.0870      0.0035 1.0403
actions river, facing a bet: check/call   0.3688 0.3833     -0.0145 0.9623
actions preflop, facing a bet: check/call 0.1375 0.1427     -0.0052 0.9633
```

## All metrics

```
                                             sim   real  sim - real  ratio
stats: vpip                               0.2620 0.2640     -0.0019 0.9927
stats: pfr                                0.1452 0.1425      0.0027 1.0192
stats: threebet                           0.0481 0.0515     -0.0034 0.9349
stats: limp                               0.0967 0.1068     -0.0102 0.9050
stats: fold_to_3bet                       0.4789 0.4877     -0.0088 0.9820
stats: cbet                               0.6493 0.6480      0.0013 1.0020
stats: af                                 2.2350 2.1906      0.0443 1.0202
sizing: open_mult                         3.3568 3.3475      0.0094 1.0028
sizing: open_min_rate                     0.0911 0.1003     -0.0092 0.9086
sizing: reraise_mult                      3.2838 3.3099     -0.0261 0.9921
sizing: bet_frac                          0.6112 0.5958      0.0154 1.0258
sizing: postflop_raise_mult               3.0902 3.0984     -0.0083 0.9973
sizing: allin_rate                        0.0530 0.0485      0.0045 1.0924
flow: decisions per hand                  8.8380 8.9838     -0.1457 0.9838
flow: hands reaching the flop             0.5106 0.5264     -0.0157 0.9701
flow: hands reaching showdown             0.1736 0.1839     -0.0103 0.9438
flow: saw flop (per player-hand)          0.2031 0.2100     -0.0069 0.9671
flow: WTSD (showdown | saw flop)          0.3004 0.3078     -0.0074 0.9759
flow: all-in share of bets/raises         0.0530 0.0485      0.0045 1.0924
actions flop, facing a bet: bet/raise     0.1160 0.1167     -0.0007 0.9937
actions flop, facing a bet: check/call    0.3314 0.3410     -0.0096 0.9718
actions flop, facing a bet: fold          0.5526 0.5422      0.0104 1.0191
actions flop, not facing: bet/raise       0.3795 0.3719      0.0077 1.0206
actions flop, not facing: check/call      0.6205 0.6274     -0.0069 0.9889
actions flop, not facing: fold            0.0000 0.0007     -0.0007 0.0000
actions preflop, facing a bet: bet/raise  0.1409 0.1388      0.0022 1.0156
actions preflop, facing a bet: check/call 0.1375 0.1427     -0.0052 0.9633
actions preflop, facing a bet: fold       0.7216 0.7185      0.0031 1.0043
actions preflop, not facing: bet/raise    0.1513 0.1352      0.0161 1.1194
actions preflop, not facing: check/call   0.8487 0.8639     -0.0152 0.9824
actions preflop, not facing: fold         0.0000 0.0009     -0.0009 0.0000
actions river, facing a bet: bet/raise    0.0905 0.0870      0.0035 1.0403
actions river, facing a bet: check/call   0.3688 0.3833     -0.0145 0.9623
actions river, facing a bet: fold         0.5407 0.5297      0.0109 1.0207
actions river, not facing: bet/raise      0.3762 0.3825     -0.0063 0.9836
actions river, not facing: check/call     0.6238 0.6163      0.0075 1.0121
actions river, not facing: fold           0.0000 0.0012     -0.0012 0.0000
actions turn, facing a bet: bet/raise     0.1010 0.1038     -0.0027 0.9737
actions turn, facing a bet: check/call    0.4262 0.4226      0.0036 1.0086
actions turn, facing a bet: fold          0.4727 0.4736     -0.0009 0.9981
actions turn, not facing: bet/raise       0.3760 0.3695      0.0065 1.0176
actions turn, not facing: check/call      0.6240 0.6302     -0.0062 0.9902
actions turn, not facing: fold            0.0000 0.0003     -0.0003 0.0000
```

## Per-player spread (players with >= 200 hands)

Real players differ from each other; the model players are one model whose only individual input is their own history.

```
           players    p10    p50    p90
sim VPIP   63.0000 0.1507 0.1990 0.3830
sim PFR    63.0000 0.0982 0.1450 0.2005
sim AF     61.0000 1.4737 2.5000 8.0000
real VPIP  51.0000 0.1234 0.1775 0.2368
real PFR   51.0000 0.0959 0.1387 0.1864
real AF    50.0000 1.3886 2.5357 4.6300
```

## Do players play to their profile?

Seated profiles grouped by their real VPIP (all their hands in the data). Per group: each stat pooled over the group's simulated hands (sim) vs the same profiles' real rates, weighted by their simulated hands (real). Profiles with few real hands have noisy real rates (and the model sees them shrunk to the population).

```
          seated player-hands   players  VPIP sim  VPIP real  PFR sim  PFR real  limp sim  limp real  3-bet sim  3-bet real  fold to 3-bet sim  fold to 3-bet real  c-bet sim  c-bet real  AF sim  AF real
0%-15%             39815.0000 1348.0000    0.1489     0.1325   0.1139    0.1014    0.0184     0.0171     0.0441      0.0434             0.5116              0.5206     0.6410      0.6253  2.5956   3.1603
15%-20%           153690.0000 5016.0000    0.1806     0.1779   0.1376    0.1377    0.0193     0.0202     0.0473      0.0491             0.5752              0.5864     0.6511      0.6559  2.7863   3.3438
20%-25%           145315.0000 4909.0000    0.2154     0.2216   0.1529    0.1628    0.0339     0.0345     0.0490      0.0572             0.5561              0.5477     0.6623      0.6625  2.5930   3.1310
25%-35%           119172.0000 4056.0000    0.2801     0.2918   0.1445    0.1540    0.1150     0.1221     0.0452      0.0498             0.4633              0.4481     0.6419      0.6406  2.1671   2.6206
35%-50%            85248.0000 2886.0000    0.3824     0.4154   0.1481    0.1587    0.2245     0.2521     0.0477      0.0501             0.3154              0.3326     0.6261      0.6556  1.9900   2.5566
50%-101%           44860.0000 1495.0000    0.5158     0.6083   0.1700    0.1902    0.3413     0.4178     0.0589      0.0716             0.2615              0.2236     0.6679      0.6565  1.9646   2.4360
```

## Win rate by position (simulation; zero-sum, no rake)

```
           hands   bb/100     se
position                        
SB        100000 -23.9498 2.7652
BB        100000 -41.9994 2.9291
UTG       100000  12.2582 2.5541
HJ        100000   8.7625 2.5382
CO        100000  23.5104 2.7417
BTN       100000  21.4181 2.9000
```
