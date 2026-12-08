# Simulation: PS 100NLH, 6 model players per table

Players: 19,728 real-player profiles from data/processed/profiles_v1/PS_100NLH_6max (real stats as their starting history, real session lengths).

Stacks: each profile's own real starting stacks, drawn every hand. Stack bb p5/p25/p50/p75/p95: sim 20/66/101/126/219, real 20/67/101/125/220.

100,000 hands on 128 tables (881,892 decisions, 38 min), seed 0. Metrics on 100,000 hands (first 0 per table left out). Real: 17,377 hands with 6 players dealt from 60 sampled decisions_v2 files. Raises the table could not play (made calls): 0. Built by scripts/simulate.py.

Stats are pooled over player-hands (made / opportunities), as the population values in training.

## Largest relative gaps

```
                                           sim   real  sim - real  ratio
sizing: postflop_raise_mult             2.6971 3.0984     -0.4014 0.8705
sizing: open_min_rate                   0.0882 0.1003     -0.0121 0.8798
sizing: allin_rate                      0.0541 0.0485      0.0056 1.1151
flow: all-in share of bets/raises       0.0541 0.0485      0.0056 1.1151
actions preflop, not facing: bet/raise  0.1499 0.1352      0.0148 1.1094
stats: limp                             0.0980 0.1068     -0.0089 0.9171
flow: hands reaching showdown           0.1711 0.1839     -0.0128 0.9302
actions turn, facing a bet: bet/raise   0.0978 0.1038     -0.0060 0.9424
actions river, facing a bet: check/call 0.3618 0.3833     -0.0215 0.9439
sizing: bet_frac                        0.6264 0.5958      0.0306 1.0513
```

## All metrics

```
                                             sim   real  sim - real  ratio
stats: vpip                               0.2621 0.2640     -0.0018 0.9931
stats: pfr                                0.1452 0.1425      0.0027 1.0191
stats: threebet                           0.0489 0.0515     -0.0026 0.9488
stats: limp                               0.0980 0.1068     -0.0089 0.9171
stats: fold_to_3bet                       0.4944 0.4877      0.0067 1.0138
stats: cbet                               0.6512 0.6480      0.0033 1.0050
stats: af                                 2.2683 2.1906      0.0776 1.0354
sizing: open_mult                         3.3173 3.3475     -0.0302 0.9910
sizing: open_min_rate                     0.0882 0.1003     -0.0121 0.8798
sizing: reraise_mult                      3.2544 3.3099     -0.0555 0.9832
sizing: bet_frac                          0.6264 0.5958      0.0306 1.0513
sizing: postflop_raise_mult               2.6971 3.0984     -0.4014 0.8705
sizing: allin_rate                        0.0541 0.0485      0.0056 1.1151
flow: decisions per hand                  8.8189 8.9838     -0.1649 0.9817
flow: hands reaching the flop             0.5103 0.5264     -0.0161 0.9695
flow: hands reaching showdown             0.1711 0.1839     -0.0128 0.9302
flow: saw flop (per player-hand)          0.2033 0.2100     -0.0066 0.9684
flow: WTSD (showdown | saw flop)          0.2959 0.3078     -0.0119 0.9615
flow: all-in share of bets/raises         0.0541 0.0485      0.0056 1.1151
actions flop, facing a bet: bet/raise     0.1130 0.1167     -0.0037 0.9683
actions flop, facing a bet: check/call    0.3291 0.3410     -0.0120 0.9649
actions flop, facing a bet: fold          0.5579 0.5422      0.0157 1.0289
actions flop, not facing: bet/raise       0.3808 0.3719      0.0089 1.0240
actions flop, not facing: check/call      0.6192 0.6274     -0.0082 0.9869
actions flop, not facing: fold            0.0000 0.0007     -0.0007 0.0000
actions preflop, facing a bet: bet/raise  0.1409 0.1388      0.0021 1.0154
actions preflop, facing a bet: check/call 0.1381 0.1427     -0.0047 0.9673
actions preflop, facing a bet: fold       0.7210 0.7185      0.0025 1.0035
actions preflop, not facing: bet/raise    0.1499 0.1352      0.0148 1.1094
actions preflop, not facing: check/call   0.8501 0.8639     -0.0139 0.9840
actions preflop, not facing: fold         0.0000 0.0009     -0.0009 0.0000
actions river, facing a bet: bet/raise    0.0863 0.0870     -0.0007 0.9916
actions river, facing a bet: check/call   0.3618 0.3833     -0.0215 0.9439
actions river, facing a bet: fold         0.5520 0.5297      0.0222 1.0420
actions river, not facing: bet/raise      0.3702 0.3825     -0.0122 0.9680
actions river, not facing: check/call     0.6298 0.6163      0.0134 1.0218
actions river, not facing: fold           0.0000 0.0012     -0.0012 0.0000
actions turn, facing a bet: bet/raise     0.0978 0.1038     -0.0060 0.9424
actions turn, facing a bet: check/call    0.4114 0.4226     -0.0112 0.9734
actions turn, facing a bet: fold          0.4908 0.4736      0.0172 1.0363
actions turn, not facing: bet/raise       0.3763 0.3695      0.0068 1.0184
actions turn, not facing: check/call      0.6237 0.6302     -0.0065 0.9897
actions turn, not facing: fold            0.0000 0.0003     -0.0003 0.0000
```

## Per-player spread (players with >= 200 hands)

Real players differ from each other; the model players are one model whose only individual input is their own history.

```
           players    p10    p50    p90
sim VPIP   63.0000 0.1367 0.2054 0.4474
sim PFR    63.0000 0.0967 0.1400 0.1969
sim AF     61.0000 1.4375 2.6667 5.5000
real VPIP  51.0000 0.1234 0.1775 0.2368
real PFR   51.0000 0.0959 0.1387 0.1864
real AF    50.0000 1.3886 2.5357 4.6300
```

## Do players play to their profile?

Seated profiles grouped by their real VPIP (all their hands in the data). Per group: each stat pooled over the group's simulated hands (sim) vs the same profiles' real rates, weighted by their simulated hands (real). Profiles with few real hands have noisy real rates (and the model sees them shrunk to the population).

```
          seated player-hands   players  VPIP sim  VPIP real  PFR sim  PFR real  limp sim  limp real  3-bet sim  3-bet real  fold to 3-bet sim  fold to 3-bet real  c-bet sim  c-bet real  AF sim  AF real
0%-15%             39863.0000 1348.0000    0.1494     0.1325   0.1114    0.1014    0.0201     0.0171     0.0432      0.0433             0.4941              0.5205     0.6211      0.6252  2.6903   3.1564
15%-20%           153767.0000 5018.0000    0.1801     0.1779   0.1371    0.1376    0.0198     0.0202     0.0463      0.0491             0.5884              0.5865     0.6558      0.6557  2.8184   3.3427
20%-25%           145314.0000 4907.0000    0.2147     0.2216   0.1539    0.1628    0.0339     0.0345     0.0502      0.0572             0.5863              0.5477     0.6636      0.6625  2.6977   3.1298
25%-35%           119114.0000 4053.0000    0.2795     0.2918   0.1450    0.1540    0.1160     0.1221     0.0462      0.0498             0.4844              0.4480     0.6381      0.6406  2.1548   2.6210
35%-50%            85276.0000 2888.0000    0.3825     0.4154   0.1475    0.1586    0.2268     0.2523     0.0499      0.0500             0.3474              0.3327     0.6484      0.6555  2.0073   2.5560
50%-101%           44815.0000 1495.0000    0.5225     0.6083   0.1704    0.1902    0.3479     0.4177     0.0610      0.0717             0.2260              0.2236     0.6544      0.6567  2.0165   2.4373
```

## Win rate by position (simulation; zero-sum, no rake)

```
           hands   bb/100     se
position                        
SB        100000 -25.1682 2.8146
BB        100000 -39.3517 2.9327
UTG       100000  12.3970 2.5119
HJ        100000  13.2051 2.5915
CO        100000  15.6356 2.7299
BTN       100000  23.2823 2.8709
```
