# Simulation: PS 100NLH, 6 model players per table

100,000 hands on 128 tables (789,052 decisions, 28 min), stacks 100 bb every hand, seed 0. Metrics on 87,200 hands (first 100 per table left out). Real: 17,377 hands with 6 players dealt from 60 sampled decisions_v2 files (real stacks vary). Raises the table could not play (made calls): 0. Built by scripts/simulate.py.

Stats are pooled over player-hands (made / opportunities), as the population values in training.

## Largest relative gaps

```
                                             sim   real  sim - real  ratio
stats: limp                               0.0222 0.1068     -0.0847 0.2076
sizing: open_min_rate                     0.0302 0.1003     -0.0701 0.3014
sizing: allin_rate                        0.0192 0.0485     -0.0293 0.3964
flow: all-in share of bets/raises         0.0192 0.0485     -0.0293 0.3964
flow: hands reaching showdown             0.0976 0.1839     -0.0863 0.5309
actions preflop, facing a bet: check/call 0.0814 0.1427     -0.0613 0.5703
flow: saw flop (per player-hand)          0.1357 0.2100     -0.0743 0.6462
flow: hands reaching the flop             0.3499 0.5264     -0.1765 0.6647
stats: fold_to_3bet                       0.5811 0.4877      0.0934 1.1916
flow: WTSD (showdown | saw flop)          0.2538 0.3078     -0.0539 0.8248
```

## All metrics

```
                                             sim   real  sim - real  ratio
stats: vpip                               0.2295 0.2640     -0.0345 0.8694
stats: pfr                                0.1584 0.1425      0.0159 1.1116
stats: threebet                           0.0541 0.0515      0.0026 1.0502
stats: limp                               0.0222 0.1068     -0.0847 0.2076
stats: fold_to_3bet                       0.5811 0.4877      0.0934 1.1916
stats: cbet                               0.6661 0.6480      0.0182 1.0280
stats: af                                 2.3651 2.1906      0.1744 1.0796
sizing: open_mult                         3.1141 3.3475     -0.2334 0.9303
sizing: open_min_rate                     0.0302 0.1003     -0.0701 0.3014
sizing: reraise_mult                      3.3516 3.3099      0.0417 1.0126
sizing: bet_frac                          0.6275 0.5958      0.0316 1.0531
sizing: postflop_raise_mult               2.6415 3.0984     -0.4569 0.8525
sizing: allin_rate                        0.0192 0.0485     -0.0293 0.3964
flow: decisions per hand                  7.8551 8.9838     -1.1287 0.8744
flow: hands reaching the flop             0.3499 0.5264     -0.1765 0.6647
flow: hands reaching showdown             0.0976 0.1839     -0.0863 0.5309
flow: saw flop (per player-hand)          0.1357 0.2100     -0.0743 0.6462
flow: WTSD (showdown | saw flop)          0.2538 0.3078     -0.0539 0.8248
flow: all-in share of bets/raises         0.0192 0.0485     -0.0293 0.3964
actions flop, facing a bet: bet/raise     0.1277 0.1167      0.0110 1.0944
actions flop, facing a bet: check/call    0.3443 0.3410      0.0032 1.0095
actions flop, facing a bet: fold          0.5280 0.5422     -0.0143 0.9737
actions flop, not facing: bet/raise       0.4197 0.3719      0.0478 1.1285
actions flop, not facing: check/call      0.5803 0.6274     -0.0471 0.9250
actions flop, not facing: fold            0.0000 0.0007     -0.0007 0.0000
actions preflop, facing a bet: bet/raise  0.1559 0.1388      0.0172 1.1237
actions preflop, facing a bet: check/call 0.0814 0.1427     -0.0613 0.5703
actions preflop, facing a bet: fold       0.7627 0.7185      0.0442 1.0615
actions preflop, not facing: bet/raise    0.1564 0.1352      0.0213 1.1576
actions preflop, not facing: check/call   0.8436 0.8639     -0.0204 0.9764
actions preflop, not facing: fold         0.0000 0.0009     -0.0009 0.0000
actions river, facing a bet: bet/raise    0.0800 0.0870     -0.0070 0.9197
actions river, facing a bet: check/call   0.3652 0.3833     -0.0180 0.9530
actions river, facing a bet: fold         0.5548 0.5297      0.0250 1.0472
actions river, not facing: bet/raise      0.3616 0.3825     -0.0209 0.9453
actions river, not facing: check/call     0.6384 0.6163      0.0221 1.0359
actions river, not facing: fold           0.0000 0.0012     -0.0012 0.0000
actions turn, facing a bet: bet/raise     0.0971 0.1038     -0.0067 0.9356
actions turn, facing a bet: check/call    0.3986 0.4226     -0.0240 0.9433
actions turn, facing a bet: fold          0.5043 0.4736      0.0306 1.0647
actions turn, not facing: bet/raise       0.3813 0.3695      0.0118 1.0318
actions turn, not facing: check/call      0.6187 0.6302     -0.0114 0.9818
actions turn, not facing: fold            0.0000 0.0003     -0.0003 0.0000
```

## Per-player spread (players with >= 200 hands)

Real players differ from each other; the model players are one model whose only individual input is their own history.

```
           players    p10    p50    p90
sim VPIP  768.0000 0.1579 0.2108 0.3204
sim PFR   768.0000 0.1123 0.1568 0.2081
sim AF    768.0000 1.4583 2.6667 5.3458
real VPIP  51.0000 0.1234 0.1775 0.2368
real PFR   51.0000 0.0959 0.1387 0.1864
real AF    50.0000 1.3886 2.5357 4.6300
```

## Win rate by position (simulation; zero-sum, no rake)

```
          hands   bb/100     se
position                       
SB        87200 -26.7654 3.3308
BB        87200 -40.5924 3.3973
UTG       87200   8.2072 2.7932
HJ        87200  14.1888 2.9120
CO        87200  20.3448 3.2996
BTN       87200  24.6170 3.4759
```
