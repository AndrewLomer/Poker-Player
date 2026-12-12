# Simulation: PS 400NLH, 6 model players per table

Players: 7,725 real-player profiles from data/processed/profiles_v1/PS_400NLH_6max (real stats as their starting history, real session lengths).

Stacks: each profile's own real starting stacks, drawn every hand. Stack bb p5/p25/p50/p75/p95: sim 17/29/96/112/195, real 17/29/97/112/193.

30,000 hands on 128 tables (253,121 decisions, 10 min), seed 0. Metrics on 30,000 hands (first 0 per table left out). Real: 230,488 hands with 6 players dealt from 600 sampled decisions_v2 files. Raises the table could not play (made calls): 0. Built by scripts/simulate.py.

Stats are pooled over player-hands (made / opportunities), as the population values in training.

## Largest relative gaps

```
                                             sim   real  sim - real  ratio
actions river, facing a bet: bet/raise    0.0972 0.0889      0.0083 1.0929
actions turn, facing a bet: bet/raise     0.1013 0.1096     -0.0083 0.9241
actions preflop, not facing: bet/raise    0.1591 0.1685     -0.0095 0.9439
stats: limp                               0.0770 0.0730      0.0041 1.0555
sizing: open_min_rate                     0.2496 0.2370      0.0126 1.0530
sizing: allin_rate                        0.0848 0.0812      0.0037 1.0453
flow: all-in share of bets/raises         0.0848 0.0812      0.0037 1.0453
actions flop, facing a bet: bet/raise     0.1298 0.1351     -0.0053 0.9604
actions river, facing a bet: check/call   0.3661 0.3785     -0.0124 0.9673
actions preflop, facing a bet: check/call 0.1183 0.1149      0.0034 1.0298
```

## All metrics

```
                                             sim   real  sim - real  ratio
stats: vpip                               0.2557 0.2521      0.0036 1.0144
stats: pfr                                0.1566 0.1558      0.0008 1.0054
stats: threebet                           0.0638 0.0636      0.0002 1.0036
stats: limp                               0.0770 0.0730      0.0041 1.0555
stats: fold_to_3bet                       0.5302 0.5186      0.0115 1.0222
stats: cbet                               0.6576 0.6646     -0.0070 0.9895
stats: af                                 2.3338 2.3397     -0.0059 0.9975
sizing: open_mult                         2.9036 2.9240     -0.0204 0.9930
sizing: open_min_rate                     0.2496 0.2370      0.0126 1.0530
sizing: reraise_mult                      3.2978 3.3719     -0.0741 0.9780
sizing: bet_frac                          0.5983 0.5912      0.0070 1.0119
sizing: postflop_raise_mult               3.1266 3.1242      0.0024 1.0008
sizing: allin_rate                        0.0848 0.0812      0.0037 1.0453
flow: decisions per hand                  8.4374 8.3691      0.0682 1.0082
flow: hands reaching the flop             0.4707 0.4628      0.0078 1.0170
flow: hands reaching showdown             0.1730 0.1714      0.0016 1.0094
flow: saw flop (per player-hand)          0.1822 0.1786      0.0036 1.0203
flow: WTSD (showdown | saw flop)          0.3316 0.3349     -0.0032 0.9903
flow: all-in share of bets/raises         0.0848 0.0812      0.0037 1.0453
actions flop, facing a bet: bet/raise     0.1298 0.1351     -0.0053 0.9604
actions flop, facing a bet: check/call    0.3309 0.3312     -0.0003 0.9992
actions flop, facing a bet: fold          0.5393 0.5337      0.0056 1.0105
actions flop, not facing: bet/raise       0.3893 0.3959     -0.0066 0.9834
actions flop, not facing: check/call      0.6107 0.6037      0.0070 1.0115
actions flop, not facing: fold            0.0000 0.0004     -0.0004 0.0000
actions preflop, facing a bet: bet/raise  0.1528 0.1516      0.0012 1.0080
actions preflop, facing a bet: check/call 0.1183 0.1149      0.0034 1.0298
actions preflop, facing a bet: fold       0.7289 0.7335     -0.0046 0.9937
actions preflop, not facing: bet/raise    0.1591 0.1685     -0.0095 0.9439
actions preflop, not facing: check/call   0.8409 0.8312      0.0098 1.0117
actions preflop, not facing: fold         0.0000 0.0003     -0.0003 0.0000
actions river, facing a bet: bet/raise    0.0972 0.0889      0.0083 1.0929
actions river, facing a bet: check/call   0.3661 0.3785     -0.0124 0.9673
actions river, facing a bet: fold         0.5368 0.5326      0.0041 1.0077
actions river, not facing: bet/raise      0.3875 0.3952     -0.0077 0.9805
actions river, not facing: check/call     0.6125 0.6036      0.0089 1.0147
actions river, not facing: fold           0.0000 0.0012     -0.0012 0.0000
actions turn, facing a bet: bet/raise     0.1013 0.1096     -0.0083 0.9241
actions turn, facing a bet: check/call    0.4110 0.4099      0.0011 1.0027
actions turn, facing a bet: fold          0.4878 0.4806      0.0072 1.0150
actions turn, not facing: bet/raise       0.3860 0.3854      0.0006 1.0016
actions turn, not facing: check/call      0.6140 0.6144     -0.0004 0.9993
actions turn, not facing: fold            0.0000 0.0002     -0.0002 0.0000
```

## Per-player spread (players with >= 200 hands)

Real players differ from each other; the model players are one model whose only individual input is their own history.

```
           players    p10    p50     p90
sim VPIP    4.0000 0.1895 0.2531  0.3815
sim PFR     4.0000 0.0889 0.1123  0.1416
sim AF      4.0000 1.5003 3.5882 12.7000
real VPIP 933.0000 0.1730 0.2377  0.4169
real PFR  933.0000 0.0862 0.1550  0.2162
real AF   931.0000 1.3889 2.4802  4.6875
```

## Do players play to their profile?

Seated profiles grouped by their real VPIP (all their hands in the data). Per group: each stat pooled over the group's simulated hands (sim) vs the same profiles' real rates, weighted by their simulated hands (real). Profiles with few real hands have noisy real rates (and the model sees them shrunk to the population).

```
          seated player-hands   players  VPIP sim  VPIP real  PFR sim  PFR real  limp sim  limp real  3-bet sim  3-bet real  fold to 3-bet sim  fold to 3-bet real  c-bet sim  c-bet real  AF sim  AF real
0%-15%              2068.0000  125.0000    0.1678     0.1305   0.1199    0.1077    0.0350     0.0146     0.0762      0.0630             0.6154              0.5074     0.7206      0.7483  3.3023   5.6559
15%-20%            47193.0000 2021.0000    0.1852     0.1803   0.1461    0.1460    0.0218     0.0177     0.0715      0.0706             0.5425              0.5469     0.6715      0.6676  3.0281   3.5550
20%-25%            58896.0000 2489.0000    0.2174     0.2209   0.1669    0.1768    0.0275     0.0207     0.0689      0.0739             0.6000              0.5845     0.6521      0.6662  2.8601   4.0688
25%-35%            34621.0000 1530.0000    0.2832     0.2917   0.1589    0.1743    0.0951     0.0859     0.0574      0.0633             0.5023              0.4954     0.6450      0.6658  2.2780   3.3672
35%-50%            25342.0000 1065.0000    0.3800     0.4087   0.1565    0.1734    0.2006     0.2013     0.0533      0.0561             0.4293              0.3933     0.6555      0.6586  2.0175   2.4075
50%-101%            8382.0000  490.0000    0.4541     0.5998   0.1441    0.1963    0.2942     0.3871     0.0464      0.0730             0.3706              0.2978     0.6801      0.7042  1.6807   2.3479
```

## Win rate by position (simulation; zero-sum, no rake)

```
          hands   bb/100     se
position                       
SB        30000 -18.3860 4.2535
BB        30000 -47.3310 4.6289
UTG       30000   8.6462 3.7676
HJ        30000  15.6453 3.7885
CO        30000  17.9881 4.0112
BTN       30000  23.4374 4.4105
```
