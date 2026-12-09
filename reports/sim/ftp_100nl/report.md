# Simulation: FTP 100NLH, 6 model players per table

Players: 8,623 real-player profiles from data/processed/profiles_v1/FTP_100NLH_6max (real stats as their starting history, real session lengths).

Stacks: each profile's own real starting stacks, drawn every hand. Stack bb p5/p25/p50/p75/p95: sim 27/77/102/130/231, real 27/80/102/130/231.

30,000 hands on 128 tables (259,786 decisions, 10 min), seed 0. Metrics on 30,000 hands (first 0 per table left out). Real: 14,676 hands with 6 players dealt from 60 sampled decisions_v2 files. Raises the table could not play (made calls): 0. Built by scripts/simulate.py.

Stats are pooled over player-hands (made / opportunities), as the population values in training.

## Largest relative gaps

```
                                             sim   real  sim - real  ratio
stats: limp                               0.0920 0.1068     -0.0148 0.8616
flow: hands reaching showdown             0.1554 0.1699     -0.0145 0.9148
sizing: open_min_rate                     0.0718 0.0783     -0.0065 0.9168
actions preflop, facing a bet: check/call 0.1310 0.1429     -0.0118 0.9171
actions preflop, not facing: bet/raise    0.1588 0.1471      0.0117 1.0798
actions turn, facing a bet: bet/raise     0.0972 0.1055     -0.0083 0.9217
flow: saw flop (per player-hand)          0.1944 0.2083     -0.0139 0.9333
flow: hands reaching the flop             0.4917 0.5230     -0.0313 0.9402
stats: threebet                           0.0472 0.0500     -0.0028 0.9443
actions flop, facing a bet: bet/raise     0.1082 0.1132     -0.0050 0.9557
```

## All metrics

```
                                             sim   real  sim - real  ratio
stats: vpip                               0.2558 0.2652     -0.0094 0.9645
stats: pfr                                0.1439 0.1428      0.0011 1.0075
stats: threebet                           0.0472 0.0500     -0.0028 0.9443
stats: limp                               0.0920 0.1068     -0.0148 0.8616
stats: fold_to_3bet                       0.5237 0.5196      0.0041 1.0079
stats: cbet                               0.6542 0.6579     -0.0037 0.9944
stats: af                                 2.3441 2.3262      0.0179 1.0077
sizing: open_mult                         3.3872 3.4124     -0.0252 0.9926
sizing: open_min_rate                     0.0718 0.0783     -0.0065 0.9168
sizing: reraise_mult                      3.3157 3.2924      0.0233 1.0071
sizing: bet_frac                          0.6555 0.6567     -0.0012 0.9982
sizing: postflop_raise_mult               3.2112 3.2512     -0.0400 0.9877
sizing: allin_rate                        0.0471 0.0483     -0.0012 0.9744
flow: decisions per hand                  8.6595 8.8944     -0.2349 0.9736
flow: hands reaching the flop             0.4917 0.5230     -0.0313 0.9402
flow: hands reaching showdown             0.1554 0.1699     -0.0145 0.9148
flow: saw flop (per player-hand)          0.1944 0.2083     -0.0139 0.9333
flow: WTSD (showdown | saw flop)          0.2813 0.2871     -0.0058 0.9797
flow: all-in share of bets/raises         0.0471 0.0483     -0.0012 0.9744
actions flop, facing a bet: bet/raise     0.1082 0.1132     -0.0050 0.9557
actions flop, facing a bet: check/call    0.3183 0.3180      0.0003 1.0010
actions flop, facing a bet: fold          0.5735 0.5688      0.0047 1.0083
actions flop, not facing: bet/raise       0.3893 0.3870      0.0023 1.0059
actions flop, not facing: check/call      0.6107 0.6130     -0.0023 0.9963
actions flop, not facing: fold            0.0000 0.0000      0.0000    NaN
actions preflop, facing a bet: bet/raise  0.1396 0.1387      0.0009 1.0066
actions preflop, facing a bet: check/call 0.1310 0.1429     -0.0118 0.9171
actions preflop, facing a bet: fold       0.7294 0.7185      0.0109 1.0152
actions preflop, not facing: bet/raise    0.1588 0.1471      0.0117 1.0798
actions preflop, not facing: check/call   0.8412 0.8529     -0.0117 0.9862
actions preflop, not facing: fold         0.0000 0.0000      0.0000    NaN
actions river, facing a bet: bet/raise    0.0854 0.0876     -0.0022 0.9747
actions river, facing a bet: check/call   0.3600 0.3622     -0.0022 0.9939
actions river, facing a bet: fold         0.5546 0.5502      0.0044 1.0080
actions river, not facing: bet/raise      0.3561 0.3693     -0.0132 0.9642
actions river, not facing: check/call     0.6439 0.6307      0.0132 1.0210
actions river, not facing: fold           0.0000 0.0000      0.0000    NaN
actions turn, facing a bet: bet/raise     0.0972 0.1055     -0.0083 0.9217
actions turn, facing a bet: check/call    0.4088 0.4102     -0.0014 0.9966
actions turn, facing a bet: fold          0.4940 0.4843      0.0097 1.0200
actions turn, not facing: bet/raise       0.3769 0.3661      0.0108 1.0294
actions turn, not facing: check/call      0.6231 0.6339     -0.0108 0.9830
actions turn, not facing: fold            0.0000 0.0000      0.0000    NaN
```

## Per-player spread (players with >= 200 hands)

Real players differ from each other; the model players are one model whose only individual input is their own history.

```
           players    p10    p50    p90
sim VPIP    4.0000 0.1487 0.1529 0.1914
sim PFR     4.0000 0.1058 0.1174 0.1516
sim AF      4.0000 1.3500 1.7500 2.3500
real VPIP  33.0000 0.1547 0.1849 0.2264
real PFR   33.0000 0.1087 0.1379 0.1808
real AF    33.0000 1.6476 3.0000 6.1667
```

## Do players play to their profile?

Seated profiles grouped by their real VPIP (all their hands in the data). Per group: each stat pooled over the group's simulated hands (sim) vs the same profiles' real rates, weighted by their simulated hands (real). Profiles with few real hands have noisy real rates (and the model sees them shrunk to the population).

```
          seated player-hands   players  VPIP sim  VPIP real  PFR sim  PFR real  limp sim  limp real  3-bet sim  3-bet real  fold to 3-bet sim  fold to 3-bet real  c-bet sim  c-bet real  AF sim  AF real
0%-15%              5660.0000  322.0000    0.1793     0.1238   0.1194    0.0915    0.0515     0.0224     0.0479      0.0489             0.5542              0.5731     0.6150      0.6462  2.5671   5.0808
15%-20%            47924.0000 2133.0000    0.1930     0.1798   0.1386    0.1349    0.0303     0.0231     0.0468      0.0486             0.5879              0.5829     0.6435      0.6510  2.5725   3.2809
20%-25%            54714.0000 2369.0000    0.2186     0.2213   0.1532    0.1640    0.0378     0.0298     0.0490      0.0546             0.5795              0.5843     0.6721      0.6668  2.6325   3.0705
25%-35%            35466.0000 1713.0000    0.2898     0.2913   0.1445    0.1545    0.1258     0.1183     0.0442      0.0495             0.4900              0.4556     0.6379      0.6349  2.2221   2.7740
35%-50%            20103.0000 1163.0000    0.3614     0.4132   0.1379    0.1541    0.2192     0.2557     0.0471      0.0458             0.3858              0.3691     0.6629      0.6422  2.1291   2.6005
50%-101%           12296.0000  911.0000    0.4305     0.6055   0.1419    0.1863    0.2882     0.4221     0.0498      0.0617             0.2872              0.2505     0.6580      0.6719  2.1283   2.5389
```

## Win rate by position (simulation; zero-sum, no rake)

```
          hands   bb/100     se
position                       
SB        30000 -18.2006 5.1847
BB        30000 -42.3993 5.6071
UTG       30000  11.2551 4.8615
HJ        30000  16.2393 4.7745
CO        30000  19.8977 4.9482
BTN       30000  13.2078 5.4864
```
