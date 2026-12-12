# Simulation: FTP 100NLH, 6 model players per table

Players: 8,489 real-player profiles from data/processed/profiles_v1/FTP_100NLH_6max (real stats as their starting history, real session lengths).

Stacks: each profile's own real starting stacks, drawn every hand. Stack bb p5/p25/p50/p75/p95: sim 27/80/102/130/232, real 27/80/102/130/231.

30,000 hands on 128 tables (262,433 decisions, 11 min), seed 0. Metrics on 30,000 hands (first 0 per table left out). Real: 137,266 hands with 6 players dealt from 600 sampled decisions_v2 files. Raises the table could not play (made calls): 0. Built by scripts/simulate.py.

Stats are pooled over player-hands (made / opportunities), as the population values in training.

## Largest relative gaps

```
                                          sim   real  sim - real  ratio
actions river, facing a bet: bet/raise 0.0811 0.0875     -0.0063 0.9274
actions turn, facing a bet: bet/raise  0.0945 0.1019     -0.0074 0.9277
stats: threebet                        0.0473 0.0499     -0.0027 0.9462
sizing: open_min_rate                  0.0840 0.0799      0.0042 1.0522
actions preflop, not facing: bet/raise 0.1514 0.1441      0.0073 1.0505
sizing: allin_rate                     0.0485 0.0464      0.0021 1.0458
flow: all-in share of bets/raises      0.0485 0.0464      0.0021 1.0458
flow: hands reaching showdown          0.1594 0.1664     -0.0070 0.9580
actions river, not facing: bet/raise   0.3740 0.3631      0.0109 1.0301
flow: WTSD (showdown | saw flop)       0.2809 0.2888     -0.0079 0.9727
```

## All metrics

```
                                             sim   real  sim - real  ratio
stats: vpip                               0.2586 0.2584      0.0003 1.0010
stats: pfr                                0.1433 0.1424      0.0010 1.0069
stats: threebet                           0.0473 0.0499     -0.0027 0.9462
stats: limp                               0.0950 0.0967     -0.0017 0.9820
stats: fold_to_3bet                       0.5168 0.5136      0.0033 1.0064
stats: cbet                               0.6575 0.6538      0.0037 1.0057
stats: af                                 2.2909 2.3097     -0.0188 0.9918
sizing: open_mult                         3.3722 3.3993     -0.0272 0.9920
sizing: open_min_rate                     0.0840 0.0799      0.0042 1.0522
sizing: reraise_mult                      3.3134 3.3358     -0.0223 0.9933
sizing: bet_frac                          0.6533 0.6527      0.0006 1.0009
sizing: postflop_raise_mult               3.1794 3.2161     -0.0367 0.9886
sizing: allin_rate                        0.0485 0.0464      0.0021 1.0458
flow: decisions per hand                  8.7478 8.8307     -0.0829 0.9906
flow: hands reaching the flop             0.4996 0.5112     -0.0116 0.9772
flow: hands reaching showdown             0.1594 0.1664     -0.0070 0.9580
flow: saw flop (per player-hand)          0.1988 0.2028     -0.0040 0.9802
flow: WTSD (showdown | saw flop)          0.2809 0.2888     -0.0079 0.9727
flow: all-in share of bets/raises         0.0485 0.0464      0.0021 1.0458
actions flop, facing a bet: bet/raise     0.1137 0.1163     -0.0026 0.9779
actions flop, facing a bet: check/call    0.3279 0.3271      0.0008 1.0025
actions flop, facing a bet: fold          0.5583 0.5566      0.0017 1.0031
actions flop, not facing: bet/raise       0.3883 0.3830      0.0052 1.0137
actions flop, not facing: check/call      0.6117 0.6170     -0.0052 0.9915
actions flop, not facing: fold            0.0000 0.0000      0.0000    NaN
actions preflop, facing a bet: bet/raise  0.1394 0.1383      0.0010 1.0074
actions preflop, facing a bet: check/call 0.1347 0.1360     -0.0013 0.9905
actions preflop, facing a bet: fold       0.7259 0.7257      0.0003 1.0004
actions preflop, not facing: bet/raise    0.1514 0.1441      0.0073 1.0505
actions preflop, not facing: check/call   0.8486 0.8559     -0.0073 0.9915
actions preflop, not facing: fold         0.0000 0.0000      0.0000    NaN
actions river, facing a bet: bet/raise    0.0811 0.0875     -0.0063 0.9274
actions river, facing a bet: check/call   0.3623 0.3573      0.0050 1.0140
actions river, facing a bet: fold         0.5566 0.5553      0.0013 1.0024
actions river, not facing: bet/raise      0.3740 0.3631      0.0109 1.0301
actions river, not facing: check/call     0.6260 0.6369     -0.0109 0.9829
actions river, not facing: fold           0.0000 0.0000      0.0000    NaN
actions turn, facing a bet: bet/raise     0.0945 0.1019     -0.0074 0.9277
actions turn, facing a bet: check/call    0.4046 0.4067     -0.0021 0.9949
actions turn, facing a bet: fold          0.5009 0.4915      0.0094 1.0192
actions turn, not facing: bet/raise       0.3781 0.3714      0.0067 1.0180
actions turn, not facing: check/call      0.6219 0.6286     -0.0067 0.9893
actions turn, not facing: fold            0.0000 0.0000      0.0000    NaN
```

## Per-player spread (players with >= 200 hands)

Real players differ from each other; the model players are one model whose only individual input is their own history.

```
           players    p10    p50    p90
sim VPIP    3.0000 0.2256 0.2350 0.2840
sim PFR     3.0000 0.0436 0.0884 0.1578
sim AF      3.0000 1.1463 1.5833 3.7452
real VPIP 842.0000 0.1572 0.2018 0.2875
real PFR  842.0000 0.0988 0.1478 0.1952
real AF   840.0000 1.6078 2.7800 5.5212
```

## Do players play to their profile?

Seated profiles grouped by their real VPIP (all their hands in the data). Per group: each stat pooled over the group's simulated hands (sim) vs the same profiles' real rates, weighted by their simulated hands (real). Profiles with few real hands have noisy real rates (and the model sees them shrunk to the population).

```
          seated player-hands   players  VPIP sim  VPIP real  PFR sim  PFR real  limp sim  limp real  3-bet sim  3-bet real  fold to 3-bet sim  fold to 3-bet real  c-bet sim  c-bet real  AF sim  AF real
0%-15%              5151.0000  331.0000    0.2031     0.1249   0.1283    0.0934    0.0511     0.0203     0.0499      0.0457             0.4634              0.5657     0.6651      0.6128  2.3333   4.8186
15%-20%            49443.0000 2196.0000    0.1889     0.1782   0.1331    0.1340    0.0344     0.0237     0.0447      0.0497             0.5580              0.5777     0.6767      0.6440  2.6876   3.2631
20%-25%            54573.0000 2379.0000    0.2268     0.2229   0.1542    0.1626    0.0455     0.0324     0.0530      0.0539             0.5843              0.5805     0.6568      0.6610  2.4864   3.0117
25%-35%            33757.0000 1625.0000    0.2900     0.2883   0.1447    0.1563    0.1246     0.1122     0.0441      0.0487             0.5090              0.4517     0.6529      0.6478  2.2998   2.8091
35%-50%            22095.0000 1166.0000    0.3639     0.4092   0.1382    0.1602    0.2180     0.2354     0.0434      0.0457             0.3889              0.3432     0.6440      0.6358  2.0000   2.6362
50%-101%           11236.0000  786.0000    0.4441     0.6101   0.1487    0.1888    0.2925     0.4085     0.0472      0.0636             0.2913              0.2914     0.6280      0.6670  1.9775   2.4088
```

## Win rate by position (simulation; zero-sum, no rake)

```
          hands   bb/100     se
position                       
SB        30000 -21.0540 5.4115
BB        30000 -35.5549 5.5907
UTG       30000  16.0103 4.5886
HJ        30000   8.8892 5.0282
CO        30000  11.4182 5.2083
BTN       30000  20.2913 5.5974
```
