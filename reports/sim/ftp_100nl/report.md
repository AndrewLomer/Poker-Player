# Simulation: FTP 100NLH, 6 model players per table

Players: 8,677 real-player profiles from data/processed/profiles_v1/FTP_100NLH_6max (real stats as their starting history, real session lengths).

Stacks: each profile's own real starting stacks, drawn every hand. Stack bb p5/p25/p50/p75/p95: sim 26/78/102/130/230, real 27/80/102/130/231.

30,000 hands on 128 tables (259,565 decisions, 13 min), seed 0. Metrics on 30,000 hands (first 0 per table left out). Real: 14,676 hands with 6 players dealt from 60 sampled decisions_v2 files. Raises the table could not play (made calls): 0. Built by scripts/simulate.py.

Stats are pooled over player-hands (made / opportunities), as the population values in training.

## Largest relative gaps

```
                                             sim   real  sim - real  ratio
stats: limp                               0.0909 0.1068     -0.0159 0.8514
actions river, facing a bet: bet/raise    0.0790 0.0876     -0.0086 0.9016
actions preflop, facing a bet: check/call 0.1301 0.1429     -0.0128 0.9105
actions turn, facing a bet: bet/raise     0.0970 0.1055     -0.0085 0.9196
flow: hands reaching showdown             0.1564 0.1699     -0.0135 0.9207
sizing: open_min_rate                     0.0724 0.0783     -0.0059 0.9243
flow: saw flop (per player-hand)          0.1932 0.2083     -0.0151 0.9274
flow: hands reaching the flop             0.4893 0.5230     -0.0337 0.9356
actions river, not facing: bet/raise      0.3494 0.3693     -0.0199 0.9462
actions turn, facing a bet: fold          0.5092 0.4843      0.0249 1.0513
```

## All metrics

```
                                             sim   real  sim - real  ratio
stats: vpip                               0.2548 0.2652     -0.0104 0.9610
stats: pfr                                0.1432 0.1428      0.0004 1.0029
stats: threebet                           0.0475 0.0500     -0.0025 0.9509
stats: limp                               0.0909 0.1068     -0.0159 0.8514
stats: fold_to_3bet                       0.5260 0.5196      0.0063 1.0122
stats: cbet                               0.6567 0.6579     -0.0012 0.9982
stats: af                                 2.3581 2.3262      0.0318 1.0137
sizing: open_mult                         3.3857 3.4124     -0.0267 0.9922
sizing: open_min_rate                     0.0724 0.0783     -0.0059 0.9243
sizing: reraise_mult                      3.3456 3.2924      0.0532 1.0162
sizing: bet_frac                          0.6547 0.6567     -0.0020 0.9969
sizing: postflop_raise_mult               3.1620 3.2512     -0.0892 0.9726
sizing: allin_rate                        0.0473 0.0483     -0.0010 0.9783
flow: decisions per hand                  8.6522 8.8944     -0.2422 0.9728
flow: hands reaching the flop             0.4893 0.5230     -0.0337 0.9356
flow: hands reaching showdown             0.1564 0.1699     -0.0135 0.9207
flow: saw flop (per player-hand)          0.1932 0.2083     -0.0151 0.9274
flow: WTSD (showdown | saw flop)          0.2851 0.2871     -0.0020 0.9929
flow: all-in share of bets/raises         0.0473 0.0483     -0.0010 0.9783
actions flop, facing a bet: bet/raise     0.1162 0.1132      0.0030 1.0265
actions flop, facing a bet: check/call    0.3238 0.3180      0.0058 1.0183
actions flop, facing a bet: fold          0.5600 0.5688     -0.0088 0.9845
actions flop, not facing: bet/raise       0.3918 0.3870      0.0049 1.0126
actions flop, not facing: check/call      0.6082 0.6130     -0.0049 0.9921
actions flop, not facing: fold            0.0000 0.0000      0.0000    NaN
actions preflop, facing a bet: bet/raise  0.1391 0.1387      0.0005 1.0035
actions preflop, facing a bet: check/call 0.1301 0.1429     -0.0128 0.9105
actions preflop, facing a bet: fold       0.7308 0.7185      0.0123 1.0171
actions preflop, not facing: bet/raise    0.1453 0.1471     -0.0018 0.9879
actions preflop, not facing: check/call   0.8547 0.8529      0.0018 1.0021
actions preflop, not facing: fold         0.0000 0.0000      0.0000    NaN
actions river, facing a bet: bet/raise    0.0790 0.0876     -0.0086 0.9016
actions river, facing a bet: check/call   0.3649 0.3622      0.0027 1.0075
actions river, facing a bet: fold         0.5561 0.5502      0.0059 1.0107
actions river, not facing: bet/raise      0.3494 0.3693     -0.0199 0.9462
actions river, not facing: check/call     0.6506 0.6307      0.0199 1.0315
actions river, not facing: fold           0.0000 0.0000      0.0000    NaN
actions turn, facing a bet: bet/raise     0.0970 0.1055     -0.0085 0.9196
actions turn, facing a bet: check/call    0.3938 0.4102     -0.0164 0.9601
actions turn, facing a bet: fold          0.5092 0.4843      0.0249 1.0513
actions turn, not facing: bet/raise       0.3626 0.3661     -0.0036 0.9903
actions turn, not facing: check/call      0.6374 0.6339      0.0036 1.0056
actions turn, not facing: fold            0.0000 0.0000      0.0000    NaN
```

## Per-player spread (players with >= 200 hands)

Real players differ from each other; the model players are one model whose only individual input is their own history.

```
           players    p10    p50    p90
sim VPIP    0.0000    NaN    NaN    NaN
sim PFR     0.0000    NaN    NaN    NaN
sim AF      0.0000    NaN    NaN    NaN
real VPIP  33.0000 0.1547 0.1849 0.2264
real PFR   33.0000 0.1087 0.1379 0.1808
real AF    33.0000 1.6476 3.0000 6.1667
```

## Do players play to their profile?

Seated profiles grouped by their real VPIP (all their hands in the data). Per group: each stat pooled over the group's simulated hands (sim) vs the same profiles' real rates, weighted by their simulated hands (real). Profiles with few real hands have noisy real rates (and the model sees them shrunk to the population).

```
          seated player-hands   players  VPIP sim  VPIP real  PFR sim  PFR real  limp sim  limp real  3-bet sim  3-bet real  fold to 3-bet sim  fold to 3-bet real  c-bet sim  c-bet real  AF sim  AF real
0%-15%              5570.0000  257.0000    0.1659     0.1270   0.1113    0.0920    0.0452     0.0269     0.0404      0.0456             0.5915              0.5225     0.6390      0.6095  3.0000   4.7915
15%-20%            48429.0000 2349.0000    0.1849     0.1793   0.1383    0.1358    0.0228     0.0220     0.0494      0.0502             0.6040              0.5804     0.6586      0.6561  2.7661   3.3759
20%-25%            54651.0000 2717.0000    0.2108     0.2224   0.1523    0.1636    0.0308     0.0321     0.0499      0.0547             0.5847              0.5917     0.6728      0.6618  2.6795   3.0575
25%-35%            34388.0000 1693.0000    0.2765     0.2906   0.1436    0.1559    0.1121     0.1167     0.0427      0.0485             0.5137              0.4636     0.6595      0.6504  2.4137   2.8868
35%-50%            20477.0000 1049.0000    0.3718     0.4099   0.1298    0.1501    0.2359     0.2553     0.0439      0.0445             0.3691              0.3569     0.6463      0.6745  2.1048   2.6658
50%-101%           12531.0000  602.0000    0.5063     0.5961   0.1579    0.1766    0.3419     0.4254     0.0530      0.0529             0.2379              0.2611     0.6071      0.6434  1.8953   2.3857
```

## Win rate by position (simulation; zero-sum, no rake)

```
          hands   bb/100     se
position                       
SB        30000 -29.4014 5.1270
BB        30000 -38.6458 5.2950
UTG       30000  15.7155 4.5741
HJ        30000  11.0798 4.8088
CO        30000  22.0825 5.1674
BTN       30000  19.1695 5.4808
```
