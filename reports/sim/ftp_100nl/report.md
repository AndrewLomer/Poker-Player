# Simulation: FTP 100NLH, 6 model players per table

Players: 8,672 real-player profiles from data/processed/profiles_v1/FTP_100NLH_6max (real stats as their starting history, real session lengths).

Stacks: each profile's own real starting stacks, drawn every hand. Stack bb p5/p25/p50/p75/p95: sim 27/77/102/130/230, real 27/80/102/130/231.

30,000 hands on 128 tables (261,837 decisions, 12 min), seed 0. Metrics on 30,000 hands (first 0 per table left out). Real: 14,676 hands with 6 players dealt from 60 sampled decisions_v2 files. Raises the table could not play (made calls): 0. Built by scripts/simulate.py.

Stats are pooled over player-hands (made / opportunities), as the population values in training.

## Largest relative gaps

```
                                          sim   real  sim - real  ratio
flow: hands reaching showdown          0.1532 0.1699     -0.0166 0.9021
actions turn, facing a bet: bet/raise  0.0955 0.1055     -0.0100 0.9053
sizing: open_min_rate                  0.0721 0.0783     -0.0062 0.9204
stats: threebet                        0.0465 0.0500     -0.0035 0.9299
stats: limp                            0.0962 0.1023     -0.0062 0.9399
actions river, facing a bet: bet/raise 0.0829 0.0876     -0.0047 0.9460
actions turn, facing a bet: fold       0.5101 0.4843      0.0257 1.0531
flow: saw flop (per player-hand)       0.1978 0.2083     -0.0105 0.9498
flow: WTSD (showdown | saw flop)       0.2729 0.2871     -0.0143 0.9502
flow: hands reaching the flop          0.4971 0.5230     -0.0258 0.9506
```

## All metrics

```
                                             sim   real  sim - real  ratio
stats: vpip                               0.2569 0.2629     -0.0060 0.9771
stats: pfr                                0.1425 0.1428     -0.0003 0.9982
stats: threebet                           0.0465 0.0500     -0.0035 0.9299
stats: limp                               0.0962 0.1023     -0.0062 0.9399
stats: fold_to_3bet                       0.5216 0.5196      0.0019 1.0037
stats: cbet                               0.6518 0.6579     -0.0061 0.9907
stats: af                                 2.3647 2.3262      0.0385 1.0165
sizing: open_mult                         3.3895 3.4124     -0.0229 0.9933
sizing: open_min_rate                     0.0721 0.0783     -0.0062 0.9204
sizing: reraise_mult                      3.3166 3.2924      0.0243 1.0074
sizing: bet_frac                          0.6568 0.6564      0.0005 1.0007
sizing: postflop_raise_mult               3.1291 3.2512     -0.1221 0.9624
sizing: allin_rate                        0.0476 0.0483     -0.0008 0.9844
flow: decisions per hand                  8.7279 8.8944     -0.1665 0.9813
flow: hands reaching the flop             0.4971 0.5230     -0.0258 0.9506
flow: hands reaching showdown             0.1532 0.1699     -0.0166 0.9021
flow: saw flop (per player-hand)          0.1978 0.2083     -0.0105 0.9498
flow: WTSD (showdown | saw flop)          0.2729 0.2871     -0.0143 0.9502
flow: all-in share of bets/raises         0.0476 0.0483     -0.0008 0.9844
actions flop, facing a bet: bet/raise     0.1113 0.1132     -0.0019 0.9833
actions flop, facing a bet: check/call    0.3165 0.3180     -0.0015 0.9954
actions flop, facing a bet: fold          0.5721 0.5688      0.0034 1.0059
actions flop, not facing: bet/raise       0.3807 0.3870     -0.0062 0.9839
actions flop, not facing: check/call      0.6193 0.6130      0.0062 1.0102
actions flop, not facing: fold            0.0000 0.0000      0.0000    NaN
actions preflop, facing a bet: bet/raise  0.1385 0.1386     -0.0001 0.9994
actions preflop, facing a bet: check/call 0.1338 0.1407     -0.0069 0.9511
actions preflop, facing a bet: fold       0.7277 0.7207      0.0070 1.0097
actions preflop, not facing: bet/raise    0.1466 0.1484     -0.0018 0.9877
actions preflop, not facing: check/call   0.8534 0.8516      0.0018 1.0021
actions preflop, not facing: fold         0.0000 0.0000      0.0000    NaN
actions river, facing a bet: bet/raise    0.0829 0.0876     -0.0047 0.9460
actions river, facing a bet: check/call   0.3554 0.3622     -0.0068 0.9811
actions river, facing a bet: fold         0.5618 0.5502      0.0116 1.0210
actions river, not facing: bet/raise      0.3686 0.3693     -0.0007 0.9982
actions river, not facing: check/call     0.6314 0.6307      0.0007 1.0010
actions river, not facing: fold           0.0000 0.0000      0.0000    NaN
actions turn, facing a bet: bet/raise     0.0955 0.1055     -0.0100 0.9053
actions turn, facing a bet: check/call    0.3944 0.4102     -0.0157 0.9616
actions turn, facing a bet: fold          0.5101 0.4843      0.0257 1.0531
actions turn, not facing: bet/raise       0.3741 0.3661      0.0080 1.0217
actions turn, not facing: check/call      0.6259 0.6339     -0.0080 0.9874
actions turn, not facing: fold            0.0000 0.0000      0.0000    NaN
```

## Per-player spread (players with >= 200 hands)

Real players differ from each other; the model players are one model whose only individual input is their own history.

```
           players    p10    p50    p90
sim VPIP    4.0000 0.1674 0.1731 0.1931
sim PFR     4.0000 0.1169 0.1289 0.1336
sim AF      4.0000 1.7669 2.6500 5.1000
real VPIP  33.0000 0.1547 0.1849 0.2264
real PFR   33.0000 0.1087 0.1379 0.1808
real AF    33.0000 1.6476 3.0000 6.1667
```

## Do players play to their profile?

Seated profiles grouped by their real VPIP (all their hands in the data). Per group: each stat pooled over the group's simulated hands (sim) vs the same profiles' real rates, weighted by their simulated hands (real). Profiles with few real hands have noisy real rates (and the model sees them shrunk to the population).

```
          seated player-hands   players  VPIP sim  VPIP real  PFR sim  PFR real  limp sim  limp real  3-bet sim  3-bet real  fold to 3-bet sim  fold to 3-bet real  c-bet sim  c-bet real  AF sim  AF real
0%-15%              5787.0000  358.0000    0.1852     0.1253   0.1064    0.0906    0.0805     0.0241     0.0380      0.0466             0.4699              0.5600     0.6700      0.6369  2.6524   4.8179
15%-20%            49067.0000 2192.0000    0.1919     0.1796   0.1357    0.1342    0.0348     0.0237     0.0471      0.0491             0.5556              0.5823     0.6420      0.6534  2.7276   3.2965
20%-25%            55374.0000 2441.0000    0.2212     0.2219   0.1529    0.1637    0.0418     0.0304     0.0490      0.0544             0.5906              0.5832     0.6684      0.6628  2.6555   3.0523
25%-35%            34908.0000 1724.0000    0.2912     0.2921   0.1440    0.1559    0.1300     0.1151     0.0450      0.0500             0.5089              0.4538     0.6578      0.6433  2.2235   2.8013
35%-50%            19582.0000 1141.0000    0.3643     0.4118   0.1373    0.1549    0.2224     0.2485     0.0446      0.0452             0.3851              0.3757     0.6430      0.6438  2.1618   2.6257
50%-101%           11513.0000  801.0000    0.4545     0.6011   0.1444    0.1807    0.3101     0.4147     0.0448      0.0590             0.2755              0.2167     0.6036      0.6744  2.0021   2.3552
```

## Win rate by position (simulation; zero-sum, no rake)

```
          hands   bb/100     se
position                       
SB        30000 -21.3744 5.1384
BB        30000 -41.3645 5.4073
UTG       30000   7.5417 4.7237
HJ        30000   9.6157 4.8557
CO        30000  19.1047 5.1378
BTN       30000  26.4768 5.3803
```
