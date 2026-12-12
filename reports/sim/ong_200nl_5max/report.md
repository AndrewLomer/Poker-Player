# Simulation: ONG 200NLH, 5 model players per table

Players: 6,234 real-player profiles from data/processed/profiles_v1/ONG_200NLH_5max (real stats as their starting history, real session lengths).

Stacks: each profile's own real starting stacks, drawn every hand. Stack bb p5/p25/p50/p75/p95: sim 25/80/102/133/238, real 25/78/102/133/239.

30,000 hands on 128 tables (236,910 decisions, 24 min), seed 0. Metrics on 30,000 hands (first 0 per table left out). Real: 32,256 hands with 5 players dealt from 60 sampled decisions_v2 files. Raises the table could not play (made calls): 0. Built by scripts/simulate.py.

Stats are pooled over player-hands (made / opportunities), as the population values in training.

## Largest relative gaps

```
                                          sim   real  sim - real  ratio
sizing: allin_rate                     0.0519 0.0483      0.0037 1.0758
flow: all-in share of bets/raises      0.0519 0.0483      0.0037 1.0758
actions flop, facing a bet: bet/raise  0.1055 0.1105     -0.0049 0.9555
actions turn, facing a bet: fold       0.4840 0.4647      0.0193 1.0415
actions turn, facing a bet: check/call 0.4212 0.4387     -0.0175 0.9602
sizing: postflop_raise_mult            3.1257 3.1975     -0.0717 0.9776
actions river, facing a bet: bet/raise 0.0795 0.0778      0.0017 1.0221
stats: af                              2.2188 2.1709      0.0479 1.0221
stats: threebet                        0.0571 0.0583     -0.0012 0.9798
actions turn, facing a bet: bet/raise  0.0948 0.0966     -0.0018 0.9811
```

## All metrics

```
                                             sim   real  sim - real  ratio
stats: vpip                               0.3072 0.3051      0.0021 1.0070
stats: pfr                                0.1648 0.1639      0.0010 1.0060
stats: threebet                           0.0571 0.0583     -0.0012 0.9798
stats: limp                               0.1217 0.1222     -0.0005 0.9962
stats: fold_to_3bet                       0.4657 0.4620      0.0037 1.0080
stats: cbet                               0.6384 0.6453     -0.0069 0.9893
stats: af                                 2.2188 2.1709      0.0479 1.0221
sizing: open_mult                         3.3974 3.3901      0.0072 1.0021
sizing: open_min_rate                     0.1031 0.1038     -0.0008 0.9926
sizing: reraise_mult                      3.2658 3.2799     -0.0142 0.9957
sizing: bet_frac                          0.6689 0.6632      0.0057 1.0086
sizing: postflop_raise_mult               3.1257 3.1975     -0.0717 0.9776
sizing: allin_rate                        0.0519 0.0483      0.0037 1.0758
flow: decisions per hand                  7.8970 7.9143     -0.0173 0.9978
flow: hands reaching the flop             0.5287 0.5246      0.0041 1.0078
flow: hands reaching showdown             0.1823 0.1835     -0.0012 0.9933
flow: saw flop (per player-hand)          0.2517 0.2510      0.0006 1.0026
flow: WTSD (showdown | saw flop)          0.3089 0.3122     -0.0033 0.9894
flow: all-in share of bets/raises         0.0519 0.0483      0.0037 1.0758
actions flop, facing a bet: bet/raise     0.1055 0.1105     -0.0049 0.9555
actions flop, facing a bet: check/call    0.3447 0.3458     -0.0011 0.9969
actions flop, facing a bet: fold          0.5497 0.5438      0.0060 1.0110
actions flop, not facing: bet/raise       0.3712 0.3731     -0.0019 0.9950
actions flop, not facing: check/call      0.6288 0.6260      0.0027 1.0044
actions flop, not facing: fold            0.0000 0.0009     -0.0009 0.0000
actions preflop, facing a bet: bet/raise  0.1588 0.1576      0.0012 1.0077
actions preflop, facing a bet: check/call 0.1689 0.1676      0.0013 1.0077
actions preflop, facing a bet: fold       0.6723 0.6748     -0.0025 0.9963
actions preflop, not facing: bet/raise    0.1702 0.1681      0.0021 1.0125
actions preflop, not facing: check/call   0.8298 0.8294      0.0004 1.0005
actions preflop, not facing: fold         0.0000 0.0025     -0.0025 0.0000
actions river, facing a bet: bet/raise    0.0795 0.0778      0.0017 1.0221
actions river, facing a bet: check/call   0.3769 0.3809     -0.0040 0.9895
actions river, facing a bet: fold         0.5436 0.5414      0.0023 1.0042
actions river, not facing: bet/raise      0.3569 0.3618     -0.0049 0.9864
actions river, not facing: check/call     0.6431 0.6366      0.0065 1.0102
actions river, not facing: fold           0.0000 0.0016     -0.0016 0.0000
actions turn, facing a bet: bet/raise     0.0948 0.0966     -0.0018 0.9811
actions turn, facing a bet: check/call    0.4212 0.4387     -0.0175 0.9602
actions turn, facing a bet: fold          0.4840 0.4647      0.0193 1.0415
actions turn, not facing: bet/raise       0.3681 0.3669      0.0013 1.0035
actions turn, not facing: check/call      0.6319 0.6327     -0.0008 0.9987
actions turn, not facing: fold            0.0000 0.0005     -0.0005 0.0000
```

## Per-player spread (players with >= 200 hands)

Real players differ from each other; the model players are one model whose only individual input is their own history.

```
           players    p10    p50    p90
sim VPIP   13.0000 0.1851 0.2339 0.4943
sim PFR    13.0000 0.0991 0.1826 0.2170
sim AF     13.0000 1.4048 2.5000 4.7048
real VPIP 173.0000 0.1823 0.2294 0.3135
real PFR  173.0000 0.1237 0.1671 0.2153
real AF   172.0000 1.6781 2.8000 5.2450
```

## Do players play to their profile?

Seated profiles grouped by their real VPIP (all their hands in the data). Per group: each stat pooled over the group's simulated hands (sim) vs the same profiles' real rates, weighted by their simulated hands (real). Profiles with few real hands have noisy real rates (and the model sees them shrunk to the population).

```
          seated player-hands   players  VPIP sim  VPIP real  PFR sim  PFR real  limp sim  limp real  3-bet sim  3-bet real  fold to 3-bet sim  fold to 3-bet real  c-bet sim  c-bet real  AF sim  AF real
0%-15%               530.0000   27.0000    0.1528     0.1370   0.0906    0.0909    0.0456     0.0363     0.0237      0.0372             0.7500              0.5817     0.6667      0.6393  3.7143   3.2268
15%-20%            13635.0000  420.0000    0.1873     0.1823   0.1404    0.1377    0.0223     0.0200     0.0528      0.0511             0.6154              0.5299     0.6047      0.6174  2.7694   2.8942
20%-25%            44566.0000 1641.0000    0.2188     0.2257   0.1612    0.1695    0.0277     0.0287     0.0570      0.0622             0.5708              0.5464     0.6273      0.6364  2.6288   2.8637
25%-35%            44410.0000 1777.0000    0.2858     0.2866   0.1738    0.1832    0.0836     0.0757     0.0623      0.0655             0.4833              0.4768     0.6547      0.6536  2.3222   2.7431
35%-50%            27015.0000 1382.0000    0.4099     0.4152   0.1624    0.1689    0.2380     0.2352     0.0533      0.0524             0.3196              0.3218     0.6291      0.6283  2.1029   2.2991
50%-101%           15438.0000  969.0000    0.5556     0.6038   0.1780    0.1828    0.3816     0.4230     0.0546      0.0597             0.2759              0.2071     0.6564      0.6768  1.8913   2.3703
```

## Win rate by position (simulation; zero-sum, no rake)

```
          hands   bb/100     se
position                       
SB        30000 -24.7869 5.7528
BB        30000 -36.7067 5.9332
HJ        30000  13.3280 5.4916
CO        30000  18.7516 5.7280
BTN       30000  29.4139 6.1922
```
