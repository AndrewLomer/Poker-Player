# Simulation: PS 25NLH, 6 model players per table

Players: 7,203 real-player profiles from data/processed/profiles_v1/PS_25NLH_6max (real stats as their starting history, real session lengths).

Stacks: each profile's own real starting stacks, drawn every hand. Stack bb p5/p25/p50/p75/p95: sim 25/68/100/120/203, real 25/68/100/120/203.

30,000 hands on 128 tables (296,325 decisions, 14 min), seed 0. Metrics on 30,000 hands (first 0 per table left out). Real: 124,563 hands with 6 players dealt from 600 sampled decisions_v2 files. Raises the table could not play (made calls): 0. Built by scripts/simulate.py.

Stats are pooled over player-hands (made / opportunities), as the population values in training.

## Largest relative gaps

```
                                             sim   real  sim - real  ratio
stats: limp                               0.1685 0.1526      0.0159 1.1041
flow: all-in share of bets/raises         0.0499 0.0456      0.0043 1.0954
sizing: allin_rate                        0.0499 0.0456      0.0043 1.0954
actions flop, facing a bet: bet/raise     0.0981 0.1082     -0.0101 0.9063
stats: fold_to_3bet                       0.3666 0.3951     -0.0285 0.9278
sizing: open_min_rate                     0.1115 0.1041      0.0074 1.0707
actions preflop, facing a bet: check/call 0.1926 0.1819      0.0107 1.0589
stats: threebet                           0.0396 0.0419     -0.0022 0.9463
sizing: postflop_raise_mult               3.0767 3.2238     -0.1471 0.9544
actions preflop, not facing: bet/raise    0.1197 0.1248     -0.0051 0.9595
```

## All metrics

```
                                             sim   real  sim - real  ratio
stats: vpip                               0.2886 0.2792      0.0094 1.0337
stats: pfr                                0.1249 0.1257     -0.0009 0.9930
stats: threebet                           0.0396 0.0419     -0.0022 0.9463
stats: limp                               0.1685 0.1526      0.0159 1.1041
stats: fold_to_3bet                       0.3666 0.3951     -0.0285 0.9278
stats: cbet                               0.6663 0.6615      0.0048 1.0072
stats: af                                 2.0379 2.0741     -0.0362 0.9825
sizing: open_mult                         3.6619 3.6259      0.0361 1.0099
sizing: open_min_rate                     0.1115 0.1041      0.0074 1.0707
sizing: reraise_mult                      3.0757 3.1553     -0.0796 0.9748
sizing: bet_frac                          0.5986 0.6032     -0.0045 0.9925
sizing: postflop_raise_mult               3.0767 3.2238     -0.1471 0.9544
sizing: allin_rate                        0.0499 0.0456      0.0043 1.0954
flow: decisions per hand                  9.8775 9.7438      0.1337 1.0137
flow: hands reaching the flop             0.6307 0.6199      0.0108 1.0174
flow: hands reaching showdown             0.2182 0.2179      0.0003 1.0014
flow: saw flop (per player-hand)          0.2653 0.2570      0.0084 1.0326
flow: WTSD (showdown | saw flop)          0.2917 0.3017     -0.0100 0.9669
flow: all-in share of bets/raises         0.0499 0.0456      0.0043 1.0954
actions flop, facing a bet: bet/raise     0.0981 0.1082     -0.0101 0.9063
actions flop, facing a bet: check/call    0.3371 0.3372     -0.0001 0.9996
actions flop, facing a bet: fold          0.5648 0.5545      0.0103 1.0185
actions flop, not facing: bet/raise       0.3553 0.3551      0.0002 1.0007
actions flop, not facing: check/call      0.6447 0.6441      0.0006 1.0009
actions flop, not facing: fold            0.0000 0.0008     -0.0008 0.0000
actions preflop, facing a bet: bet/raise  0.1207 0.1213     -0.0006 0.9951
actions preflop, facing a bet: check/call 0.1926 0.1819      0.0107 1.0589
actions preflop, facing a bet: fold       0.6867 0.6968     -0.0101 0.9855
actions preflop, not facing: bet/raise    0.1197 0.1248     -0.0051 0.9595
actions preflop, not facing: check/call   0.8803 0.8740      0.0063 1.0072
actions preflop, not facing: fold         0.0000 0.0012     -0.0012 0.0000
actions river, facing a bet: bet/raise    0.1024 0.1007      0.0017 1.0170
actions river, facing a bet: check/call   0.3677 0.3635      0.0042 1.0116
actions river, facing a bet: fold         0.5299 0.5359     -0.0059 0.9889
actions river, not facing: bet/raise      0.3856 0.3759      0.0096 1.0256
actions river, not facing: check/call     0.6144 0.6225     -0.0081 0.9870
actions river, not facing: fold           0.0000 0.0015     -0.0015 0.0000
actions turn, facing a bet: bet/raise     0.1013 0.1007      0.0006 1.0062
actions turn, facing a bet: check/call    0.4381 0.4431     -0.0049 0.9888
actions turn, facing a bet: fold          0.4606 0.4563      0.0043 1.0095
actions turn, not facing: bet/raise       0.3710 0.3599      0.0111 1.0308
actions turn, not facing: check/call      0.6290 0.6396     -0.0107 0.9833
actions turn, not facing: fold            0.0000 0.0004     -0.0004 0.0000
```

## Per-player spread (players with >= 200 hands)

Real players differ from each other; the model players are one model whose only individual input is their own history.

```
           players    p10    p50    p90
sim VPIP    7.0000 0.1472 0.2196 0.3630
sim PFR     7.0000 0.0370 0.1132 0.1653
sim AF      7.0000 1.3371 1.3704 2.0000
real VPIP 661.0000 0.1339 0.1902 0.2705
real PFR  661.0000 0.0748 0.1298 0.1807
real AF   660.0000 1.4000 2.6000 5.0000
```

## Do players play to their profile?

Seated profiles grouped by their real VPIP (all their hands in the data). Per group: each stat pooled over the group's simulated hands (sim) vs the same profiles' real rates, weighted by their simulated hands (real). Profiles with few real hands have noisy real rates (and the model sees them shrunk to the population).

```
          seated player-hands   players  VPIP sim  VPIP real  PFR sim  PFR real  limp sim  limp real  3-bet sim  3-bet real  fold to 3-bet sim  fold to 3-bet real  c-bet sim  c-bet real  AF sim  AF real
0%-15%             13756.0000  521.0000    0.1530     0.1324   0.0911    0.0923    0.0542     0.0300     0.0300      0.0323             0.4286              0.4554     0.6622      0.6502  2.3181   2.7680
15%-20%            46379.0000 1600.0000    0.1906     0.1769   0.1251    0.1277    0.0506     0.0336     0.0376      0.0412             0.4740              0.5201     0.6561      0.6676  2.4681   2.9808
20%-25%            34844.0000 1175.0000    0.2287     0.2220   0.1365    0.1451    0.0797     0.0616     0.0409      0.0452             0.4216              0.4796     0.6609      0.6596  2.1974   2.8389
25%-35%            34981.0000 1448.0000    0.3083     0.2962   0.1184    0.1281    0.2002     0.1718     0.0368      0.0380             0.3239              0.3294     0.6543      0.6634  1.9366   2.5042
35%-50%            31150.0000 1495.0000    0.4113     0.4191   0.1230    0.1347    0.3201     0.3066     0.0414      0.0422             0.2475              0.2542     0.6806      0.6636  1.9543   2.3170
50%-101%           16045.0000  958.0000    0.5369     0.6110   0.1458    0.1581    0.4324     0.4800     0.0512      0.0566             0.2298              0.1368     0.6959      0.6964  1.8516   2.2727
```

## Win rate by position (simulation; zero-sum, no rake)

```
          hands   bb/100     se
position                       
SB        30000 -17.1043 5.6088
BB        30000 -38.6966 5.8409
UTG       30000  11.1646 4.7417
HJ        30000   1.4222 5.0134
CO        30000  13.1457 5.5087
BTN       30000  30.0683 5.6782
```
