# Simulation: PS 25NLH, 6 model players per table

Players: 7,237 real-player profiles from data/processed/profiles_v1/PS_25NLH_6max (real stats as their starting history, real session lengths).

Stacks: each profile's own real starting stacks, drawn every hand. Stack bb p5/p25/p50/p75/p95: sim 25/69/100/120/202, real 25/68/100/120/203.

30,000 hands on 128 tables (286,358 decisions, 17 min), seed 0. Metrics on 30,000 hands (first 0 per table left out). Real: 12,394 hands with 6 players dealt from 60 sampled decisions_v2 files. Raises the table could not play (made calls): 0. Built by scripts/simulate.py.

Stats are pooled over player-hands (made / opportunities), as the population values in training.

## Largest relative gaps

```
                                             sim   real  sim - real  ratio
sizing: allin_rate                        0.0527 0.0451      0.0076 1.1691
flow: all-in share of bets/raises         0.0527 0.0451      0.0076 1.1691
sizing: open_min_rate                     0.0952 0.1064     -0.0112 0.8946
stats: limp                               0.1505 0.1598     -0.0093 0.9417
actions flop, facing a bet: bet/raise     0.1037 0.1098     -0.0061 0.9445
flow: hands reaching showdown             0.2053 0.2170     -0.0116 0.9464
sizing: postflop_raise_mult               3.0338 3.1972     -0.1634 0.9489
actions preflop, facing a bet: check/call 0.1764 0.1830     -0.0067 0.9636
actions preflop, not facing: bet/raise    0.1303 0.1257      0.0046 1.0363
flow: hands reaching the flop             0.5960 0.6163     -0.0203 0.9671
```

## All metrics

```
                                             sim   real  sim - real  ratio
stats: vpip                               0.2775 0.2811     -0.0037 0.9870
stats: pfr                                0.1281 0.1256      0.0025 1.0200
stats: threebet                           0.0398 0.0405     -0.0007 0.9837
stats: limp                               0.1505 0.1598     -0.0093 0.9417
stats: fold_to_3bet                       0.3922 0.3968     -0.0046 0.9884
stats: cbet                               0.6771 0.6677      0.0094 1.0140
stats: af                                 2.0923 2.0628      0.0295 1.0143
sizing: open_mult                         3.6749 3.6381      0.0368 1.0101
sizing: open_min_rate                     0.0952 0.1064     -0.0112 0.8946
sizing: reraise_mult                      3.1090 3.1531     -0.0441 0.9860
sizing: bet_frac                          0.6186 0.6033      0.0153 1.0253
sizing: postflop_raise_mult               3.0338 3.1972     -0.1634 0.9489
sizing: allin_rate                        0.0527 0.0451      0.0076 1.1691
flow: decisions per hand                  9.5453 9.7196     -0.1744 0.9821
flow: hands reaching the flop             0.5960 0.6163     -0.0203 0.9671
flow: hands reaching showdown             0.2053 0.2170     -0.0116 0.9464
flow: saw flop (per player-hand)          0.2461 0.2537     -0.0076 0.9701
flow: WTSD (showdown | saw flop)          0.2978 0.3041     -0.0063 0.9793
flow: all-in share of bets/raises         0.0527 0.0451      0.0076 1.1691
actions flop, facing a bet: bet/raise     0.1037 0.1098     -0.0061 0.9445
actions flop, facing a bet: check/call    0.3399 0.3438     -0.0039 0.9886
actions flop, facing a bet: fold          0.5564 0.5464      0.0100 1.0183
actions flop, not facing: bet/raise       0.3665 0.3594      0.0071 1.0198
actions flop, not facing: check/call      0.6335 0.6396     -0.0061 0.9905
actions flop, not facing: fold            0.0000 0.0010     -0.0010 0.0000
actions preflop, facing a bet: bet/raise  0.1236 0.1209      0.0026 1.0217
actions preflop, facing a bet: check/call 0.1764 0.1830     -0.0067 0.9636
actions preflop, facing a bet: fold       0.7001 0.6960      0.0040 1.0058
actions preflop, not facing: bet/raise    0.1303 0.1257      0.0046 1.0363
actions preflop, not facing: check/call   0.8697 0.8734     -0.0037 0.9958
actions preflop, not facing: fold         0.0000 0.0009     -0.0009 0.0000
actions river, facing a bet: bet/raise    0.0969 0.0977     -0.0007 0.9927
actions river, facing a bet: check/call   0.3637 0.3646     -0.0009 0.9976
actions river, facing a bet: fold         0.5393 0.5377      0.0016 1.0030
actions river, not facing: bet/raise      0.3786 0.3742      0.0043 1.0116
actions river, not facing: check/call     0.6214 0.6236     -0.0021 0.9966
actions river, not facing: fold           0.0000 0.0022     -0.0022 0.0000
actions turn, facing a bet: bet/raise     0.1009 0.1002      0.0007 1.0066
actions turn, facing a bet: check/call    0.4383 0.4515     -0.0132 0.9708
actions turn, facing a bet: fold          0.4609 0.4483      0.0125 1.0279
actions turn, not facing: bet/raise       0.3669 0.3612      0.0058 1.0159
actions turn, not facing: check/call      0.6331 0.6383     -0.0053 0.9917
actions turn, not facing: fold            0.0000 0.0005     -0.0005 0.0000
```

## Per-player spread (players with >= 200 hands)

Real players differ from each other; the model players are one model whose only individual input is their own history.

```
           players    p10    p50    p90
sim VPIP    5.0000 0.1200 0.1422 0.2697
sim PFR     5.0000 0.0604 0.1063 0.1212
sim AF      5.0000 1.6185 2.3333 5.9429
real VPIP   6.0000 0.1227 0.1368 0.1653
real PFR    6.0000 0.0745 0.0939 0.1264
real AF     6.0000 1.8571 3.8889 5.4583
```

## Do players play to their profile?

Seated profiles grouped by their real VPIP (all their hands in the data). Per group: each stat pooled over the group's simulated hands (sim) vs the same profiles' real rates, weighted by their simulated hands (real). Profiles with few real hands have noisy real rates (and the model sees them shrunk to the population).

```
          seated player-hands   players  VPIP sim  VPIP real  PFR sim  PFR real  limp sim  limp real  3-bet sim  3-bet real  fold to 3-bet sim  fold to 3-bet real  c-bet sim  c-bet real  AF sim  AF real
0%-15%             11714.0000  525.0000    0.1312     0.1314   0.0918    0.0933    0.0299     0.0282     0.0358      0.0335             0.4019              0.4709     0.6357      0.6538  2.7660   2.7587
15%-20%            48449.0000 1886.0000    0.1738     0.1773   0.1226    0.1271    0.0360     0.0352     0.0357      0.0408             0.5174              0.5211     0.6683      0.6698  2.6853   3.0091
20%-25%            33385.0000 1382.0000    0.2210     0.2223   0.1405    0.1455    0.0650     0.0623     0.0418      0.0452             0.4903              0.4700     0.6860      0.6680  2.3817   2.7945
25%-35%            34409.0000 1387.0000    0.2847     0.2940   0.1298    0.1368    0.1540     0.1584     0.0342      0.0427             0.3593              0.3427     0.6713      0.6638  1.9594   2.4847
35%-50%            31995.0000 1340.0000    0.3984     0.4202   0.1266    0.1310    0.2980     0.3185     0.0435      0.0411             0.2476              0.2366     0.6781      0.6848  2.0044   2.2874
50%-101%           16906.0000  707.0000    0.5441     0.6096   0.1441    0.1474    0.4424     0.5059     0.0519      0.0532             0.1863              0.1350     0.7037      0.6697  1.8208   2.1012
```

## Win rate by position (simulation; zero-sum, no rake)

```
          hands   bb/100     se
position                       
SB        30000 -19.4043 5.7063
BB        30000 -41.3521 5.5280
UTG       30000  12.8889 4.9223
HJ        30000  13.8421 4.9432
CO        30000  19.2261 5.3277
BTN       30000  14.7993 5.3869
```
