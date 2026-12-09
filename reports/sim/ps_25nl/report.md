# Simulation: PS 25NLH, 6 model players per table

Players: 7,082 real-player profiles from data/processed/profiles_v1/PS_25NLH_6max (real stats as their starting history, real session lengths).

Stacks: each profile's own real starting stacks, drawn every hand. Stack bb p5/p25/p50/p75/p95: sim 24/69/100/121/207, real 25/68/100/120/203.

30,000 hands on 128 tables (291,179 decisions, 14 min), seed 0. Metrics on 30,000 hands (first 0 per table left out). Real: 12,394 hands with 6 players dealt from 60 sampled decisions_v2 files. Raises the table could not play (made calls): 0. Built by scripts/simulate.py.

Stats are pooled over player-hands (made / opportunities), as the population values in training.

## Largest relative gaps

```
                                          sim   real  sim - real  ratio
sizing: allin_rate                     0.0500 0.0451      0.0049 1.1087
flow: all-in share of bets/raises      0.0500 0.0451      0.0049 1.1087
actions flop, facing a bet: bet/raise  0.1016 0.1098     -0.0082 0.9254
sizing: postflop_raise_mult            3.0321 3.1972     -0.1651 0.9484
actions turn, facing a bet: bet/raise  0.0954 0.1002     -0.0048 0.9518
actions turn, not facing: bet/raise    0.3754 0.3612      0.0142 1.0393
actions river, facing a bet: bet/raise 0.1011 0.0977      0.0034 1.0353
actions flop, facing a bet: fold       0.5652 0.5464      0.0188 1.0344
flow: WTSD (showdown | saw flop)       0.2937 0.3041     -0.0104 0.9657
actions flop, facing a bet: check/call 0.3332 0.3438     -0.0106 0.9692
```

## All metrics

```
                                             sim   real  sim - real  ratio
stats: vpip                               0.2824 0.2811      0.0012 1.0044
stats: pfr                                0.1256 0.1256      0.0000 1.0003
stats: threebet                           0.0404 0.0405     -0.0001 0.9977
stats: limp                               0.1595 0.1598     -0.0003 0.9984
stats: fold_to_3bet                       0.3901 0.3968     -0.0067 0.9831
stats: cbet                               0.6709 0.6677      0.0032 1.0047
stats: af                                 2.0749 2.0628      0.0121 1.0059
sizing: open_mult                         3.6455 3.6381      0.0075 1.0021
sizing: open_min_rate                     0.1079 0.1064      0.0015 1.0144
sizing: reraise_mult                      3.1409 3.1531     -0.0122 0.9961
sizing: bet_frac                          0.6096 0.6033      0.0063 1.0104
sizing: postflop_raise_mult               3.0321 3.1972     -0.1651 0.9484
sizing: allin_rate                        0.0500 0.0451      0.0049 1.1087
flow: decisions per hand                  9.7060 9.7196     -0.0137 0.9986
flow: hands reaching the flop             0.6175 0.6163      0.0012 1.0019
flow: hands reaching showdown             0.2125 0.2170     -0.0045 0.9793
flow: saw flop (per player-hand)          0.2566 0.2537      0.0029 1.0116
flow: WTSD (showdown | saw flop)          0.2937 0.3041     -0.0104 0.9657
flow: all-in share of bets/raises         0.0500 0.0451      0.0049 1.1087
actions flop, facing a bet: bet/raise     0.1016 0.1098     -0.0082 0.9254
actions flop, facing a bet: check/call    0.3332 0.3438     -0.0106 0.9692
actions flop, facing a bet: fold          0.5652 0.5464      0.0188 1.0344
actions flop, not facing: bet/raise       0.3609 0.3594      0.0015 1.0042
actions flop, not facing: check/call      0.6391 0.6396     -0.0005 0.9992
actions flop, not facing: fold            0.0000 0.0010     -0.0010 0.0000
actions preflop, facing a bet: bet/raise  0.1213 0.1209      0.0003 1.0027
actions preflop, facing a bet: check/call 0.1849 0.1830      0.0019 1.0102
actions preflop, facing a bet: fold       0.6938 0.6960     -0.0022 0.9968
actions preflop, not facing: bet/raise    0.1233 0.1257     -0.0024 0.9807
actions preflop, not facing: check/call   0.8767 0.8734      0.0033 1.0038
actions preflop, not facing: fold         0.0000 0.0009     -0.0009 0.0000
actions river, facing a bet: bet/raise    0.1011 0.0977      0.0034 1.0353
actions river, facing a bet: check/call   0.3704 0.3646      0.0057 1.0158
actions river, facing a bet: fold         0.5285 0.5377     -0.0092 0.9829
actions river, not facing: bet/raise      0.3835 0.3742      0.0093 1.0247
actions river, not facing: check/call     0.6165 0.6236     -0.0071 0.9887
actions river, not facing: fold           0.0000 0.0022     -0.0022 0.0000
actions turn, facing a bet: bet/raise     0.0954 0.1002     -0.0048 0.9518
actions turn, facing a bet: check/call    0.4439 0.4515     -0.0076 0.9832
actions turn, facing a bet: fold          0.4607 0.4483      0.0124 1.0277
actions turn, not facing: bet/raise       0.3754 0.3612      0.0142 1.0393
actions turn, not facing: check/call      0.6246 0.6383     -0.0137 0.9785
actions turn, not facing: fold            0.0000 0.0005     -0.0005 0.0000
```

## Per-player spread (players with >= 200 hands)

Real players differ from each other; the model players are one model whose only individual input is their own history.

```
           players    p10    p50    p90
sim VPIP   10.0000 0.1763 0.2232 0.3694
sim PFR    10.0000 0.0636 0.1380 0.1636
sim AF     10.0000 0.8937 1.7811 3.4000
real VPIP   6.0000 0.1227 0.1368 0.1653
real PFR    6.0000 0.0745 0.0939 0.1264
real AF     6.0000 1.8571 3.8889 5.4583
```

## Do players play to their profile?

Seated profiles grouped by their real VPIP (all their hands in the data). Per group: each stat pooled over the group's simulated hands (sim) vs the same profiles' real rates, weighted by their simulated hands (real). Profiles with few real hands have noisy real rates (and the model sees them shrunk to the population).

```
          seated player-hands   players  VPIP sim  VPIP real  PFR sim  PFR real  limp sim  limp real  3-bet sim  3-bet real  fold to 3-bet sim  fold to 3-bet real  c-bet sim  c-bet real  AF sim  AF real
0%-15%             12227.0000  454.0000    0.1545     0.1311   0.0943    0.0936    0.0564     0.0276     0.0317      0.0333             0.4153              0.4652     0.6062      0.6473  2.2463   2.7973
15%-20%            45452.0000 1571.0000    0.1838     0.1775   0.1234    0.1281    0.0442     0.0342     0.0406      0.0414             0.5102              0.5088     0.6625      0.6681  2.4322   2.9747
20%-25%            33676.0000 1123.0000    0.2227     0.2222   0.1358    0.1480    0.0741     0.0589     0.0412      0.0455             0.5033              0.4766     0.6709      0.6492  2.2844   2.7516
25%-35%            37662.0000 1403.0000    0.2951     0.2972   0.1265    0.1367    0.1713     0.1627     0.0349      0.0427             0.3686              0.3426     0.6715      0.6592  2.0512   2.4394
35%-50%            29823.0000 1432.0000    0.3958     0.4176   0.1243    0.1293    0.3011     0.3186     0.0420      0.0413             0.2517              0.2348     0.6818      0.6666  1.9881   2.3257
50%-101%           18131.0000 1093.0000    0.5137     0.6178   0.1341    0.1575    0.4198     0.5040     0.0512      0.0574             0.1680              0.1374     0.6957      0.6875  1.8748   2.2791
```

## Win rate by position (simulation; zero-sum, no rake)

```
          hands   bb/100     se
position                       
SB        30000 -16.3729 5.4442
BB        30000 -34.7918 5.7779
UTG       30000   8.2560 4.8015
HJ        30000   6.3578 5.1975
CO        30000  11.3506 5.3219
BTN       30000  25.2002 5.6700
```
