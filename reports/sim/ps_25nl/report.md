# Simulation: PS 25NLH, 6 model players per table

Players: 7,086 real-player profiles from data/processed/profiles_v1/PS_25NLH_6max (real stats as their starting history, real session lengths).

Stacks: each profile's own real starting stacks, drawn every hand. Stack bb p5/p25/p50/p75/p95: sim 24/68/100/121/206, real 25/68/100/120/203.

30,000 hands on 128 tables (295,867 decisions, 21 min), seed 0. Metrics on 30,000 hands (first 0 per table left out). Real: 12,394 hands with 6 players dealt from 60 sampled decisions_v2 files. Raises the table could not play (made calls): 0. Built by scripts/simulate.py.

Stats are pooled over player-hands (made / opportunities), as the population values in training.

## Largest relative gaps

```
                                             sim   real  sim - real  ratio
actions flop, facing a bet: bet/raise     0.0981 0.1098     -0.0117 0.8932
sizing: allin_rate                        0.0494 0.0451      0.0043 1.0959
flow: all-in share of bets/raises         0.0494 0.0451      0.0043 1.0959
stats: limp                               0.1664 0.1529      0.0135 1.0883
actions preflop, facing a bet: check/call 0.1928 0.1797      0.0131 1.0729
actions river, facing a bet: bet/raise    0.1046 0.0977      0.0069 1.0710
flow: saw flop (per player-hand)          0.2660 0.2537      0.0123 1.0486
stats: vpip                               0.2893 0.2774      0.0119 1.0429
stats: fold_to_3bet                       0.3806 0.3968     -0.0162 0.9592
actions flop, facing a bet: fold          0.5681 0.5464      0.0218 1.0398
```

## All metrics

```
                                             sim   real  sim - real  ratio
stats: vpip                               0.2893 0.2774      0.0119 1.0429
stats: pfr                                0.1258 0.1256      0.0002 1.0016
stats: threebet                           0.0402 0.0405     -0.0003 0.9922
stats: limp                               0.1664 0.1529      0.0135 1.0883
stats: fold_to_3bet                       0.3806 0.3968     -0.0162 0.9592
stats: cbet                               0.6672 0.6677     -0.0005 0.9993
stats: af                                 2.0473 2.0628     -0.0155 0.9925
sizing: open_mult                         3.6662 3.6381      0.0282 1.0077
sizing: open_min_rate                     0.1081 0.1064      0.0018 1.0165
sizing: reraise_mult                      3.1246 3.1531     -0.0285 0.9910
sizing: bet_frac                          0.6056 0.6028      0.0027 1.0045
sizing: postflop_raise_mult               3.1038 3.1972     -0.0933 0.9708
sizing: allin_rate                        0.0494 0.0451      0.0043 1.0959
flow: decisions per hand                  9.8622 9.7196      0.1426 1.0147
flow: hands reaching the flop             0.6358 0.6163      0.0195 1.0316
flow: hands reaching showdown             0.2207 0.2170      0.0037 1.0171
flow: saw flop (per player-hand)          0.2660 0.2537      0.0123 1.0486
flow: WTSD (showdown | saw flop)          0.2948 0.3041     -0.0093 0.9693
flow: all-in share of bets/raises         0.0494 0.0451      0.0043 1.0959
actions flop, facing a bet: bet/raise     0.0981 0.1098     -0.0117 0.8932
actions flop, facing a bet: check/call    0.3338 0.3438     -0.0100 0.9708
actions flop, facing a bet: fold          0.5681 0.5464      0.0218 1.0398
actions flop, not facing: bet/raise       0.3615 0.3594      0.0021 1.0059
actions flop, not facing: check/call      0.6385 0.6396     -0.0011 0.9983
actions flop, not facing: fold            0.0000 0.0010     -0.0010 0.0000
actions preflop, facing a bet: bet/raise  0.1211 0.1207      0.0004 1.0034
actions preflop, facing a bet: check/call 0.1928 0.1797      0.0131 1.0729
actions preflop, facing a bet: fold       0.6861 0.6996     -0.0135 0.9807
actions preflop, not facing: bet/raise    0.1279 0.1298     -0.0019 0.9852
actions preflop, not facing: check/call   0.8721 0.8694      0.0027 1.0031
actions preflop, not facing: fold         0.0000 0.0008     -0.0008 0.0000
actions river, facing a bet: bet/raise    0.1046 0.0977      0.0069 1.0710
actions river, facing a bet: check/call   0.3721 0.3646      0.0075 1.0205
actions river, facing a bet: fold         0.5233 0.5377     -0.0144 0.9732
actions river, not facing: bet/raise      0.3826 0.3742      0.0083 1.0223
actions river, not facing: check/call     0.6174 0.6236     -0.0062 0.9901
actions river, not facing: fold           0.0000 0.0022     -0.0022 0.0000
actions turn, facing a bet: bet/raise     0.1036 0.1002      0.0033 1.0334
actions turn, facing a bet: check/call    0.4461 0.4515     -0.0053 0.9882
actions turn, facing a bet: fold          0.4503 0.4483      0.0020 1.0045
actions turn, not facing: bet/raise       0.3750 0.3612      0.0138 1.0383
actions turn, not facing: check/call      0.6250 0.6383     -0.0134 0.9791
actions turn, not facing: fold            0.0000 0.0005     -0.0005 0.0000
```

## Per-player spread (players with >= 200 hands)

Real players differ from each other; the model players are one model whose only individual input is their own history.

```
           players    p10    p50    p90
sim VPIP   10.0000 0.1560 0.2468 0.3152
sim PFR    10.0000 0.0647 0.1052 0.1784
sim AF     10.0000 1.4545 1.8957 2.8494
real VPIP   6.0000 0.1227 0.1368 0.1653
real PFR    6.0000 0.0745 0.0939 0.1264
real AF     6.0000 1.8571 3.8889 5.4583
```

## Do players play to their profile?

Seated profiles grouped by their real VPIP (all their hands in the data). Per group: each stat pooled over the group's simulated hands (sim) vs the same profiles' real rates, weighted by their simulated hands (real). Profiles with few real hands have noisy real rates (and the model sees them shrunk to the population).

```
          seated player-hands   players  VPIP sim  VPIP real  PFR sim  PFR real  limp sim  limp real  3-bet sim  3-bet real  fold to 3-bet sim  fold to 3-bet real  c-bet sim  c-bet real  AF sim  AF real
0%-15%             13040.0000  486.0000    0.1551     0.1320   0.0995    0.0943    0.0511     0.0279     0.0362      0.0333             0.5156              0.4623     0.7008      0.6500  2.5194   2.8387
15%-20%            45460.0000 1587.0000    0.1870     0.1775   0.1242    0.1280    0.0479     0.0340     0.0393      0.0413             0.4802              0.5070     0.6548      0.6654  2.4644   2.9584
20%-25%            33267.0000 1114.0000    0.2240     0.2216   0.1347    0.1473    0.0781     0.0583     0.0427      0.0457             0.4741              0.4780     0.6723      0.6529  2.4731   2.7444
25%-35%            38663.0000 1456.0000    0.3098     0.2965   0.1260    0.1366    0.1895     0.1598     0.0368      0.0425             0.3687              0.3421     0.6584      0.6609  2.0221   2.4673
35%-50%            30152.0000 1456.0000    0.4090     0.4169   0.1231    0.1306    0.3122     0.3092     0.0406      0.0416             0.2176              0.2327     0.6723      0.6740  1.9059   2.3425
50%-101%           16623.0000  984.0000    0.5399     0.6172   0.1373    0.1625    0.4406     0.4844     0.0469      0.0587             0.1992              0.1319     0.6794      0.6953  1.7459   2.2539
```

## Win rate by position (simulation; zero-sum, no rake)

```
          hands   bb/100     se
position                       
SB        30000 -15.8385 5.5108
BB        30000 -31.0896 5.9598
UTG       30000   3.7769 5.1837
HJ        30000   1.4096 5.3084
CO        30000  16.6495 5.6068
BTN       30000  25.0922 5.7170
```
