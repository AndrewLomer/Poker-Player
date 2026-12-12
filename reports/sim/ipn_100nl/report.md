# Simulation: IPN 100NLH, 6 model players per table

Players: 6,432 real-player profiles from data/processed/profiles_v1/IPN_100NLH_6max (real stats as their starting history, real session lengths).

Stacks: 100 bb for everyone every hand (real stacks vary).

30,000 hands on 128 tables (257,787 decisions, 10 min), seed 0. Metrics on 30,000 hands (first 0 per table left out). Real: 171,515 hands with 6 players dealt from 600 sampled decisions_v2 files. Raises the table could not play (made calls): 0. Built by scripts/simulate.py.

Stats are pooled over player-hands (made / opportunities), as the population values in training.

## Largest relative gaps

```
                                          sim   real  sim - real  ratio
sizing: allin_rate                     0.0430 0.0268      0.0162 1.6062
flow: all-in share of bets/raises      0.0430 0.0268      0.0162 1.6062
flow: WTSD (showdown | saw flop)       0.2686 0.3036     -0.0350 0.8847
flow: hands reaching showdown          0.1399 0.1577     -0.0178 0.8871
actions turn, facing a bet: bet/raise  0.0913 0.0985     -0.0072 0.9265
sizing: reraise_mult                   3.6321 3.9173     -0.2852 0.9272
actions flop, facing a bet: bet/raise  0.1086 0.1150     -0.0065 0.9436
actions river, facing a bet: bet/raise 0.0813 0.0859     -0.0046 0.9460
stats: limp                            0.0912 0.0870      0.0042 1.0480
sizing: postflop_raise_mult            3.4236 3.5833     -0.1596 0.9555
```

## All metrics

```
                                             sim   real  sim - real  ratio
stats: vpip                               0.2508 0.2468      0.0041 1.0164
stats: pfr                                0.1450 0.1439      0.0010 1.0072
stats: threebet                           0.0539 0.0544     -0.0004 0.9920
stats: limp                               0.0912 0.0870      0.0042 1.0480
stats: fold_to_3bet                       0.5273 0.5296     -0.0023 0.9957
stats: cbet                               0.6706 0.6745     -0.0039 0.9942
stats: af                                 2.3059 2.3152     -0.0093 0.9960
sizing: open_mult                         3.4463 3.4203      0.0259 1.0076
sizing: open_min_rate                     0.0796 0.0768      0.0028 1.0366
sizing: reraise_mult                      3.6321 3.9173     -0.2852 0.9272
sizing: bet_frac                          0.6889 0.6916     -0.0027 0.9962
sizing: postflop_raise_mult               3.4236 3.5833     -0.1596 0.9555
sizing: allin_rate                        0.0430 0.0268      0.0162 1.6062
flow: decisions per hand                  8.5929 8.4767      0.1162 1.0137
flow: hands reaching the flop             0.4671 0.4643      0.0028 1.0060
flow: hands reaching showdown             0.1399 0.1577     -0.0178 0.8871
flow: saw flop (per player-hand)          0.1841 0.1829      0.0012 1.0065
flow: WTSD (showdown | saw flop)          0.2686 0.3036     -0.0350 0.8847
flow: all-in share of bets/raises         0.0430 0.0268      0.0162 1.6062
actions flop, facing a bet: bet/raise     0.1086 0.1150     -0.0065 0.9436
actions flop, facing a bet: check/call    0.3340 0.3292      0.0048 1.0145
actions flop, facing a bet: fold          0.5575 0.5558      0.0017 1.0031
actions flop, not facing: bet/raise       0.3891 0.3873      0.0019 1.0049
actions flop, not facing: check/call      0.6109 0.6124     -0.0016 0.9974
actions flop, not facing: fold            0.0000 0.0003     -0.0003 0.0000
actions preflop, facing a bet: bet/raise  0.1407 0.1398      0.0009 1.0061
actions preflop, facing a bet: check/call 0.1251 0.1216      0.0035 1.0290
actions preflop, facing a bet: fold       0.7342 0.7386     -0.0044 0.9941
actions preflop, not facing: bet/raise    0.1570 0.1530      0.0040 1.0260
actions preflop, not facing: check/call   0.8430 0.8470     -0.0039 0.9953
actions preflop, not facing: fold         0.0000 0.0000     -0.0000 0.0000
actions river, facing a bet: bet/raise    0.0813 0.0859     -0.0046 0.9460
actions river, facing a bet: check/call   0.3636 0.3569      0.0066 1.0186
actions river, facing a bet: fold         0.5552 0.5572     -0.0020 0.9964
actions river, not facing: bet/raise      0.3766 0.3706      0.0060 1.0161
actions river, not facing: check/call     0.6234 0.6284     -0.0050 0.9921
actions river, not facing: fold           0.0000 0.0010     -0.0010 0.0000
actions turn, facing a bet: bet/raise     0.0913 0.0985     -0.0072 0.9265
actions turn, facing a bet: check/call    0.4041 0.4113     -0.0072 0.9826
actions turn, facing a bet: fold          0.5046 0.4902      0.0144 1.0294
actions turn, not facing: bet/raise       0.3814 0.3729      0.0086 1.0230
actions turn, not facing: check/call      0.6186 0.6270     -0.0084 0.9866
actions turn, not facing: fold            0.0000 0.0001     -0.0001 0.0000
```

## Per-player spread (players with >= 200 hands)

Real players differ from each other; the model players are one model whose only individual input is their own history.

```
           players    p10    p50    p90
sim VPIP    6.0000 0.1655 0.3599 0.7292
sim PFR     6.0000 0.0805 0.1345 0.3203
sim AF      6.0000 2.3951 2.8746 4.5357
real VPIP 833.0000 0.1564 0.2033 0.3286
real PFR  833.0000 0.0940 0.1461 0.1955
real AF   829.0000 1.5774 2.7778 5.4429
```

## Do players play to their profile?

Seated profiles grouped by their real VPIP (all their hands in the data). Per group: each stat pooled over the group's simulated hands (sim) vs the same profiles' real rates, weighted by their simulated hands (real). Profiles with few real hands have noisy real rates (and the model sees them shrunk to the population).

```
          seated player-hands   players  VPIP sim  VPIP real  PFR sim  PFR real  limp sim  limp real  3-bet sim  3-bet real  fold to 3-bet sim  fold to 3-bet real  c-bet sim  c-bet real  AF sim  AF real
0%-15%              5548.0000  199.0000    0.1208     0.1226   0.0840    0.0897    0.0259     0.0268     0.0433      0.0439             0.5862              0.4679     0.6531      0.6774  2.3040   3.3957
15%-20%            49860.0000 1865.0000    0.1737     0.1827   0.1355    0.1440    0.0214     0.0210     0.0561      0.0569             0.5892              0.5964     0.6659      0.6705  2.8676   3.3524
20%-25%            57960.0000 2132.0000    0.2043     0.2209   0.1522    0.1684    0.0296     0.0308     0.0574      0.0673             0.5918              0.5724     0.6866      0.6837  2.7004   3.2044
25%-35%            31394.0000 1135.0000    0.2771     0.2911   0.1465    0.1638    0.1113     0.1069     0.0466      0.0542             0.4534              0.4539     0.6482      0.6484  2.2191   2.6459
35%-50%            18851.0000  692.0000    0.3939     0.4156   0.1439    0.1558    0.2556     0.2584     0.0458      0.0535             0.4282              0.3312     0.6637      0.6585  1.9920   2.4149
50%-101%           12341.0000  404.0000    0.5536     0.6139   0.1743    0.1856    0.3888     0.4317     0.0649      0.0648             0.3540              0.2628     0.6827      0.6878  1.9749   2.2889
```

## Win rate by position (simulation; zero-sum, no rake)

```
          hands   bb/100     se
position                       
SB        30000 -39.5591 8.0483
BB        30000 -44.2666 8.0622
UTG       30000  -1.2579 6.8615
HJ        30000  17.4914 7.2030
CO        30000  17.5625 7.5079
BTN       30000  50.0297 7.9240
```
