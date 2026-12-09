# Simulation: ABS 100NLH, 6 model players per table

Players: 8,637 real-player profiles from data/processed/profiles_v1/ABS_100NLH_6max (real stats as their starting history, real session lengths).

Stacks: each profile's own real starting stacks, drawn every hand. Stack bb p5/p25/p50/p75/p95: sim 35/79/121/199/307, real 34/78/121/199/309.

30,000 hands on 128 tables (297,821 decisions, 17 min), seed 0. Metrics on 30,000 hands (first 0 per table left out). Real: 17,161 hands with 6 players dealt from 60 sampled decisions_v2 files. Raises the table could not play (made calls): 0. Built by scripts/simulate.py.

Stats are pooled over player-hands (made / opportunities), as the population values in training.

## Largest relative gaps

```
                                             sim   real  sim - real  ratio
actions river, facing a bet: bet/raise    0.0742 0.0879     -0.0137 0.8444
sizing: allin_rate                        0.0370 0.0326      0.0044 1.1361
flow: all-in share of bets/raises         0.0370 0.0326      0.0044 1.1361
sizing: open_min_rate                     0.0871 0.0949     -0.0078 0.9180
stats: limp                               0.1677 0.1806     -0.0128 0.9289
actions preflop, not facing: bet/raise    0.1345 0.1260      0.0084 1.0669
sizing: postflop_raise_mult               3.3744 3.6141     -0.2396 0.9337
actions turn, facing a bet: bet/raise     0.0856 0.0900     -0.0045 0.9503
stats: threebet                           0.0420 0.0404      0.0016 1.0396
actions preflop, facing a bet: check/call 0.1982 0.2049     -0.0067 0.9672
```

## All metrics

```
                                             sim    real  sim - real  ratio
stats: vpip                               0.3006  0.3044     -0.0038 0.9875
stats: pfr                                0.1315  0.1277      0.0037 1.0293
stats: threebet                           0.0420  0.0404      0.0016 1.0396
stats: limp                               0.1677  0.1806     -0.0128 0.9289
stats: fold_to_3bet                       0.4590  0.4635     -0.0045 0.9904
stats: cbet                               0.6400  0.6404     -0.0004 0.9993
stats: af                                 2.1858  2.1819      0.0039 1.0018
sizing: open_mult                         3.5740  3.6257     -0.0517 0.9857
sizing: open_min_rate                     0.0871  0.0949     -0.0078 0.9180
sizing: reraise_mult                      3.3761  3.4602     -0.0841 0.9757
sizing: bet_frac                          0.6670  0.6486      0.0183 1.0283
sizing: postflop_raise_mult               3.3744  3.6141     -0.2396 0.9337
sizing: allin_rate                        0.0370  0.0326      0.0044 1.1361
flow: decisions per hand                  9.9274 10.0442     -0.1168 0.9884
flow: hands reaching the flop             0.6402  0.6550     -0.0148 0.9774
flow: hands reaching showdown             0.2010  0.2072     -0.0062 0.9701
flow: saw flop (per player-hand)          0.2707  0.2775     -0.0068 0.9756
flow: WTSD (showdown | saw flop)          0.2651  0.2670     -0.0019 0.9929
flow: all-in share of bets/raises         0.0370  0.0326      0.0044 1.1361
actions flop, facing a bet: bet/raise     0.0948  0.0976     -0.0027 0.9720
actions flop, facing a bet: check/call    0.3134  0.3180     -0.0047 0.9854
actions flop, facing a bet: fold          0.5918  0.5844      0.0074 1.0126
actions flop, not facing: bet/raise       0.3476  0.3475      0.0001 1.0003
actions flop, not facing: check/call      0.6524  0.6513      0.0011 1.0017
actions flop, not facing: fold            0.0000  0.0012     -0.0012 0.0000
actions preflop, facing a bet: bet/raise  0.1259  0.1225      0.0034 1.0277
actions preflop, facing a bet: check/call 0.1982  0.2049     -0.0067 0.9672
actions preflop, facing a bet: fold       0.6759  0.6726      0.0033 1.0049
actions preflop, not facing: bet/raise    0.1345  0.1260      0.0084 1.0669
actions preflop, not facing: check/call   0.8655  0.8705     -0.0050 0.9943
actions preflop, not facing: fold         0.0000  0.0035     -0.0035 0.0000
actions river, facing a bet: bet/raise    0.0742  0.0879     -0.0137 0.8444
actions river, facing a bet: check/call   0.3383  0.3376      0.0007 1.0022
actions river, facing a bet: fold         0.5875  0.5745      0.0129 1.0225
actions river, not facing: bet/raise      0.3474  0.3524     -0.0050 0.9858
actions river, not facing: check/call     0.6526  0.6456      0.0070 1.0108
actions river, not facing: fold           0.0000  0.0020     -0.0020 0.0000
actions turn, facing a bet: bet/raise     0.0856  0.0900     -0.0045 0.9503
actions turn, facing a bet: check/call    0.3968  0.3898      0.0069 1.0178
actions turn, facing a bet: fold          0.5177  0.5201     -0.0025 0.9952
actions turn, not facing: bet/raise       0.3645  0.3595      0.0050 1.0140
actions turn, not facing: check/call      0.6355  0.6401     -0.0045 0.9929
actions turn, not facing: fold            0.0000  0.0005     -0.0005 0.0000
```

## Per-player spread (players with >= 200 hands)

Real players differ from each other; the model players are one model whose only individual input is their own history.

```
           players    p10    p50    p90
sim VPIP    3.0000 0.1930 0.2603 0.3797
sim PFR     3.0000 0.1066 0.1142 0.1447
sim AF      3.0000 1.9200 3.6000 5.3200
real VPIP  87.0000 0.1727 0.2168 0.2882
real PFR   87.0000 0.0906 0.1522 0.1985
real AF    87.0000 1.7636 3.2000 5.5286
```

## Do players play to their profile?

Seated profiles grouped by their real VPIP (all their hands in the data). Per group: each stat pooled over the group's simulated hands (sim) vs the same profiles' real rates, weighted by their simulated hands (real). Profiles with few real hands have noisy real rates (and the model sees them shrunk to the population).

```
          seated player-hands   players  VPIP sim  VPIP real  PFR sim  PFR real  limp sim  limp real  3-bet sim  3-bet real  fold to 3-bet sim  fold to 3-bet real  c-bet sim  c-bet real  AF sim  AF real
0%-15%              2138.0000  116.0000    0.1679     0.1335   0.0903    0.0740    0.0771     0.0559     0.0259      0.0245             0.3333              0.4918     0.6338      0.6682  2.6094   3.1236
15%-20%            24318.0000 1240.0000    0.1839     0.1842   0.1323    0.1343    0.0330     0.0340     0.0436      0.0439             0.6294              0.6001     0.6380      0.6648  3.2324   3.6031
20%-25%            44549.0000 2086.0000    0.2128     0.2213   0.1375    0.1473    0.0571     0.0592     0.0455      0.0498             0.5867              0.5420     0.6354      0.6503  2.6404   3.1367
25%-35%            47411.0000 2297.0000    0.2821     0.2942   0.1238    0.1331    0.1600     0.1659     0.0375      0.0435             0.4499              0.4363     0.6359      0.6391  2.2030   2.7104
35%-50%            38045.0000 1885.0000    0.3877     0.4174   0.1255    0.1348    0.2783     0.3011     0.0380      0.0394             0.3473              0.2840     0.6491      0.6370  1.9866   2.3794
50%-101%           20899.0000 1005.0000    0.5208     0.5984   0.1503    0.1735    0.3844     0.4422     0.0516      0.0576             0.2207              0.2320     0.6439      0.6648  1.9399   2.2670
```

## Win rate by position (simulation; zero-sum, no rake)

```
          hands   bb/100     se
position                       
SB        30000 -25.1022 6.2310
BB        30000 -26.7967 6.4141
UTG       30000   7.9245 5.4296
HJ        30000  15.5208 5.7679
CO        30000   8.3753 6.0545
BTN       30000  20.0783 6.2663
```
