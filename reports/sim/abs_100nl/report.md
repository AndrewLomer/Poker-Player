# Simulation: ABS 100NLH, 6 model players per table

Players: 8,400 real-player profiles from data/processed/profiles_v1/ABS_100NLH_6max (real stats as their starting history, real session lengths).

Stacks: each profile's own real starting stacks, drawn every hand. Stack bb p5/p25/p50/p75/p95: sim 35/80/123/200/311, real 34/78/121/199/309.

30,000 hands on 128 tables (297,967 decisions, 15 min), seed 0. Metrics on 30,000 hands (first 0 per table left out). Real: 17,161 hands with 6 players dealt from 60 sampled decisions_v2 files. Raises the table could not play (made calls): 0. Built by scripts/simulate.py.

Stats are pooled over player-hands (made / opportunities), as the population values in training.

## Largest relative gaps

```
                                          sim   real  sim - real  ratio
sizing: allin_rate                     0.0362 0.0326      0.0036 1.1094
flow: all-in share of bets/raises      0.0362 0.0326      0.0036 1.1094
sizing: postflop_raise_mult            3.3449 3.6141     -0.2691 0.9255
actions preflop, not facing: bet/raise 0.1358 0.1265      0.0093 1.0738
actions turn, facing a bet: bet/raise  0.0949 0.0900      0.0049 1.0540
stats: fold_to_3bet                    0.4443 0.4635     -0.0192 0.9586
flow: hands reaching showdown          0.1990 0.2072     -0.0081 0.9608
flow: WTSD (showdown | saw flop)       0.2578 0.2670     -0.0092 0.9655
actions flop, facing a bet: bet/raise  0.0943 0.0976     -0.0033 0.9666
actions flop, facing a bet: check/call 0.3082 0.3180     -0.0099 0.9690
```

## All metrics

```
                                             sim    real  sim - real  ratio
stats: vpip                               0.3006  0.3003      0.0002 1.0008
stats: pfr                                0.1293  0.1277      0.0015 1.0120
stats: threebet                           0.0395  0.0404     -0.0010 0.9760
stats: limp                               0.1722  0.1730     -0.0008 0.9952
stats: fold_to_3bet                       0.4443  0.4635     -0.0192 0.9586
stats: cbet                               0.6406  0.6404      0.0001 1.0002
stats: af                                 2.2284  2.1819      0.0464 1.0213
sizing: open_mult                         3.5747  3.6257     -0.0511 0.9859
sizing: open_min_rate                     0.0933  0.0949     -0.0016 0.9829
sizing: reraise_mult                      3.3865  3.4602     -0.0737 0.9787
sizing: bet_frac                          0.6640  0.6481      0.0159 1.0245
sizing: postflop_raise_mult               3.3449  3.6141     -0.2691 0.9255
sizing: allin_rate                        0.0362  0.0326      0.0036 1.1094
flow: decisions per hand                  9.9322 10.0442     -0.1119 0.9889
flow: hands reaching the flop             0.6458  0.6550     -0.0092 0.9859
flow: hands reaching showdown             0.1990  0.2072     -0.0081 0.9608
flow: saw flop (per player-hand)          0.2729  0.2775     -0.0046 0.9835
flow: WTSD (showdown | saw flop)          0.2578  0.2670     -0.0092 0.9655
flow: all-in share of bets/raises         0.0362  0.0326      0.0036 1.1094
actions flop, facing a bet: bet/raise     0.0943  0.0976     -0.0033 0.9666
actions flop, facing a bet: check/call    0.3082  0.3180     -0.0099 0.9690
actions flop, facing a bet: fold          0.5975  0.5844      0.0131 1.0224
actions flop, not facing: bet/raise       0.3568  0.3475      0.0093 1.0269
actions flop, not facing: check/call      0.6432  0.6513     -0.0081 0.9875
actions flop, not facing: fold            0.0000  0.0012     -0.0012 0.0000
actions preflop, facing a bet: bet/raise  0.1239  0.1225      0.0014 1.0117
actions preflop, facing a bet: check/call 0.2001  0.2014     -0.0013 0.9938
actions preflop, facing a bet: fold       0.6760  0.6761     -0.0002 0.9997
actions preflop, not facing: bet/raise    0.1358  0.1265      0.0093 1.0738
actions preflop, not facing: check/call   0.8642  0.8697     -0.0055 0.9937
actions preflop, not facing: fold         0.0000  0.0038     -0.0038 0.0000
actions river, facing a bet: bet/raise    0.0896  0.0879      0.0017 1.0195
actions river, facing a bet: check/call   0.3443  0.3376      0.0068 1.0200
actions river, facing a bet: fold         0.5661  0.5745     -0.0085 0.9853
actions river, not facing: bet/raise      0.3606  0.3524      0.0082 1.0234
actions river, not facing: check/call     0.6394  0.6456     -0.0063 0.9903
actions river, not facing: fold           0.0000  0.0020     -0.0020 0.0000
actions turn, facing a bet: bet/raise     0.0949  0.0900      0.0049 1.0540
actions turn, facing a bet: check/call    0.3860  0.3898     -0.0038 0.9902
actions turn, facing a bet: fold          0.5191  0.5201     -0.0010 0.9980
actions turn, not facing: bet/raise       0.3663  0.3595      0.0068 1.0189
actions turn, not facing: check/call      0.6337  0.6401     -0.0063 0.9901
actions turn, not facing: fold            0.0000  0.0005     -0.0005 0.0000
```

## Per-player spread (players with >= 200 hands)

Real players differ from each other; the model players are one model whose only individual input is their own history.

```
           players    p10    p50    p90
sim VPIP    4.0000 0.1788 0.2948 0.4197
sim PFR     4.0000 0.0476 0.1048 0.1150
sim AF      4.0000 2.0125 2.2054 2.6690
real VPIP  87.0000 0.1727 0.2158 0.2882
real PFR   87.0000 0.0906 0.1522 0.1985
real AF    87.0000 1.7636 3.2000 5.5286
```

## Do players play to their profile?

Seated profiles grouped by their real VPIP (all their hands in the data). Per group: each stat pooled over the group's simulated hands (sim) vs the same profiles' real rates, weighted by their simulated hands (real). Profiles with few real hands have noisy real rates (and the model sees them shrunk to the population).

```
          seated player-hands   players  VPIP sim  VPIP real  PFR sim  PFR real  limp sim  limp real  3-bet sim  3-bet real  fold to 3-bet sim  fold to 3-bet real  c-bet sim  c-bet real  AF sim  AF real
0%-15%              2408.0000  323.0000    0.2255     0.1284   0.0963    0.0709    0.1255     0.0588     0.0373      0.0199             0.4583              0.5092     0.6549      0.6594  1.8782   3.1781
15%-20%            23990.0000 1112.0000    0.1964     0.1845   0.1301    0.1334    0.0539     0.0362     0.0418      0.0427             0.5506              0.5897     0.6411      0.6578  2.8532   3.5476
20%-25%            43264.0000 1771.0000    0.2253     0.2221   0.1403    0.1490    0.0691     0.0574     0.0456      0.0505             0.5278              0.5459     0.6511      0.6598  2.6553   3.1575
25%-35%            51751.0000 2220.0000    0.2904     0.2920   0.1235    0.1349    0.1691     0.1584     0.0367      0.0430             0.4551              0.4409     0.6515      0.6471  2.2595   2.8023
35%-50%            38727.0000 1919.0000    0.3833     0.4152   0.1221    0.1364    0.2772     0.2924     0.0334      0.0389             0.3449              0.2970     0.6135      0.6469  2.0112   2.3607
50%-101%           17337.0000 1037.0000    0.4886     0.5894   0.1387    0.1747    0.3731     0.4230     0.0443      0.0572             0.2797              0.2247     0.6382      0.6565  2.0151   2.3130
```

## Win rate by position (simulation; zero-sum, no rake)

```
          hands   bb/100     se
position                       
SB        30000 -20.4332 6.2236
BB        30000 -50.4151 5.9289
UTG       30000   3.1848 5.8216
HJ        30000  20.9726 6.0048
CO        30000  12.2500 6.1245
BTN       30000  34.4408 6.6248
```
