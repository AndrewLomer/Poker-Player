# Simulation: PTY 50NLH, 6 model players per table

Players: 6,429 real-player profiles from data/processed/profiles_v1/PTY_50NLH_6max (real stats as their starting history, real session lengths).

Stacks: each profile's own real starting stacks, drawn every hand. Stack bb p5/p25/p50/p75/p95: sim 23/90/102/128/222, real 22/90/102/128/221.

30,000 hands on 128 tables (273,707 decisions, 12 min), seed 0. Metrics on 30,000 hands (first 0 per table left out). Real: 239,905 hands with 6 players dealt from 600 sampled decisions_v2 files. Raises the table could not play (made calls): 0. Built by scripts/simulate.py.

Stats are pooled over player-hands (made / opportunities), as the population values in training.

## Largest relative gaps

```
                                          sim   real  sim - real  ratio
actions turn, facing a bet: bet/raise  0.0857 0.1010     -0.0153 0.8488
actions river, facing a bet: bet/raise 0.0781 0.0911     -0.0129 0.8579
stats: threebet                        0.0422 0.0454     -0.0032 0.9297
actions flop, facing a bet: bet/raise  0.0995 0.1046     -0.0051 0.9513
sizing: open_min_rate                  0.1073 0.1123     -0.0050 0.9554
actions turn, facing a bet: fold       0.4938 0.4730      0.0208 1.0439
sizing: postflop_raise_mult            3.0794 3.2182     -0.1388 0.9569
actions river, facing a bet: fold      0.5633 0.5493      0.0140 1.0255
sizing: allin_rate                     0.0441 0.0431      0.0011 1.0246
flow: all-in share of bets/raises      0.0441 0.0431      0.0011 1.0246
```

## All metrics

```
                                             sim   real  sim - real  ratio
stats: vpip                               0.2628 0.2616      0.0012 1.0046
stats: pfr                                0.1309 0.1319     -0.0010 0.9925
stats: threebet                           0.0422 0.0454     -0.0032 0.9297
stats: limp                               0.1277 0.1248      0.0030 1.0239
stats: fold_to_3bet                       0.4894 0.4898     -0.0003 0.9993
stats: cbet                               0.6825 0.6761      0.0064 1.0095
stats: af                                 2.1890 2.1562      0.0328 1.0152
sizing: open_mult                         3.7084 3.7018      0.0066 1.0018
sizing: open_min_rate                     0.1073 0.1123     -0.0050 0.9554
sizing: reraise_mult                      3.3008 3.2995      0.0013 1.0004
sizing: bet_frac                          0.6325 0.6210      0.0114 1.0184
sizing: postflop_raise_mult               3.0794 3.2182     -0.1388 0.9569
sizing: allin_rate                        0.0441 0.0431      0.0011 1.0246
flow: decisions per hand                  9.1236 9.1205      0.0031 1.0003
flow: hands reaching the flop             0.5470 0.5395      0.0075 1.0138
flow: hands reaching showdown             0.1781 0.1805     -0.0024 0.9866
flow: saw flop (per player-hand)          0.2213 0.2188      0.0026 1.0117
flow: WTSD (showdown | saw flop)          0.2872 0.2929     -0.0057 0.9804
flow: all-in share of bets/raises         0.0441 0.0431      0.0011 1.0246
actions flop, facing a bet: bet/raise     0.0995 0.1046     -0.0051 0.9513
actions flop, facing a bet: check/call    0.3346 0.3427     -0.0081 0.9763
actions flop, facing a bet: fold          0.5659 0.5527      0.0132 1.0239
actions flop, not facing: bet/raise       0.3732 0.3780     -0.0048 0.9872
actions flop, not facing: check/call      0.6268 0.6208      0.0061 1.0098
actions flop, not facing: fold            0.0000 0.0012     -0.0012 0.0000
actions preflop, facing a bet: bet/raise  0.1269 0.1275     -0.0005 0.9958
actions preflop, facing a bet: check/call 0.1554 0.1528      0.0026 1.0169
actions preflop, facing a bet: fold       0.7177 0.7197     -0.0020 0.9972
actions preflop, not facing: bet/raise    0.1312 0.1331     -0.0018 0.9864
actions preflop, not facing: check/call   0.8688 0.8618      0.0070 1.0081
actions preflop, not facing: fold         0.0000 0.0052     -0.0052 0.0000
actions river, facing a bet: bet/raise    0.0781 0.0911     -0.0129 0.8579
actions river, facing a bet: check/call   0.3586 0.3596     -0.0011 0.9971
actions river, facing a bet: fold         0.5633 0.5493      0.0140 1.0255
actions river, not facing: bet/raise      0.3518 0.3606     -0.0088 0.9757
actions river, not facing: check/call     0.6482 0.6375      0.0106 1.0167
actions river, not facing: fold           0.0000 0.0018     -0.0018 0.0000
actions turn, facing a bet: bet/raise     0.0857 0.1010     -0.0153 0.8488
actions turn, facing a bet: check/call    0.4205 0.4260     -0.0055 0.9871
actions turn, facing a bet: fold          0.4938 0.4730      0.0208 1.0439
actions turn, not facing: bet/raise       0.3635 0.3664     -0.0030 0.9919
actions turn, not facing: check/call      0.6365 0.6328      0.0037 1.0058
actions turn, not facing: fold            0.0000 0.0007     -0.0007 0.0000
```

## Per-player spread (players with >= 200 hands)

Real players differ from each other; the model players are one model whose only individual input is their own history.

```
            players    p10    p50    p90
sim VPIP     3.0000 0.1610 0.1683 0.4124
sim PFR      3.0000 0.1202 0.1393 0.1836
sim AF       3.0000 2.2519 5.3333 7.8667
real VPIP 1139.0000 0.1550 0.2209 0.4258
real PFR  1139.0000 0.0625 0.1341 0.1918
real AF   1139.0000 1.2848 2.4545 4.5029
```

## Do players play to their profile?

Seated profiles grouped by their real VPIP (all their hands in the data). Per group: each stat pooled over the group's simulated hands (sim) vs the same profiles' real rates, weighted by their simulated hands (real). Profiles with few real hands have noisy real rates (and the model sees them shrunk to the population).

```
          seated player-hands   players  VPIP sim  VPIP real  PFR sim  PFR real  limp sim  limp real  3-bet sim  3-bet real  fold to 3-bet sim  fold to 3-bet real  c-bet sim  c-bet real  AF sim  AF real
0%-15%              9140.0000  345.0000    0.1388     0.1323   0.1080    0.1043    0.0206     0.0216     0.0413      0.0485             0.6632              0.5539     0.7374      0.7594  3.8200   4.9659
15%-20%            55359.0000 1933.0000    0.1756     0.1794   0.1289    0.1346    0.0283     0.0276     0.0406      0.0479             0.5436              0.5802     0.6897      0.6750  2.7296   2.9760
20%-25%            43768.0000 1668.0000    0.2095     0.2192   0.1434    0.1538    0.0462     0.0476     0.0469      0.0512             0.5950              0.5490     0.6716      0.6743  2.5524   2.8381
25%-35%            29093.0000 1042.0000    0.2829     0.2932   0.1279    0.1380    0.1558     0.1530     0.0372      0.0434             0.4506              0.4310     0.6775      0.6841  2.1261   2.5582
35%-50%            25187.0000  923.0000    0.4010     0.4152   0.1236    0.1280    0.3022     0.3068     0.0408      0.0381             0.3422              0.2535     0.6802      0.6895  1.9585   2.2966
50%-101%           13812.0000  516.0000    0.5688     0.5983   0.1337    0.1469    0.4785     0.4851     0.0468      0.0545             0.2213              0.1967     0.6838      0.6903  1.8407   2.0864
```

## Win rate by position (simulation; zero-sum, no rake)

```
          hands   bb/100     se
position                       
SB        30000 -31.9396 5.3496
BB        30000 -34.7920 5.5301
UTG       30000  16.1492 5.1016
HJ        30000   6.3841 5.0843
CO        30000  25.7524 5.3909
BTN       30000  18.4460 5.6132
```
