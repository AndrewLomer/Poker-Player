# Simulation: PTY 50NLH, 6 model players per table

Players: 6,497 real-player profiles from data/processed/profiles_v1/PTY_50NLH_6max (real stats as their starting history, real session lengths).

Stacks: each profile's own real starting stacks, drawn every hand. Stack bb p5/p25/p50/p75/p95: sim 22/89/102/128/222, real 22/90/102/128/221.

30,000 hands on 128 tables (270,578 decisions, 12 min), seed 0. Metrics on 30,000 hands (first 0 per table left out). Real: 23,230 hands with 6 players dealt from 60 sampled decisions_v2 files. Raises the table could not play (made calls): 0. Built by scripts/simulate.py.

Stats are pooled over player-hands (made / opportunities), as the population values in training.

## Largest relative gaps

```
                                          sim   real  sim - real  ratio
sizing: open_min_rate                  0.1070 0.1256     -0.0185 0.8525
sizing: allin_rate                     0.0485 0.0438      0.0047 1.1067
flow: all-in share of bets/raises      0.0485 0.0438      0.0047 1.1067
actions turn, facing a bet: bet/raise  0.0965 0.1059     -0.0095 0.9106
actions river, facing a bet: bet/raise 0.0880 0.0952     -0.0073 0.9238
stats: fold_to_3bet                    0.5029 0.4722      0.0307 1.0651
actions turn, facing a bet: fold       0.4901 0.4619      0.0282 1.0610
flow: hands reaching showdown          0.1749 0.1858     -0.0109 0.9416
actions turn, facing a bet: check/call 0.4134 0.4321     -0.0187 0.9567
flow: saw flop (per player-hand)       0.2130 0.2218     -0.0088 0.9602
```

## All metrics

```
                                             sim   real  sim - real  ratio
stats: vpip                               0.2616 0.2624     -0.0008 0.9968
stats: pfr                                0.1341 0.1313      0.0028 1.0213
stats: threebet                           0.0451 0.0442      0.0009 1.0205
stats: limp                               0.1234 0.1251     -0.0017 0.9866
stats: fold_to_3bet                       0.5029 0.4722      0.0307 1.0651
stats: cbet                               0.6737 0.6732      0.0005 1.0008
stats: af                                 2.2098 2.1489      0.0609 1.0284
sizing: open_mult                         3.6942 3.6614      0.0328 1.0090
sizing: open_min_rate                     0.1070 0.1256     -0.0185 0.8525
sizing: reraise_mult                      3.3250 3.2989      0.0261 1.0079
sizing: bet_frac                          0.6305 0.6176      0.0129 1.0209
sizing: postflop_raise_mult               3.0844 3.2000     -0.1157 0.9639
sizing: allin_rate                        0.0485 0.0438      0.0047 1.1067
flow: decisions per hand                  9.0193 9.1667     -0.1474 0.9839
flow: hands reaching the flop             0.5288 0.5470     -0.0182 0.9667
flow: hands reaching showdown             0.1749 0.1858     -0.0109 0.9416
flow: saw flop (per player-hand)          0.2130 0.2218     -0.0088 0.9602
flow: WTSD (showdown | saw flop)          0.2914 0.2970     -0.0056 0.9812
flow: all-in share of bets/raises         0.0485 0.0438      0.0047 1.1067
actions flop, facing a bet: bet/raise     0.1046 0.1039      0.0006 1.0060
actions flop, facing a bet: check/call    0.3361 0.3402     -0.0041 0.9880
actions flop, facing a bet: fold          0.5594 0.5559      0.0035 1.0062
actions flop, not facing: bet/raise       0.3755 0.3727      0.0027 1.0073
actions flop, not facing: check/call      0.6245 0.6262     -0.0016 0.9974
actions flop, not facing: fold            0.0000 0.0011     -0.0011 0.0000
actions preflop, facing a bet: bet/raise  0.1297 0.1265      0.0031 1.0249
actions preflop, facing a bet: check/call 0.1502 0.1547     -0.0046 0.9704
actions preflop, facing a bet: fold       0.7202 0.7188      0.0014 1.0020
actions preflop, not facing: bet/raise    0.1370 0.1389     -0.0019 0.9864
actions preflop, not facing: check/call   0.8630 0.8552      0.0077 1.0090
actions preflop, not facing: fold         0.0000 0.0058     -0.0058 0.0000
actions river, facing a bet: bet/raise    0.0880 0.0952     -0.0073 0.9238
actions river, facing a bet: check/call   0.3580 0.3628     -0.0049 0.9866
actions river, facing a bet: fold         0.5540 0.5419      0.0121 1.0224
actions river, not facing: bet/raise      0.3580 0.3616     -0.0036 0.9901
actions river, not facing: check/call     0.6420 0.6365      0.0055 1.0086
actions river, not facing: fold           0.0000 0.0019     -0.0019 0.0000
actions turn, facing a bet: bet/raise     0.0965 0.1059     -0.0095 0.9106
actions turn, facing a bet: check/call    0.4134 0.4321     -0.0187 0.9567
actions turn, facing a bet: fold          0.4901 0.4619      0.0282 1.0610
actions turn, not facing: bet/raise       0.3598 0.3666     -0.0069 0.9813
actions turn, not facing: check/call      0.6402 0.6325      0.0078 1.0123
actions turn, not facing: fold            0.0000 0.0009     -0.0009 0.0000
```

## Per-player spread (players with >= 200 hands)

Real players differ from each other; the model players are one model whose only individual input is their own history.

```
           players    p10    p50    p90
sim VPIP    5.0000 0.1858 0.2035 0.3846
sim PFR     5.0000 0.0320 0.1255 0.1572
sim AF      5.0000 1.6143 2.8750 5.3647
real VPIP 121.0000 0.1524 0.1858 0.2304
real PFR  121.0000 0.0945 0.1381 0.1772
real AF   121.0000 1.4815 2.7500 5.8333
```

## Do players play to their profile?

Seated profiles grouped by their real VPIP (all their hands in the data). Per group: each stat pooled over the group's simulated hands (sim) vs the same profiles' real rates, weighted by their simulated hands (real). Profiles with few real hands have noisy real rates (and the model sees them shrunk to the population).

```
          seated player-hands   players  VPIP sim  VPIP real  PFR sim  PFR real  limp sim  limp real  3-bet sim  3-bet real  fold to 3-bet sim  fold to 3-bet real  c-bet sim  c-bet real  AF sim  AF real
0%-15%             10086.0000  356.0000    0.1403     0.1312   0.1090    0.1027    0.0263     0.0231     0.0463      0.0476             0.5152              0.5540     0.7685      0.7591  3.3386   4.5256
15%-20%            55593.0000 1993.0000    0.1751     0.1800   0.1304    0.1364    0.0268     0.0262     0.0450      0.0493             0.6015              0.5732     0.6675      0.6760  2.6823   2.9823
20%-25%            45289.0000 1721.0000    0.2124     0.2213   0.1447    0.1538    0.0521     0.0507     0.0512      0.0517             0.5624              0.5509     0.6833      0.6723  2.6403   2.8512
25%-35%            26680.0000 1013.0000    0.2913     0.2923   0.1362    0.1395    0.1531     0.1500     0.0403      0.0428             0.4671              0.4547     0.6912      0.6678  2.2691   2.5250
35%-50%            25339.0000  914.0000    0.4049     0.4157   0.1281    0.1357    0.2941     0.2967     0.0364      0.0404             0.3694              0.2880     0.6349      0.6671  1.9467   2.3404
50%-101%           13382.0000  497.0000    0.5483     0.6017   0.1396    0.1491    0.4523     0.4822     0.0518      0.0518             0.2348              0.1722     0.6663      0.6975  1.8120   2.3133
```

## Win rate by position (simulation; zero-sum, no rake)

```
          hands   bb/100     se
position                       
SB        30000 -22.7212 5.5603
BB        30000 -49.7199 5.4338
UTG       30000   7.5279 4.9114
HJ        30000  17.0425 5.1938
CO        30000  15.5262 5.3738
BTN       30000  32.3445 5.5744
```
