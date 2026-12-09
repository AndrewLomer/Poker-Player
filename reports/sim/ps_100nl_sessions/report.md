# Simulation: PS 100NLH, 6 model players per table

Players: 6,347 real-player profiles from data/processed/profiles_v1/PS_100NLH_6max (real stats as their starting history, real session lengths).

Stacks: each profile's own real starting stacks, drawn every hand. Stack bb p5/p25/p50/p75/p95: sim 20/67/101/125/222, real 20/67/101/125/220.

30,000 hands on 128 tables (266,525 decisions, 11 min), seed 0. Metrics on 30,000 hands (first 0 per table left out). Real: 17,377 hands with 6 players dealt from 60 sampled decisions_v2 files. Raises the table could not play (made calls): 0. Built by scripts/simulate.py.

Stats are pooled over player-hands (made / opportunities), as the population values in training.

## Largest relative gaps

```
                                           sim   real  sim - real  ratio
actions preflop, not facing: bet/raise  0.1532 0.1352      0.0181 1.1337
sizing: allin_rate                      0.0527 0.0485      0.0042 1.0870
flow: all-in share of bets/raises       0.0527 0.0485      0.0042 1.0870
actions river, facing a bet: bet/raise  0.0941 0.0870      0.0071 1.0817
sizing: open_min_rate                   0.0931 0.1003     -0.0072 0.9286
stats: threebet                         0.0486 0.0515     -0.0029 0.9446
flow: hands reaching showdown           0.1742 0.1839     -0.0097 0.9471
stats: limp                             0.1014 0.1068     -0.0055 0.9490
actions river, facing a bet: check/call 0.3651 0.3833     -0.0182 0.9526
actions flop, not facing: bet/raise     0.3883 0.3719      0.0165 1.0443
```

## All metrics

```
                                             sim   real  sim - real  ratio
stats: vpip                               0.2631 0.2640     -0.0009 0.9966
stats: pfr                                0.1441 0.1425      0.0017 1.0116
stats: threebet                           0.0486 0.0515     -0.0029 0.9446
stats: limp                               0.1014 0.1068     -0.0055 0.9490
stats: fold_to_3bet                       0.4776 0.4877     -0.0101 0.9793
stats: cbet                               0.6659 0.6480      0.0180 1.0277
stats: af                                 2.2084 2.1906      0.0178 1.0081
sizing: open_mult                         3.3640 3.3475      0.0165 1.0049
sizing: open_min_rate                     0.0931 0.1003     -0.0072 0.9286
sizing: reraise_mult                      3.2946 3.3099     -0.0153 0.9954
sizing: bet_frac                          0.6103 0.5958      0.0145 1.0243
sizing: postflop_raise_mult               3.1018 3.0984      0.0034 1.0011
sizing: allin_rate                        0.0527 0.0485      0.0042 1.0870
flow: decisions per hand                  8.8842 8.9838     -0.0996 0.9889
flow: hands reaching the flop             0.5158 0.5264     -0.0106 0.9800
flow: hands reaching showdown             0.1742 0.1839     -0.0097 0.9471
flow: saw flop (per player-hand)          0.2060 0.2100     -0.0040 0.9809
flow: WTSD (showdown | saw flop)          0.2972 0.3078     -0.0106 0.9655
flow: all-in share of bets/raises         0.0527 0.0485      0.0042 1.0870
actions flop, facing a bet: bet/raise     0.1130 0.1167     -0.0037 0.9685
actions flop, facing a bet: check/call    0.3384 0.3410     -0.0027 0.9922
actions flop, facing a bet: fold          0.5486 0.5422      0.0063 1.0117
actions flop, not facing: bet/raise       0.3883 0.3719      0.0165 1.0443
actions flop, not facing: check/call      0.6117 0.6274     -0.0158 0.9749
actions flop, not facing: fold            0.0000 0.0007     -0.0007 0.0000
actions preflop, facing a bet: bet/raise  0.1399 0.1388      0.0011 1.0079
actions preflop, facing a bet: check/call 0.1404 0.1427     -0.0023 0.9836
actions preflop, facing a bet: fold       0.7198 0.7185      0.0012 1.0017
actions preflop, not facing: bet/raise    0.1532 0.1352      0.0181 1.1337
actions preflop, not facing: check/call   0.8468 0.8639     -0.0171 0.9802
actions preflop, not facing: fold         0.0000 0.0009     -0.0009 0.0000
actions river, facing a bet: bet/raise    0.0941 0.0870      0.0071 1.0817
actions river, facing a bet: check/call   0.3651 0.3833     -0.0182 0.9526
actions river, facing a bet: fold         0.5408 0.5297      0.0111 1.0209
actions river, not facing: bet/raise      0.3806 0.3825     -0.0018 0.9952
actions river, not facing: check/call     0.6194 0.6163      0.0030 1.0049
actions river, not facing: fold           0.0000 0.0012     -0.0012 0.0000
actions turn, facing a bet: bet/raise     0.1034 0.1038     -0.0004 0.9961
actions turn, facing a bet: check/call    0.4247 0.4226      0.0021 1.0050
actions turn, facing a bet: fold          0.4719 0.4736     -0.0017 0.9964
actions turn, not facing: bet/raise       0.3790 0.3695      0.0095 1.0257
actions turn, not facing: check/call      0.6210 0.6302     -0.0092 0.9854
actions turn, not facing: fold            0.0000 0.0003     -0.0003 0.0000
```

## Per-player spread (players with >= 200 hands)

Real players differ from each other; the model players are one model whose only individual input is their own history.

```
           players    p10    p50    p90
sim VPIP    8.0000 0.1666 0.3394 0.5081
sim PFR     8.0000 0.0682 0.1293 0.1952
sim AF      8.0000 1.6465 2.2731 3.6083
real VPIP  51.0000 0.1234 0.1775 0.2368
real PFR   51.0000 0.0959 0.1387 0.1864
real AF    50.0000 1.3886 2.5357 4.6300
```

## Do players play to their profile?

Seated profiles grouped by their real VPIP (all their hands in the data). Per group: each stat pooled over the group's simulated hands (sim) vs the same profiles' real rates, weighted by their simulated hands (real). Profiles with few real hands have noisy real rates (and the model sees them shrunk to the population).

```
          seated player-hands   players  VPIP sim  VPIP real  PFR sim  PFR real  limp sim  limp real  3-bet sim  3-bet real  fold to 3-bet sim  fold to 3-bet real  c-bet sim  c-bet real  AF sim  AF real
0%-15%             11744.0000  420.0000    0.1534     0.1316   0.1098    0.1020    0.0251     0.0156     0.0500      0.0457             0.5197              0.5158     0.6274      0.6260  2.2065   3.2802
15%-20%            45927.0000 1428.0000    0.1856     0.1783   0.1361    0.1363    0.0257     0.0212     0.0468      0.0473             0.5418              0.5881     0.6580      0.6602  2.5244   3.2496
20%-25%            44385.0000 1410.0000    0.2188     0.2214   0.1524    0.1637    0.0399     0.0330     0.0510      0.0569             0.5602              0.5614     0.6912      0.6834  2.4614   3.2010
25%-35%            34605.0000 1246.0000    0.2955     0.2938   0.1504    0.1607    0.1285     0.1166     0.0491      0.0519             0.4828              0.4445     0.6723      0.6384  2.2625   2.6697
35%-50%            26661.0000 1086.0000    0.3870     0.4153   0.1486    0.1588    0.2329     0.2503     0.0435      0.0503             0.3140              0.3295     0.6391      0.6767  2.0257   2.5758
50%-101%           13158.0000  752.0000    0.4445     0.5980   0.1494    0.1781    0.2979     0.4262     0.0553      0.0624             0.3027              0.2258     0.6750      0.6469  1.9121   2.2574
```

## Win rate by position (simulation; zero-sum, no rake)

```
          hands   bb/100     se
position                       
SB        30000  -6.3987 5.1057
BB        30000 -52.5331 5.4490
UTG       30000   9.4686 4.5768
HJ        30000   0.8307 4.8039
CO        30000  24.0776 5.1217
BTN       30000  24.5549 5.5024
```
