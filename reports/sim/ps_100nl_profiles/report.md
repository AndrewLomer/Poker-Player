# Simulation: PS 100NLH, 6 model players per table

Players: 19,711 real-player profiles from data/processed/profiles_v1/PS_100NLH_6max (real stats as their starting history, real session lengths).

100,000 hands on 128 tables (878,210 decisions, 36 min), stacks 100 bb every hand, seed 0. Metrics on 100,000 hands (first 0 per table left out). Real: 17,377 hands with 6 players dealt from 60 sampled decisions_v2 files (real stacks vary). Raises the table could not play (made calls): 0. Built by scripts/simulate.py.

Stats are pooled over player-hands (made / opportunities), as the population values in training.

## Largest relative gaps

```
                                             sim   real  sim - real  ratio
sizing: allin_rate                        0.0210 0.0485     -0.0275 0.4325
flow: all-in share of bets/raises         0.0210 0.0485     -0.0275 0.4325
sizing: open_min_rate                     0.0740 0.1003     -0.0262 0.7383
flow: hands reaching showdown             0.1379 0.1839     -0.0460 0.7500
actions preflop, not facing: bet/raise    0.1662 0.1352      0.0310 1.2295
stats: limp                               0.0841 0.1068     -0.0228 0.7870
flow: WTSD (showdown | saw flop)          0.2535 0.3078     -0.0543 0.8236
sizing: postflop_raise_mult               2.7088 3.0984     -0.3896 0.8743
actions preflop, facing a bet: check/call 0.1283 0.1427     -0.0145 0.8987
flow: saw flop (per player-hand)          0.1915 0.2100     -0.0184 0.9122
```

## All metrics

```
                                             sim   real  sim - real  ratio
stats: vpip                               0.2575 0.2640     -0.0064 0.9756
stats: pfr                                0.1476 0.1425      0.0051 1.0360
stats: threebet                           0.0475 0.0515     -0.0040 0.9216
stats: limp                               0.0841 0.1068     -0.0228 0.7870
stats: fold_to_3bet                       0.5206 0.4877      0.0329 1.0675
stats: cbet                               0.6610 0.6480      0.0130 1.0201
stats: af                                 2.2952 2.1906      0.1046 1.0477
sizing: open_mult                         3.3221 3.3475     -0.0253 0.9924
sizing: open_min_rate                     0.0740 0.1003     -0.0262 0.7383
sizing: reraise_mult                      3.2812 3.3099     -0.0287 0.9913
sizing: bet_frac                          0.6249 0.5958      0.0290 1.0487
sizing: postflop_raise_mult               2.7088 3.0984     -0.3896 0.8743
sizing: allin_rate                        0.0210 0.0485     -0.0275 0.4325
flow: decisions per hand                  8.7821 8.9838     -0.2017 0.9776
flow: hands reaching the flop             0.4851 0.5264     -0.0413 0.9216
flow: hands reaching showdown             0.1379 0.1839     -0.0460 0.7500
flow: saw flop (per player-hand)          0.1915 0.2100     -0.0184 0.9122
flow: WTSD (showdown | saw flop)          0.2535 0.3078     -0.0543 0.8236
flow: all-in share of bets/raises         0.0210 0.0485     -0.0275 0.4325
actions flop, facing a bet: bet/raise     0.1127 0.1167     -0.0040 0.9658
actions flop, facing a bet: check/call    0.3352 0.3410     -0.0059 0.9828
actions flop, facing a bet: fold          0.5521 0.5422      0.0099 1.0182
actions flop, not facing: bet/raise       0.3900 0.3719      0.0181 1.0488
actions flop, not facing: check/call      0.6100 0.6274     -0.0174 0.9722
actions flop, not facing: fold            0.0000 0.0007     -0.0007 0.0000
actions preflop, facing a bet: bet/raise  0.1431 0.1388      0.0043 1.0311
actions preflop, facing a bet: check/call 0.1283 0.1427     -0.0145 0.8987
actions preflop, facing a bet: fold       0.7286 0.7185      0.0101 1.0141
actions preflop, not facing: bet/raise    0.1662 0.1352      0.0310 1.2295
actions preflop, not facing: check/call   0.8338 0.8639     -0.0301 0.9652
actions preflop, not facing: fold         0.0000 0.0009     -0.0009 0.0000
actions river, facing a bet: bet/raise    0.0897 0.0870      0.0027 1.0313
actions river, facing a bet: check/call   0.3578 0.3833     -0.0254 0.9336
actions river, facing a bet: fold         0.5525 0.5297      0.0227 1.0429
actions river, not facing: bet/raise      0.3754 0.3825     -0.0071 0.9815
actions river, not facing: check/call     0.6246 0.6163      0.0083 1.0134
actions river, not facing: fold           0.0000 0.0012     -0.0012 0.0000
actions turn, facing a bet: bet/raise     0.0986 0.1038     -0.0052 0.9499
actions turn, facing a bet: check/call    0.4143 0.4226     -0.0083 0.9803
actions turn, facing a bet: fold          0.4872 0.4736      0.0135 1.0286
actions turn, not facing: bet/raise       0.3774 0.3695      0.0078 1.0212
actions turn, not facing: check/call      0.6226 0.6302     -0.0075 0.9881
actions turn, not facing: fold            0.0000 0.0003     -0.0003 0.0000
```

## Per-player spread (players with >= 200 hands)

Real players differ from each other; the model players are one model whose only individual input is their own history.

```
           players    p10    p50    p90
sim VPIP   68.0000 0.1623 0.2219 0.3650
sim PFR    68.0000 0.1083 0.1444 0.2065
sim AF     68.0000 1.5138 2.6667 6.5500
real VPIP  51.0000 0.1234 0.1775 0.2368
real PFR   51.0000 0.0959 0.1387 0.1864
real AF    50.0000 1.3886 2.5357 4.6300
```

## Do players play to their profile?

Seated profiles grouped by their real VPIP (all their hands in the data). Per group: each stat pooled over the group's simulated hands (sim) vs the same profiles' real rates, weighted by their simulated hands (real). Profiles with few real hands have noisy real rates (and the model sees them shrunk to the population).

```
          seated player-hands   players  VPIP sim  VPIP real  PFR sim  PFR real  limp sim  limp real  3-bet sim  3-bet real  fold to 3-bet sim  fold to 3-bet real  c-bet sim  c-bet real  AF sim  AF real
0%-15%             40900.0000 1394.0000    0.1436     0.1332   0.1115    0.1038    0.0119     0.0161     0.0449      0.0461             0.5776              0.5351     0.6242      0.6150  2.8686   3.2453
15%-20%           145668.0000 4941.0000    0.1800     0.1785   0.1383    0.1373    0.0159     0.0208     0.0464      0.0481             0.6280              0.5892     0.6780      0.6593  2.8029   3.2233
20%-25%           147041.0000 4902.0000    0.2159     0.2221   0.1574    0.1612    0.0276     0.0372     0.0525      0.0568             0.5815              0.5434     0.6792      0.6652  2.7112   3.1166
25%-35%           122359.0000 4096.0000    0.2739     0.2943   0.1511    0.1553    0.0947     0.1229     0.0461      0.0502             0.5141              0.4388     0.6471      0.6487  2.2649   2.6110
35%-50%            87597.0000 2921.0000    0.3635     0.4147   0.1478    0.1608    0.1937     0.2486     0.0421      0.0516             0.3838              0.3307     0.6401      0.6603  2.0504   2.5182
50%-101%           43985.0000 1443.0000    0.5028     0.6039   0.1687    0.1854    0.3148     0.4187     0.0513      0.0673             0.2890              0.2485     0.6613      0.6704  1.9446   2.5368
```

## Win rate by position (simulation; zero-sum, no rake)

```
           hands   bb/100     se
position                        
SB        100000 -23.6876 3.3881
BB        100000 -39.8055 3.4615
UTG       100000  12.1953 2.9880
HJ        100000   9.3047 3.0436
CO        100000  20.7163 3.2952
BTN       100000  21.2768 3.4129
```
