# Simulation: IPN 100NLH, 6 model players per table

Players: 6,545 real-player profiles from data/processed/profiles_v1/IPN_100NLH_6max (real stats as their starting history, real session lengths).

Stacks: 100 bb for everyone every hand (real stacks vary).

30,000 hands on 128 tables (254,719 decisions, 11 min), seed 0. Metrics on 30,000 hands (first 0 per table left out). Real: 16,526 hands with 6 players dealt from 60 sampled decisions_v2 files. Raises the table could not play (made calls): 0. Built by scripts/simulate.py.

Stats are pooled over player-hands (made / opportunities), as the population values in training.

## Largest relative gaps

```
                                          sim   real  sim - real  ratio
sizing: allin_rate                     0.0425 0.0288      0.0136 1.4734
flow: all-in share of bets/raises      0.0425 0.0288      0.0136 1.4734
actions river, facing a bet: bet/raise 0.0724 0.0961     -0.0237 0.7535
flow: hands reaching showdown          0.1349 0.1662     -0.0313 0.8116
flow: WTSD (showdown | saw flop)       0.2667 0.3108     -0.0441 0.8581
actions turn, facing a bet: bet/raise  0.0974 0.1105     -0.0130 0.8819
sizing: postflop_raise_mult            3.3384 3.7217     -0.3833 0.8970
stats: limp                            0.0830 0.0918     -0.0088 0.9040
actions flop, facing a bet: bet/raise  0.1112 0.1220     -0.0108 0.9114
sizing: reraise_mult                   3.6734 3.9815     -0.3080 0.9226
```

## All metrics

```
                                             sim   real  sim - real  ratio
stats: vpip                               0.2473 0.2499     -0.0025 0.9900
stats: pfr                                0.1457 0.1435      0.0022 1.0152
stats: threebet                           0.0546 0.0538      0.0007 1.0133
stats: limp                               0.0830 0.0918     -0.0088 0.9040
stats: fold_to_3bet                       0.5453 0.5125      0.0328 1.0641
stats: cbet                               0.6759 0.6787     -0.0028 0.9959
stats: af                                 2.3339 2.3228      0.0111 1.0048
sizing: open_mult                         3.4202 3.4171      0.0031 1.0009
sizing: open_min_rate                     0.0775 0.0830     -0.0055 0.9342
sizing: reraise_mult                      3.6734 3.9815     -0.3080 0.9226
sizing: bet_frac                          0.6884 0.6788      0.0095 1.0141
sizing: postflop_raise_mult               3.3384 3.7217     -0.3833 0.8970
sizing: allin_rate                        0.0425 0.0288      0.0136 1.4734
flow: decisions per hand                  8.4906 8.5523     -0.0617 0.9928
flow: hands reaching the flop             0.4530 0.4748     -0.0218 0.9541
flow: hands reaching showdown             0.1349 0.1662     -0.0313 0.8116
flow: saw flop (per player-hand)          0.1783 0.1882     -0.0099 0.9476
flow: WTSD (showdown | saw flop)          0.2667 0.3108     -0.0441 0.8581
flow: all-in share of bets/raises         0.0425 0.0288      0.0136 1.4734
actions flop, facing a bet: bet/raise     0.1112 0.1220     -0.0108 0.9114
actions flop, facing a bet: check/call    0.3276 0.3286     -0.0010 0.9969
actions flop, facing a bet: fold          0.5612 0.5494      0.0118 1.0215
actions flop, not facing: bet/raise       0.3927 0.3850      0.0077 1.0200
actions flop, not facing: check/call      0.6073 0.6147     -0.0073 0.9881
actions flop, not facing: fold            0.0000 0.0004     -0.0004 0.0000
actions preflop, facing a bet: bet/raise  0.1415 0.1397      0.0018 1.0131
actions preflop, facing a bet: check/call 0.1196 0.1254     -0.0058 0.9536
actions preflop, facing a bet: fold       0.7389 0.7350      0.0040 1.0054
actions preflop, not facing: bet/raise    0.1554 0.1462      0.0092 1.0628
actions preflop, not facing: check/call   0.8446 0.8531     -0.0085 0.9900
actions preflop, not facing: fold         0.0000 0.0007     -0.0007 0.0000
actions river, facing a bet: bet/raise    0.0724 0.0961     -0.0237 0.7535
actions river, facing a bet: check/call   0.3637 0.3456      0.0181 1.0524
actions river, facing a bet: fold         0.5638 0.5583      0.0056 1.0100
actions river, not facing: bet/raise      0.3716 0.3637      0.0079 1.0217
actions river, not facing: check/call     0.6284 0.6361     -0.0077 0.9880
actions river, not facing: fold           0.0000 0.0002     -0.0002 0.0000
actions turn, facing a bet: bet/raise     0.0974 0.1105     -0.0130 0.8819
actions turn, facing a bet: check/call    0.4062 0.4034      0.0028 1.0070
actions turn, facing a bet: fold          0.4964 0.4862      0.0102 1.0210
actions turn, not facing: bet/raise       0.3773 0.3675      0.0098 1.0267
actions turn, not facing: check/call      0.6227 0.6324     -0.0097 0.9847
actions turn, not facing: fold            0.0000 0.0001     -0.0001 0.0000
```

## Per-player spread (players with >= 200 hands)

Real players differ from each other; the model players are one model whose only individual input is their own history.

```
           players    p10    p50    p90
sim VPIP    6.0000 0.1711 0.2087 0.2528
sim PFR     6.0000 0.1236 0.1373 0.1695
sim AF      6.0000 1.5833 2.3988 4.3583
real VPIP  68.0000 0.1479 0.1814 0.2284
real PFR   68.0000 0.1185 0.1453 0.1866
real AF    68.0000 1.8638 3.0833 5.4500
```

## Do players play to their profile?

Seated profiles grouped by their real VPIP (all their hands in the data). Per group: each stat pooled over the group's simulated hands (sim) vs the same profiles' real rates, weighted by their simulated hands (real). Profiles with few real hands have noisy real rates (and the model sees them shrunk to the population).

```
          seated player-hands   players  VPIP sim  VPIP real  PFR sim  PFR real  limp sim  limp real  3-bet sim  3-bet real  fold to 3-bet sim  fold to 3-bet real  c-bet sim  c-bet real  AF sim  AF real
0%-15%              5671.0000  220.0000    0.1360     0.1265   0.1000    0.0939    0.0301     0.0285     0.0467      0.0472             0.5217              0.5138     0.7086      0.6970  2.8087   4.1793
15%-20%            52253.0000 1878.0000    0.1744     0.1821   0.1361    0.1438    0.0181     0.0199     0.0563      0.0578             0.6053              0.5860     0.6865      0.6772  3.0016   3.2865
20%-25%            59289.0000 2218.0000    0.2073     0.2210   0.1530    0.1681    0.0320     0.0308     0.0589      0.0656             0.6157              0.5757     0.6807      0.6822  2.9205   3.2412
25%-35%            29806.0000 1095.0000    0.2716     0.2912   0.1511    0.1666    0.0968     0.1036     0.0492      0.0565             0.5075              0.4488     0.6508      0.6480  2.1400   2.6886
35%-50%            18072.0000  719.0000    0.3944     0.4152   0.1475    0.1583    0.2385     0.2516     0.0458      0.0510             0.3990              0.3397     0.6759      0.6532  2.0125   2.4405
50%-101%           10685.0000  410.0000    0.5690     0.6086   0.1584    0.1806    0.4175     0.4299     0.0577      0.0589             0.2797              0.2534     0.6710      0.7214  1.8494   2.3803
```

## Win rate by position (simulation; zero-sum, no rake)

```
          hands   bb/100     se
position                       
SB        30000 -36.3092 7.7582
BB        30000 -40.3013 7.9980
UTG       30000  22.4971 6.4961
HJ        30000  27.2410 6.6814
CO        30000  14.7110 7.3863
BTN       30000  12.1613 7.7349
```
