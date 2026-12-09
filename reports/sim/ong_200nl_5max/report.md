# Simulation: ONG 200NLH, 5 model players per table

Players: 6,234 real-player profiles from data/processed/profiles_v1/ONG_200NLH_5max (real stats as their starting history, real session lengths).

Stacks: each profile's own real starting stacks, drawn every hand. Stack bb p5/p25/p50/p75/p95: sim 25/80/102/133/239, real 25/78/102/133/239.

30,000 hands on 128 tables (236,122 decisions, 11 min), seed 0. Metrics on 30,000 hands (first 0 per table left out). Real: 32,256 hands with 5 players dealt from 60 sampled decisions_v2 files. Raises the table could not play (made calls): 0. Built by scripts/simulate.py.

Stats are pooled over player-hands (made / opportunities), as the population values in training.

## Largest relative gaps

```
                                           sim   real  sim - real  ratio
stats: limp                             0.1197 0.1295     -0.0098 0.9247
flow: all-in share of bets/raises       0.0515 0.0483      0.0033 1.0676
sizing: allin_rate                      0.0515 0.0483      0.0033 1.0676
actions turn, facing a bet: bet/raise   0.1018 0.0966      0.0052 1.0535
actions turn, facing a bet: check/call  0.4156 0.4387     -0.0231 0.9474
actions river, facing a bet: bet/raise  0.0740 0.0778     -0.0037 0.9518
actions turn, facing a bet: fold        0.4826 0.4647      0.0179 1.0385
actions river, facing a bet: check/call 0.3665 0.3809     -0.0144 0.9623
actions river, facing a bet: fold       0.5595 0.5414      0.0181 1.0334
flow: hands reaching showdown           0.1777 0.1835     -0.0058 0.9682
```

## All metrics

```
                                             sim   real  sim - real  ratio
stats: vpip                               0.3060 0.3087     -0.0028 0.9911
stats: pfr                                0.1654 0.1639      0.0016 1.0097
stats: threebet                           0.0586 0.0583      0.0003 1.0051
stats: limp                               0.1197 0.1295     -0.0098 0.9247
stats: fold_to_3bet                       0.4591 0.4620     -0.0029 0.9937
stats: cbet                               0.6453 0.6453      0.0000 1.0000
stats: af                                 2.2371 2.1709      0.0662 1.0305
sizing: open_mult                         3.4087 3.3901      0.0185 1.0055
sizing: open_min_rate                     0.1017 0.1038     -0.0022 0.9791
sizing: reraise_mult                      3.2752 3.2799     -0.0048 0.9985
sizing: bet_frac                          0.6733 0.6637      0.0096 1.0145
sizing: postflop_raise_mult               3.1631 3.1975     -0.0344 0.9893
sizing: allin_rate                        0.0515 0.0483      0.0033 1.0676
flow: decisions per hand                  7.8707 7.9143     -0.0436 0.9945
flow: hands reaching the flop             0.5249 0.5246      0.0003 1.0006
flow: hands reaching showdown             0.1777 0.1835     -0.0058 0.9682
flow: saw flop (per player-hand)          0.2496 0.2510     -0.0014 0.9943
flow: WTSD (showdown | saw flop)          0.3047 0.3122     -0.0075 0.9759
flow: all-in share of bets/raises         0.0515 0.0483      0.0033 1.0676
actions flop, facing a bet: bet/raise     0.1118 0.1105      0.0013 1.0121
actions flop, facing a bet: check/call    0.3469 0.3458      0.0011 1.0033
actions flop, facing a bet: fold          0.5413 0.5438     -0.0025 0.9954
actions flop, not facing: bet/raise       0.3748 0.3731      0.0017 1.0047
actions flop, not facing: check/call      0.6252 0.6260     -0.0009 0.9986
actions flop, not facing: fold            0.0000 0.0009     -0.0009 0.0000
actions preflop, facing a bet: bet/raise  0.1593 0.1577      0.0016 1.0101
actions preflop, facing a bet: check/call 0.1670 0.1710     -0.0041 0.9763
actions preflop, facing a bet: fold       0.6737 0.6712      0.0025 1.0037
actions preflop, not facing: bet/raise    0.1700 0.1657      0.0043 1.0259
actions preflop, not facing: check/call   0.8300 0.8316     -0.0016 0.9980
actions preflop, not facing: fold         0.0000 0.0027     -0.0027 0.0000
actions river, facing a bet: bet/raise    0.0740 0.0778     -0.0037 0.9518
actions river, facing a bet: check/call   0.3665 0.3809     -0.0144 0.9623
actions river, facing a bet: fold         0.5595 0.5414      0.0181 1.0334
actions river, not facing: bet/raise      0.3599 0.3618     -0.0019 0.9948
actions river, not facing: check/call     0.6401 0.6366      0.0035 1.0055
actions river, not facing: fold           0.0000 0.0016     -0.0016 0.0000
actions turn, facing a bet: bet/raise     0.1018 0.0966      0.0052 1.0535
actions turn, facing a bet: check/call    0.4156 0.4387     -0.0231 0.9474
actions turn, facing a bet: fold          0.4826 0.4647      0.0179 1.0385
actions turn, not facing: bet/raise       0.3689 0.3669      0.0020 1.0055
actions turn, not facing: check/call      0.6311 0.6327     -0.0015 0.9976
actions turn, not facing: fold            0.0000 0.0005     -0.0005 0.0000
```

## Per-player spread (players with >= 200 hands)

Real players differ from each other; the model players are one model whose only individual input is their own history.

```
           players    p10    p50    p90
sim VPIP   13.0000 0.1932 0.2533 0.4826
sim PFR    13.0000 0.1203 0.1732 0.2386
sim AF     13.0000 1.3833 2.1111 3.0850
real VPIP 173.0000 0.1823 0.2294 0.3147
real PFR  173.0000 0.1237 0.1671 0.2153
real AF   172.0000 1.6781 2.8000 5.2450
```

## Do players play to their profile?

Seated profiles grouped by their real VPIP (all their hands in the data). Per group: each stat pooled over the group's simulated hands (sim) vs the same profiles' real rates, weighted by their simulated hands (real). Profiles with few real hands have noisy real rates (and the model sees them shrunk to the population).

```
          seated player-hands   players  VPIP sim  VPIP real  PFR sim  PFR real  limp sim  limp real  3-bet sim  3-bet real  fold to 3-bet sim  fold to 3-bet real  c-bet sim  c-bet real  AF sim  AF real
0%-15%               490.0000   16.0000    0.1224     0.1402   0.0898    0.0935    0.0293     0.0386     0.0340      0.0389             0.5000              0.5861     0.6875      0.6416  3.3333   3.3386
15%-20%            12515.0000  401.0000    0.1869     0.1815   0.1429    0.1392    0.0188     0.0197     0.0575      0.0521             0.5487              0.5450     0.6275      0.6246  2.6294   2.9567
20%-25%            44877.0000 1643.0000    0.2213     0.2254   0.1626    0.1689    0.0274     0.0295     0.0575      0.0618             0.5648              0.5461     0.6415      0.6367  2.6000   2.8706
25%-35%            43578.0000 1729.0000    0.2794     0.2872   0.1748    0.1853    0.0762     0.0757     0.0652      0.0659             0.4973              0.4819     0.6531      0.6554  2.3581   2.7525
35%-50%            26770.0000 1343.0000    0.3948     0.4158   0.1604    0.1673    0.2250     0.2440     0.0502      0.0518             0.3303              0.3287     0.6256      0.6274  2.0524   2.2994
50%-101%           17269.0000 1079.0000    0.5470     0.6063   0.1756    0.1828    0.3785     0.4380     0.0595      0.0610             0.2463              0.2000     0.6701      0.6846  2.0319   2.3859
```

## Win rate by position (simulation; zero-sum, no rake)

```
          hands   bb/100     se
position                       
SB        30000 -19.7333 6.1859
BB        30000 -27.8416 6.3502
HJ        30000  -0.2327 5.6464
CO        30000  17.0529 5.8636
BTN       30000  30.7546 6.1201
```
