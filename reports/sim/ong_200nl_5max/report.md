# Simulation: ONG 200NLH, 5 model players per table

Players: 6,268 real-player profiles from data/processed/profiles_v1/ONG_200NLH_5max (real stats as their starting history, real session lengths).

Stacks: each profile's own real starting stacks, drawn every hand. Stack bb p5/p25/p50/p75/p95: sim 25/79/102/133/238, real 25/78/102/133/239.

30,000 hands on 128 tables (239,452 decisions, 11 min), seed 0. Metrics on 30,000 hands (first 0 per table left out). Real: 327,645 hands with 5 players dealt from 600 sampled decisions_v2 files. Raises the table could not play (made calls): 0. Built by scripts/simulate.py.

Stats are pooled over player-hands (made / opportunities), as the population values in training.

## Largest relative gaps

```
                                          sim   real  sim - real  ratio
sizing: allin_rate                     0.0527 0.0481      0.0046 1.0946
flow: all-in share of bets/raises      0.0527 0.0481      0.0046 1.0946
actions flop, facing a bet: bet/raise  0.1026 0.1104     -0.0078 0.9296
actions river, facing a bet: bet/raise 0.0778 0.0832     -0.0053 0.9360
stats: threebet                        0.0536 0.0564     -0.0028 0.9506
sizing: open_min_rate                  0.1035 0.1076     -0.0041 0.9621
stats: limp                            0.1293 0.1248      0.0046 1.0366
stats: fold_to_3bet                    0.4683 0.4548      0.0134 1.0295
actions turn, facing a bet: bet/raise  0.0924 0.0951     -0.0027 0.9717
actions turn, facing a bet: fold       0.4897 0.4782      0.0115 1.0240
```

## All metrics

```
                                             sim   real  sim - real  ratio
stats: vpip                               0.3107 0.3083      0.0024 1.0079
stats: pfr                                0.1622 0.1629     -0.0007 0.9955
stats: threebet                           0.0536 0.0564     -0.0028 0.9506
stats: limp                               0.1293 0.1248      0.0046 1.0366
stats: fold_to_3bet                       0.4683 0.4548      0.0134 1.0295
stats: cbet                               0.6477 0.6424      0.0054 1.0084
stats: af                                 2.1952 2.1875      0.0076 1.0035
sizing: open_mult                         3.4019 3.3947      0.0072 1.0021
sizing: open_min_rate                     0.1035 0.1076     -0.0041 0.9621
sizing: reraise_mult                      3.2778 3.2776      0.0002 1.0001
sizing: bet_frac                          0.6694 0.6572      0.0122 1.0186
sizing: postflop_raise_mult               3.1633 3.2039     -0.0407 0.9873
sizing: allin_rate                        0.0527 0.0481      0.0046 1.0946
flow: decisions per hand                  7.9817 8.0007     -0.0190 0.9976
flow: hands reaching the flop             0.5405 0.5372      0.0033 1.0061
flow: hands reaching showdown             0.1863 0.1854      0.0009 1.0046
flow: saw flop (per player-hand)          0.2596 0.2577      0.0019 1.0072
flow: WTSD (showdown | saw flop)          0.3052 0.3064     -0.0012 0.9960
flow: all-in share of bets/raises         0.0527 0.0481      0.0046 1.0946
actions flop, facing a bet: bet/raise     0.1026 0.1104     -0.0078 0.9296
actions flop, facing a bet: check/call    0.3456 0.3462     -0.0006 0.9982
actions flop, facing a bet: fold          0.5518 0.5434      0.0084 1.0154
actions flop, not facing: bet/raise       0.3713 0.3690      0.0023 1.0062
actions flop, not facing: check/call      0.6287 0.6303     -0.0015 0.9976
actions flop, not facing: fold            0.0000 0.0008     -0.0008 0.0000
actions preflop, facing a bet: bet/raise  0.1565 0.1566     -0.0001 0.9993
actions preflop, facing a bet: check/call 0.1758 0.1723      0.0035 1.0202
actions preflop, facing a bet: fold       0.6677 0.6710     -0.0034 0.9950
actions preflop, not facing: bet/raise    0.1616 0.1652     -0.0036 0.9784
actions preflop, not facing: check/call   0.8384 0.8318      0.0066 1.0079
actions preflop, not facing: fold         0.0000 0.0030     -0.0030 0.0000
actions river, facing a bet: bet/raise    0.0778 0.0832     -0.0053 0.9360
actions river, facing a bet: check/call   0.3707 0.3723     -0.0016 0.9957
actions river, facing a bet: fold         0.5514 0.5445      0.0069 1.0127
actions river, not facing: bet/raise      0.3573 0.3652     -0.0080 0.9782
actions river, not facing: check/call     0.6427 0.6331      0.0096 1.0152
actions river, not facing: fold           0.0000 0.0017     -0.0017 0.0000
actions turn, facing a bet: bet/raise     0.0924 0.0951     -0.0027 0.9717
actions turn, facing a bet: check/call    0.4179 0.4267     -0.0088 0.9794
actions turn, facing a bet: fold          0.4897 0.4782      0.0115 1.0240
actions turn, not facing: bet/raise       0.3675 0.3660      0.0015 1.0041
actions turn, not facing: check/call      0.6325 0.6336     -0.0011 0.9983
actions turn, not facing: fold            0.0000 0.0004     -0.0004 0.0000
```

## Per-player spread (players with >= 200 hands)

Real players differ from each other; the model players are one model whose only individual input is their own history.

```
            players    p10    p50    p90
sim VPIP    13.0000 0.1856 0.2475 0.3414
sim PFR     13.0000 0.1304 0.1623 0.2039
sim AF      13.0000 1.5917 2.5833 4.6000
real VPIP 1265.0000 0.2040 0.3093 0.5264
real PFR  1265.0000 0.0744 0.1606 0.2363
real AF   1264.0000 1.3004 2.3077 3.8901
```

## Do players play to their profile?

Seated profiles grouped by their real VPIP (all their hands in the data). Per group: each stat pooled over the group's simulated hands (sim) vs the same profiles' real rates, weighted by their simulated hands (real). Profiles with few real hands have noisy real rates (and the model sees them shrunk to the population).

```
          seated player-hands   players  VPIP sim  VPIP real  PFR sim  PFR real  limp sim  limp real  3-bet sim  3-bet real  fold to 3-bet sim  fold to 3-bet real  c-bet sim  c-bet real  AF sim  AF real
0%-15%               228.0000   14.0000    0.1667     0.1423   0.0921    0.0919    0.0698     0.0420     0.0460      0.0321             0.6000              0.5475     0.7500      0.6106  4.4000   2.4799
15%-20%            11071.0000  420.0000    0.1887     0.1841   0.1415    0.1411    0.0262     0.0197     0.0569      0.0543             0.5053              0.5581     0.6611      0.6325  2.6124   3.0423
20%-25%            44614.0000 1653.0000    0.2207     0.2248   0.1602    0.1685    0.0327     0.0299     0.0570      0.0620             0.5583              0.5512     0.6605      0.6468  2.9029   2.9418
25%-35%            44293.0000 1741.0000    0.2829     0.2868   0.1689    0.1842    0.0885     0.0742     0.0534      0.0634             0.5369              0.4777     0.6517      0.6500  2.3836   2.7650
35%-50%            29422.0000 1414.0000    0.4061     0.4158   0.1571    0.1659    0.2402     0.2379     0.0450      0.0502             0.3519              0.3266     0.6193      0.6302  1.9279   2.2750
50%-101%           15989.0000  992.0000    0.5503     0.5975   0.1737    0.1850    0.3785     0.4091     0.0594      0.0583             0.2639              0.2230     0.6460      0.6629  1.8493   2.2607
```

## Win rate by position (simulation; zero-sum, no rake)

```
          hands   bb/100     se
position                       
SB        30000 -15.3071 5.8990
BB        30000 -30.5424 5.9419
HJ        30000   7.6394 5.5672
CO        30000  16.7542 5.8805
BTN       30000  21.4559 5.9363
```
