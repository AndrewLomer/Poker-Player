# Simulation: PS 400NLH, 6 model players per table

Players: 7,875 real-player profiles from data/processed/profiles_v1/PS_400NLH_6max (real stats as their starting history, real session lengths).

Stacks: each profile's own real starting stacks, drawn every hand. Stack bb p5/p25/p50/p75/p95: sim 17/28/95/112/192, real 17/29/97/112/193.

30,000 hands on 128 tables (250,542 decisions, 11 min), seed 0. Metrics on 30,000 hands (first 0 per table left out). Real: 23,835 hands with 6 players dealt from 60 sampled decisions_v2 files. Raises the table could not play (made calls): 0. Built by scripts/simulate.py.

Stats are pooled over player-hands (made / opportunities), as the population values in training.

## Largest relative gaps

```
                                          sim   real  sim - real  ratio
actions river, facing a bet: bet/raise 0.0896 0.0816      0.0081 1.0989
sizing: allin_rate                     0.0854 0.0799      0.0055 1.0693
flow: all-in share of bets/raises      0.0854 0.0799      0.0055 1.0693
sizing: open_min_rate                  0.2323 0.2199      0.0124 1.0565
actions turn, facing a bet: check/call 0.4201 0.4029      0.0172 1.0428
actions turn, facing a bet: fold       0.4680 0.4859     -0.0180 0.9630
stats: fold_to_3bet                    0.5313 0.5138      0.0175 1.0340
actions preflop, not facing: bet/raise 0.1597 0.1549      0.0048 1.0308
actions flop, facing a bet: check/call 0.3245 0.3341     -0.0095 0.9714
actions turn, not facing: bet/raise    0.3775 0.3864     -0.0088 0.9771
```

## All metrics

```
                                             sim   real  sim - real  ratio
stats: vpip                               0.2527 0.2506      0.0021 1.0084
stats: pfr                                0.1563 0.1562      0.0002 1.0010
stats: threebet                           0.0626 0.0637     -0.0011 0.9823
stats: limp                               0.0721 0.0716      0.0004 1.0061
stats: fold_to_3bet                       0.5313 0.5138      0.0175 1.0340
stats: cbet                               0.6638 0.6605      0.0034 1.0051
stats: af                                 2.3408 2.3443     -0.0036 0.9985
sizing: open_mult                         2.9176 2.9350     -0.0173 0.9941
sizing: open_min_rate                     0.2323 0.2199      0.0124 1.0565
sizing: reraise_mult                      3.3187 3.3919     -0.0732 0.9784
sizing: bet_frac                          0.6028 0.5964      0.0064 1.0107
sizing: postflop_raise_mult               3.0978 3.1443     -0.0464 0.9852
sizing: allin_rate                        0.0854 0.0799      0.0055 1.0693
flow: decisions per hand                  8.3514 8.2989      0.0525 1.0063
flow: hands reaching the flop             0.4579 0.4541      0.0038 1.0084
flow: hands reaching showdown             0.1704 0.1679      0.0025 1.0146
flow: saw flop (per player-hand)          0.1774 0.1748      0.0026 1.0150
flow: WTSD (showdown | saw flop)          0.3345 0.3347     -0.0002 0.9993
flow: all-in share of bets/raises         0.0854 0.0799      0.0055 1.0693
actions flop, facing a bet: bet/raise     0.1321 0.1307      0.0014 1.0109
actions flop, facing a bet: check/call    0.3245 0.3341     -0.0095 0.9714
actions flop, facing a bet: fold          0.5434 0.5353      0.0081 1.0152
actions flop, not facing: bet/raise       0.3929 0.3962     -0.0033 0.9917
actions flop, not facing: check/call      0.6071 0.6035      0.0036 1.0059
actions flop, not facing: fold            0.0000 0.0003     -0.0003 0.0000
actions preflop, facing a bet: bet/raise  0.1525 0.1524      0.0001 1.0004
actions preflop, facing a bet: check/call 0.1148 0.1126      0.0022 1.0197
actions preflop, facing a bet: fold       0.7327 0.7350     -0.0023 0.9969
actions preflop, not facing: bet/raise    0.1597 0.1549      0.0048 1.0308
actions preflop, not facing: check/call   0.8403 0.8451     -0.0048 0.9943
actions preflop, not facing: fold         0.0000 0.0000      0.0000    NaN
actions river, facing a bet: bet/raise    0.0896 0.0816      0.0081 1.0989
actions river, facing a bet: check/call   0.3644 0.3724     -0.0080 0.9784
actions river, facing a bet: fold         0.5460 0.5460     -0.0000 0.9999
actions river, not facing: bet/raise      0.3814 0.3872     -0.0059 0.9848
actions river, not facing: check/call     0.6186 0.6117      0.0070 1.0114
actions river, not facing: fold           0.0000 0.0011     -0.0011 0.0000
actions turn, facing a bet: bet/raise     0.1120 0.1112      0.0008 1.0068
actions turn, facing a bet: check/call    0.4201 0.4029      0.0172 1.0428
actions turn, facing a bet: fold          0.4680 0.4859     -0.0180 0.9630
actions turn, not facing: bet/raise       0.3775 0.3864     -0.0088 0.9771
actions turn, not facing: check/call      0.6225 0.6131      0.0094 1.0153
actions turn, not facing: fold            0.0000 0.0005     -0.0005 0.0000
```

## Per-player spread (players with >= 200 hands)

Real players differ from each other; the model players are one model whose only individual input is their own history.

```
           players    p10    p50    p90
sim VPIP    2.0000 0.1768 0.2142 0.2517
sim PFR     2.0000 0.1525 0.1636 0.1746
sim AF      2.0000 2.8857 4.7143 6.5429
real VPIP 144.0000 0.1521 0.1978 0.2662
real PFR  144.0000 0.1209 0.1618 0.2090
real AF   137.0000 1.7150 3.6667 9.5333
```

## Do players play to their profile?

Seated profiles grouped by their real VPIP (all their hands in the data). Per group: each stat pooled over the group's simulated hands (sim) vs the same profiles' real rates, weighted by their simulated hands (real). Profiles with few real hands have noisy real rates (and the model sees them shrunk to the population).

```
          seated player-hands   players  VPIP sim  VPIP real  PFR sim  PFR real  limp sim  limp real  3-bet sim  3-bet real  fold to 3-bet sim  fold to 3-bet real  c-bet sim  c-bet real  AF sim  AF real
0%-15%              1903.0000   89.0000    0.1587     0.1263   0.1319    0.1075    0.0216     0.0111     0.0690      0.0647             0.4483              0.5516     0.7969      0.8036  3.0000   5.5852
15%-20%            47632.0000 2057.0000    0.1786     0.1796   0.1449    0.1467    0.0167     0.0173     0.0668      0.0717             0.5697              0.5516     0.6665      0.6707  3.1157   3.6815
20%-25%            59527.0000 2688.0000    0.2131     0.2215   0.1664    0.1758    0.0222     0.0217     0.0649      0.0725             0.5864              0.5830     0.6489      0.6623  2.8825   3.8098
25%-35%            34958.0000 1545.0000    0.2768     0.2900   0.1534    0.1677    0.0932     0.0935     0.0586      0.0609             0.4879              0.4810     0.6755      0.6516  2.2594   3.1755
35%-50%            24704.0000 1152.0000    0.3841     0.4122   0.1550    0.1703    0.1981     0.2124     0.0566      0.0564             0.4461              0.3689     0.6750      0.6728  1.9394   2.4111
50%-101%            7587.0000  341.0000    0.5131     0.5930   0.1725    0.2093    0.3188     0.3520     0.0578      0.0656             0.3732              0.3059     0.6560      0.6822  1.9126   2.3073
```

## Win rate by position (simulation; zero-sum, no rake)

```
          hands   bb/100     se
position                       
SB        30000 -21.3379 4.1666
BB        30000 -44.5593 4.4389
UTG       30000   7.7468 3.7495
HJ        30000   8.3473 3.8610
CO        30000  21.4553 4.1453
BTN       30000  28.3479 4.3523
```
