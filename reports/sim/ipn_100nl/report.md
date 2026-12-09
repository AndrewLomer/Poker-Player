# Simulation: IPN 100NLH, 6 model players per table

Players: 6,536 real-player profiles from data/processed/profiles_v1/IPN_100NLH_6max (real stats as their starting history, real session lengths).

Stacks: 100 bb for everyone every hand (real stacks vary).

30,000 hands on 128 tables (253,170 decisions, 10 min), seed 0. Metrics on 30,000 hands (first 0 per table left out). Real: 16,526 hands with 6 players dealt from 60 sampled decisions_v2 files. Raises the table could not play (made calls): 0. Built by scripts/simulate.py.

Stats are pooled over player-hands (made / opportunities), as the population values in training.

## Largest relative gaps

```
                                             sim   real  sim - real  ratio
sizing: allin_rate                        0.0444 0.0288      0.0156 1.5416
flow: all-in share of bets/raises         0.0444 0.0288      0.0156 1.5416
flow: hands reaching showdown             0.1358 0.1662     -0.0304 0.8170
actions preflop, not facing: bet/raise    0.1613 0.1380      0.0233 1.1687
stats: limp                               0.0804 0.0959     -0.0155 0.8384
sizing: open_min_rate                     0.0700 0.0830     -0.0130 0.8433
actions turn, facing a bet: bet/raise     0.0952 0.1105     -0.0153 0.8615
flow: WTSD (showdown | saw flop)          0.2729 0.3108     -0.0379 0.8781
sizing: postflop_raise_mult               3.3169 3.7217     -0.4048 0.8912
actions preflop, facing a bet: check/call 0.1167 0.1274     -0.0107 0.9160
```

## All metrics

```
                                             sim   real  sim - real  ratio
stats: vpip                               0.2449 0.2519     -0.0071 0.9719
stats: pfr                                0.1458 0.1435      0.0023 1.0162
stats: threebet                           0.0546 0.0538      0.0007 1.0132
stats: limp                               0.0804 0.0959     -0.0155 0.8384
stats: fold_to_3bet                       0.5368 0.5125      0.0244 1.0476
stats: cbet                               0.6572 0.6787     -0.0215 0.9683
stats: af                                 2.3535 2.3228      0.0307 1.0132
sizing: open_mult                         3.4429 3.4171      0.0258 1.0075
sizing: open_min_rate                     0.0700 0.0830     -0.0130 0.8433
sizing: reraise_mult                      3.7195 3.9815     -0.2619 0.9342
sizing: bet_frac                          0.6895 0.6795      0.0100 1.0147
sizing: postflop_raise_mult               3.3169 3.7217     -0.4048 0.8912
sizing: allin_rate                        0.0444 0.0288      0.0156 1.5416
flow: decisions per hand                  8.4390 8.5523     -0.1133 0.9867
flow: hands reaching the flop             0.4465 0.4748     -0.0283 0.9403
flow: hands reaching showdown             0.1358 0.1662     -0.0304 0.8170
flow: saw flop (per player-hand)          0.1748 0.1882     -0.0134 0.9288
flow: WTSD (showdown | saw flop)          0.2729 0.3108     -0.0379 0.8781
flow: all-in share of bets/raises         0.0444 0.0288      0.0156 1.5416
actions flop, facing a bet: bet/raise     0.1157 0.1220     -0.0063 0.9486
actions flop, facing a bet: check/call    0.3273 0.3286     -0.0014 0.9959
actions flop, facing a bet: fold          0.5570 0.5494      0.0076 1.0139
actions flop, not facing: bet/raise       0.3896 0.3850      0.0046 1.0119
actions flop, not facing: check/call      0.6104 0.6147     -0.0042 0.9931
actions flop, not facing: fold            0.0000 0.0004     -0.0004 0.0000
actions preflop, facing a bet: bet/raise  0.1417 0.1399      0.0018 1.0127
actions preflop, facing a bet: check/call 0.1167 0.1274     -0.0107 0.9160
actions preflop, facing a bet: fold       0.7416 0.7327      0.0089 1.0122
actions preflop, not facing: bet/raise    0.1613 0.1380      0.0233 1.1687
actions preflop, not facing: check/call   0.8387 0.8613     -0.0225 0.9738
actions preflop, not facing: fold         0.0000 0.0007     -0.0007 0.0000
actions river, facing a bet: bet/raise    0.0919 0.0961     -0.0042 0.9559
actions river, facing a bet: check/call   0.3607 0.3456      0.0150 1.0435
actions river, facing a bet: fold         0.5474 0.5583     -0.0108 0.9806
actions river, not facing: bet/raise      0.3706 0.3637      0.0069 1.0189
actions river, not facing: check/call     0.6294 0.6361     -0.0067 0.9895
actions river, not facing: fold           0.0000 0.0002     -0.0002 0.0000
actions turn, facing a bet: bet/raise     0.0952 0.1105     -0.0153 0.8615
actions turn, facing a bet: check/call    0.4068 0.4034      0.0034 1.0084
actions turn, facing a bet: fold          0.4981 0.4862      0.0119 1.0245
actions turn, not facing: bet/raise       0.3755 0.3675      0.0080 1.0218
actions turn, not facing: check/call      0.6245 0.6324     -0.0079 0.9875
actions turn, not facing: fold            0.0000 0.0001     -0.0001 0.0000
```

## Per-player spread (players with >= 200 hands)

Real players differ from each other; the model players are one model whose only individual input is their own history.

```
           players    p10    p50    p90
sim VPIP    3.0000 0.2058 0.2579 0.4142
sim PFR     3.0000 0.0281 0.1031 0.1871
sim AF      3.0000 2.0207 2.4000 4.7467
real VPIP  68.0000 0.1488 0.1817 0.2284
real PFR   68.0000 0.1185 0.1453 0.1866
real AF    68.0000 1.8638 3.0833 5.4500
```

## Do players play to their profile?

Seated profiles grouped by their real VPIP (all their hands in the data). Per group: each stat pooled over the group's simulated hands (sim) vs the same profiles' real rates, weighted by their simulated hands (real). Profiles with few real hands have noisy real rates (and the model sees them shrunk to the population).

```
          seated player-hands   players  VPIP sim  VPIP real  PFR sim  PFR real  limp sim  limp real  3-bet sim  3-bet real  fold to 3-bet sim  fold to 3-bet real  c-bet sim  c-bet real  AF sim  AF real
0%-15%              5372.0000  195.0000    0.1368     0.1287   0.1011    0.0981    0.0271     0.0275     0.0568      0.0535             0.4727              0.5001     0.6552      0.6749  3.6629   4.0906
15%-20%            49227.0000 1806.0000    0.1700     0.1824   0.1342    0.1449    0.0173     0.0206     0.0584      0.0591             0.5993              0.5958     0.6717      0.6740  3.1165   3.3414
20%-25%            59123.0000 2222.0000    0.2046     0.2197   0.1551    0.1691    0.0272     0.0291     0.0594      0.0667             0.6059              0.5825     0.6712      0.6869  2.6815   3.2721
25%-35%            31195.0000 1137.0000    0.2725     0.2904   0.1510    0.1651    0.0961     0.1061     0.0469      0.0546             0.5156              0.4388     0.6244      0.6513  2.2400   2.5980
35%-50%            19255.0000  728.0000    0.3728     0.4143   0.1459    0.1648    0.2157     0.2477     0.0467      0.0524             0.3747              0.3505     0.6421      0.6328  2.0563   2.3326
50%-101%           11511.0000  442.0000    0.5333     0.6015   0.1547    0.1796    0.3816     0.4276     0.0499      0.0558             0.3271              0.2934     0.6522      0.6785  1.9325   2.3100
```

## Win rate by position (simulation; zero-sum, no rake)

```
          hands   bb/100     se
position                       
SB        30000 -17.2816 7.8867
BB        30000 -39.4536 7.8472
UTG       30000  -0.6207 6.3147
HJ        30000   9.4132 6.9509
CO        30000  21.5818 7.0414
BTN       30000  26.3609 7.5612
```
