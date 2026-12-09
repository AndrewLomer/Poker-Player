# Simulation: IPN 100NLH, 6 model players per table

Players: 6,545 real-player profiles from data/processed/profiles_v1/IPN_100NLH_6max (real stats as their starting history, real session lengths).

Stacks: 100 bb for everyone every hand (real stacks vary).

30,000 hands on 128 tables (253,540 decisions, 10 min), seed 0. Metrics on 30,000 hands (first 0 per table left out). Real: 16,526 hands with 6 players dealt from 60 sampled decisions_v2 files. Raises the table could not play (made calls): 0. Built by scripts/simulate.py.

Stats are pooled over player-hands (made / opportunities), as the population values in training.

## Largest relative gaps

```
                                          sim   real  sim - real  ratio
sizing: allin_rate                     0.0421 0.0288      0.0132 1.4591
flow: all-in share of bets/raises      0.0421 0.0288      0.0132 1.4591
actions turn, facing a bet: bet/raise  0.0835 0.1105     -0.0269 0.7561
flow: hands reaching showdown          0.1336 0.1662     -0.0327 0.8035
stats: limp                            0.0801 0.0959     -0.0158 0.8354
actions river, facing a bet: bet/raise 0.0824 0.0961     -0.0137 0.8573
flow: WTSD (showdown | saw flop)       0.2686 0.3108     -0.0422 0.8641
actions preflop, not facing: bet/raise 0.1555 0.1380      0.0175 1.1268
sizing: open_min_rate                  0.0754 0.0830     -0.0076 0.9084
sizing: postflop_raise_mult            3.4014 3.7217     -0.3203 0.9139
```

## All metrics

```
                                             sim   real  sim - real  ratio
stats: vpip                               0.2454 0.2519     -0.0065 0.9742
stats: pfr                                0.1458 0.1435      0.0023 1.0158
stats: threebet                           0.0536 0.0538     -0.0002 0.9958
stats: limp                               0.0801 0.0959     -0.0158 0.8354
stats: fold_to_3bet                       0.5438 0.5125      0.0313 1.0611
stats: cbet                               0.6633 0.6787     -0.0154 0.9773
stats: af                                 2.3168 2.3228     -0.0060 0.9974
sizing: open_mult                         3.4259 3.4171      0.0088 1.0026
sizing: open_min_rate                     0.0754 0.0830     -0.0076 0.9084
sizing: reraise_mult                      3.6750 3.9815     -0.3064 0.9230
sizing: bet_frac                          0.6870 0.6795      0.0076 1.0112
sizing: postflop_raise_mult               3.4014 3.7217     -0.3203 0.9139
sizing: allin_rate                        0.0421 0.0288      0.0132 1.4591
flow: decisions per hand                  8.4513 8.5523     -0.1010 0.9882
flow: hands reaching the flop             0.4462 0.4748     -0.0286 0.9398
flow: hands reaching showdown             0.1336 0.1662     -0.0327 0.8035
flow: saw flop (per player-hand)          0.1754 0.1882     -0.0128 0.9319
flow: WTSD (showdown | saw flop)          0.2686 0.3108     -0.0422 0.8641
flow: all-in share of bets/raises         0.0421 0.0288      0.0132 1.4591
actions flop, facing a bet: bet/raise     0.1155 0.1220     -0.0065 0.9466
actions flop, facing a bet: check/call    0.3300 0.3286      0.0014 1.0042
actions flop, facing a bet: fold          0.5545 0.5494      0.0051 1.0093
actions flop, not facing: bet/raise       0.3894 0.3850      0.0044 1.0115
actions flop, not facing: check/call      0.6106 0.6147     -0.0041 0.9934
actions flop, not facing: fold            0.0000 0.0004     -0.0004 0.0000
actions preflop, facing a bet: bet/raise  0.1417 0.1399      0.0018 1.0132
actions preflop, facing a bet: check/call 0.1171 0.1274     -0.0103 0.9191
actions preflop, facing a bet: fold       0.7412 0.7327      0.0085 1.0116
actions preflop, not facing: bet/raise    0.1555 0.1380      0.0175 1.1268
actions preflop, not facing: check/call   0.8445 0.8613     -0.0168 0.9805
actions preflop, not facing: fold         0.0000 0.0007     -0.0007 0.0000
actions river, facing a bet: bet/raise    0.0824 0.0961     -0.0137 0.8573
actions river, facing a bet: check/call   0.3729 0.3456      0.0273 1.0790
actions river, facing a bet: fold         0.5447 0.5583     -0.0136 0.9757
actions river, not facing: bet/raise      0.3819 0.3637      0.0182 1.0502
actions river, not facing: check/call     0.6181 0.6361     -0.0180 0.9717
actions river, not facing: fold           0.0000 0.0002     -0.0002 0.0000
actions turn, facing a bet: bet/raise     0.0835 0.1105     -0.0269 0.7561
actions turn, facing a bet: check/call    0.4103 0.4034      0.0069 1.0170
actions turn, facing a bet: fold          0.5062 0.4862      0.0201 1.0413
actions turn, not facing: bet/raise       0.3820 0.3675      0.0145 1.0395
actions turn, not facing: check/call      0.6180 0.6324     -0.0144 0.9773
actions turn, not facing: fold            0.0000 0.0001     -0.0001 0.0000
```

## Per-player spread (players with >= 200 hands)

Real players differ from each other; the model players are one model whose only individual input is their own history.

```
           players    p10    p50    p90
sim VPIP    6.0000 0.1771 0.2092 0.2365
sim PFR     6.0000 0.1111 0.1356 0.1714
sim AF      6.0000 1.4583 1.8782 2.6786
real VPIP  68.0000 0.1488 0.1817 0.2284
real PFR   68.0000 0.1185 0.1453 0.1866
real AF    68.0000 1.8638 3.0833 5.4500
```

## Do players play to their profile?

Seated profiles grouped by their real VPIP (all their hands in the data). Per group: each stat pooled over the group's simulated hands (sim) vs the same profiles' real rates, weighted by their simulated hands (real). Profiles with few real hands have noisy real rates (and the model sees them shrunk to the population).

```
          seated player-hands   players  VPIP sim  VPIP real  PFR sim  PFR real  limp sim  limp real  3-bet sim  3-bet real  fold to 3-bet sim  fold to 3-bet real  c-bet sim  c-bet real  AF sim  AF real
0%-15%              5482.0000  211.0000    0.1394     0.1276   0.0996    0.0940    0.0321     0.0304     0.0473      0.0473             0.6620              0.5245     0.6688      0.6943  3.0808   4.2578
15%-20%            51699.0000 1865.0000    0.1751     0.1821   0.1372    0.1440    0.0173     0.0201     0.0559      0.0580             0.6162              0.5872     0.6644      0.6779  2.7134   3.2897
20%-25%            59338.0000 2224.0000    0.2048     0.2213   0.1512    0.1675    0.0287     0.0324     0.0560      0.0654             0.5860              0.5747     0.6687      0.6831  2.6931   3.2397
25%-35%            28837.0000 1056.0000    0.2671     0.2901   0.1542    0.1698    0.0890     0.0998     0.0498      0.0579             0.5112              0.4519     0.6496      0.6465  2.2574   2.7235
35%-50%            18921.0000  748.0000    0.3858     0.4143   0.1452    0.1535    0.2359     0.2639     0.0474      0.0495             0.3886              0.3431     0.6609      0.6491  1.9921   2.4328
50%-101%           11417.0000  436.0000    0.5388     0.6112   0.1583    0.1796    0.3793     0.4422     0.0550      0.0582             0.3418              0.2587     0.6685      0.7233  2.0104   2.3456
```

## Win rate by position (simulation; zero-sum, no rake)

```
          hands   bb/100     se
position                       
SB        30000 -19.7189 7.6971
BB        30000 -39.6159 7.8662
UTG       30000   9.0212 6.5300
HJ        30000  15.3178 6.9561
CO        30000  13.6932 7.1181
BTN       30000  21.3026 7.5234
```
