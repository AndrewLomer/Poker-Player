# Simulation: ABS 100NLH, 6 model players per table

Players: 8,506 real-player profiles from data/processed/profiles_v1/ABS_100NLH_6max (real stats as their starting history, real session lengths).

Stacks: each profile's own real starting stacks, drawn every hand. Stack bb p5/p25/p50/p75/p95: sim 34/78/121/199/309, real 34/78/121/199/309.

30,000 hands on 128 tables (300,738 decisions, 15 min), seed 0. Metrics on 30,000 hands (first 0 per table left out). Real: 90,384 hands with 6 players dealt from 600 sampled decisions_v2 files. Raises the table could not play (made calls): 0. Built by scripts/simulate.py.

Stats are pooled over player-hands (made / opportunities), as the population values in training.

## Largest relative gaps

```
                                          sim   real  sim - real  ratio
sizing: allin_rate                     0.0358 0.0329      0.0029 1.0876
flow: all-in share of bets/raises      0.0358 0.0329      0.0029 1.0876
actions river, facing a bet: bet/raise 0.0823 0.0867     -0.0043 0.9503
sizing: postflop_raise_mult            3.4315 3.5717     -0.1402 0.9608
sizing: reraise_mult                   3.3571 3.4872     -0.1301 0.9627
flow: WTSD (showdown | saw flop)       0.2615 0.2716     -0.0101 0.9629
actions flop, facing a bet: bet/raise  0.0929 0.0965     -0.0035 0.9633
flow: hands reaching showdown          0.2038 0.2116     -0.0078 0.9634
actions turn, facing a bet: bet/raise  0.0916 0.0947     -0.0031 0.9673
actions flop, facing a bet: check/call 0.3087 0.3183     -0.0095 0.9700
```

## All metrics

```
                                              sim    real  sim - real  ratio
stats: vpip                                0.3030  0.3014      0.0016 1.0052
stats: pfr                                 0.1283  0.1287     -0.0004 0.9967
stats: threebet                            0.0399  0.0410     -0.0011 0.9720
stats: limp                                0.1759  0.1721      0.0038 1.0222
stats: fold_to_3bet                        0.4480  0.4490     -0.0009 0.9979
stats: cbet                                0.6418  0.6421     -0.0003 0.9996
stats: af                                  2.1785  2.1588      0.0197 1.0091
sizing: open_mult                          3.5622  3.6276     -0.0654 0.9820
sizing: open_min_rate                      0.1019  0.0995      0.0024 1.0242
sizing: reraise_mult                       3.3571  3.4872     -0.1301 0.9627
sizing: bet_frac                           0.6619  0.6477      0.0142 1.0220
sizing: postflop_raise_mult                3.4315  3.5717     -0.1402 0.9608
sizing: allin_rate                         0.0358  0.0329      0.0029 1.0876
flow: decisions per hand                  10.0246 10.0519     -0.0273 0.9973
flow: hands reaching the flop              0.6535  0.6531      0.0004 1.0006
flow: hands reaching showdown              0.2038  0.2116     -0.0078 0.9634
flow: saw flop (per player-hand)           0.2777  0.2772      0.0004 1.0016
flow: WTSD (showdown | saw flop)           0.2615  0.2716     -0.0101 0.9629
flow: all-in share of bets/raises          0.0358  0.0329      0.0029 1.0876
actions flop, facing a bet: bet/raise      0.0929  0.0965     -0.0035 0.9633
actions flop, facing a bet: check/call     0.3087  0.3183     -0.0095 0.9700
actions flop, facing a bet: fold           0.5983  0.5853      0.0131 1.0224
actions flop, not facing: bet/raise        0.3550  0.3466      0.0084 1.0244
actions flop, not facing: check/call       0.6450  0.6522     -0.0072 0.9890
actions flop, not facing: fold             0.0000  0.0012     -0.0012 0.0000
actions preflop, facing a bet: bet/raise   0.1231  0.1232     -0.0001 0.9991
actions preflop, facing a bet: check/call  0.2044  0.2014      0.0030 1.0147
actions preflop, facing a bet: fold        0.6726  0.6754     -0.0028 0.9958
actions preflop, not facing: bet/raise     0.1282  0.1308     -0.0026 0.9802
actions preflop, not facing: check/call    0.8718  0.8663      0.0055 1.0064
actions preflop, not facing: fold          0.0000  0.0029     -0.0029 0.0000
actions river, facing a bet: bet/raise     0.0823  0.0867     -0.0043 0.9503
actions river, facing a bet: check/call    0.3484  0.3507     -0.0022 0.9936
actions river, facing a bet: fold          0.5692  0.5627      0.0066 1.0117
actions river, not facing: bet/raise       0.3535  0.3534      0.0001 1.0003
actions river, not facing: check/call      0.6465  0.6451      0.0014 1.0022
actions river, not facing: fold            0.0000  0.0015     -0.0015 0.0000
actions turn, facing a bet: bet/raise      0.0916  0.0947     -0.0031 0.9673
actions turn, facing a bet: check/call     0.4027  0.3934      0.0093 1.0236
actions turn, facing a bet: fold           0.5058  0.5119     -0.0062 0.9879
actions turn, not facing: bet/raise        0.3648  0.3597      0.0051 1.0141
actions turn, not facing: check/call       0.6352  0.6398     -0.0046 0.9929
actions turn, not facing: fold             0.0000  0.0005     -0.0005 0.0000
```

## Per-player spread (players with >= 200 hands)

Real players differ from each other; the model players are one model whose only individual input is their own history.

```
           players    p10    p50    p90
sim VPIP    5.0000 0.1777 0.1951 0.4168
sim PFR     5.0000 0.0987 0.1144 0.1572
sim AF      5.0000 1.4231 3.2500 8.0667
real VPIP 472.0000 0.1816 0.2732 0.4683
real PFR  472.0000 0.0568 0.1292 0.1970
real AF   472.0000 1.3174 2.3868 4.3788
```

## Do players play to their profile?

Seated profiles grouped by their real VPIP (all their hands in the data). Per group: each stat pooled over the group's simulated hands (sim) vs the same profiles' real rates, weighted by their simulated hands (real). Profiles with few real hands have noisy real rates (and the model sees them shrunk to the population).

```
          seated player-hands   players  VPIP sim  VPIP real  PFR sim  PFR real  limp sim  limp real  3-bet sim  3-bet real  fold to 3-bet sim  fold to 3-bet real  c-bet sim  c-bet real  AF sim  AF real
0%-15%              2876.0000  324.0000    0.2034     0.1331   0.0932    0.0734    0.1101     0.0560     0.0295      0.0204             0.3704              0.5351     0.6695      0.6289  2.7417   3.3329
15%-20%            26936.0000 1114.0000    0.1984     0.1853   0.1292    0.1367    0.0541     0.0325     0.0392      0.0439             0.5873              0.5971     0.6544      0.6525  2.9625   3.6076
20%-25%            43729.0000 1860.0000    0.2255     0.2220   0.1382    0.1457    0.0684     0.0603     0.0455      0.0493             0.5072              0.5413     0.6415      0.6491  2.5629   3.0218
25%-35%            48980.0000 2219.0000    0.2934     0.2929   0.1209    0.1337    0.1782     0.1616     0.0373      0.0421             0.4969              0.4313     0.6389      0.6353  2.1091   2.7624
35%-50%            36592.0000 1879.0000    0.3981     0.4147   0.1194    0.1313    0.3011     0.2996     0.0369      0.0362             0.3254              0.2982     0.6487      0.6568  1.9818   2.4056
50%-101%           18420.0000 1102.0000    0.4921     0.5896   0.1458    0.1715    0.3630     0.4303     0.0425      0.0581             0.2534              0.2460     0.6216      0.6592  1.9845   2.2347
```

## Win rate by position (simulation; zero-sum, no rake)

```
          hands   bb/100     se
position                       
SB        30000 -26.8587 6.3877
BB        30000 -28.7953 6.7016
UTG       30000  -2.2263 6.1786
HJ        30000  16.1727 5.9978
CO        30000  17.8938 6.1999
BTN       30000  23.8138 6.7851
```
