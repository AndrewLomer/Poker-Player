# Simulation: ABS 100NLH, 6 model players per table

Players: 8,380 real-player profiles from data/processed/profiles_v1/ABS_100NLH_6max (real stats as their starting history, real session lengths).

Stacks: each profile's own real starting stacks, drawn every hand. Stack bb p5/p25/p50/p75/p95: sim 35/79/123/200/312, real 34/78/121/199/309.

30,000 hands on 128 tables (298,305 decisions, 14 min), seed 0. Metrics on 30,000 hands (first 0 per table left out). Real: 17,161 hands with 6 players dealt from 60 sampled decisions_v2 files. Raises the table could not play (made calls): 0. Built by scripts/simulate.py.

Stats are pooled over player-hands (made / opportunities), as the population values in training.

## Largest relative gaps

```
                                          sim   real  sim - real  ratio
sizing: allin_rate                     0.0354 0.0326      0.0028 1.0873
flow: all-in share of bets/raises      0.0354 0.0326      0.0028 1.0873
sizing: postflop_raise_mult            3.3253 3.6141     -0.2887 0.9201
actions river, facing a bet: bet/raise 0.0827 0.0879     -0.0052 0.9412
actions flop, facing a bet: bet/raise  0.0920 0.0976     -0.0056 0.9426
actions preflop, not facing: bet/raise 0.1331 0.1260      0.0071 1.0562
stats: limp                            0.1719 0.1806     -0.0086 0.9522
flow: hands reaching showdown          0.1989 0.2072     -0.0083 0.9601
stats: fold_to_3bet                    0.4472 0.4635     -0.0163 0.9649
sizing: bet_frac                       0.6713 0.6486      0.0226 1.0349
```

## All metrics

```
                                             sim    real  sim - real  ratio
stats: vpip                               0.3013  0.3044     -0.0031 0.9897
stats: pfr                                0.1298  0.1277      0.0021 1.0164
stats: threebet                           0.0409  0.0404      0.0004 1.0108
stats: limp                               0.1719  0.1806     -0.0086 0.9522
stats: fold_to_3bet                       0.4472  0.4635     -0.0163 0.9649
stats: cbet                               0.6395  0.6404     -0.0009 0.9986
stats: af                                 2.2138  2.1819      0.0319 1.0146
sizing: open_mult                         3.5778  3.6257     -0.0479 0.9868
sizing: open_min_rate                     0.0935  0.0949     -0.0014 0.9857
sizing: reraise_mult                      3.3832  3.4602     -0.0770 0.9777
sizing: bet_frac                          0.6713  0.6486      0.0226 1.0349
sizing: postflop_raise_mult               3.3253  3.6141     -0.2887 0.9201
sizing: allin_rate                        0.0354  0.0326      0.0028 1.0873
flow: decisions per hand                  9.9435 10.0442     -0.1007 0.9900
flow: hands reaching the flop             0.6469  0.6550     -0.0081 0.9876
flow: hands reaching showdown             0.1989  0.2072     -0.0083 0.9601
flow: saw flop (per player-hand)          0.2735  0.2775     -0.0040 0.9855
flow: WTSD (showdown | saw flop)          0.2578  0.2670     -0.0093 0.9653
flow: all-in share of bets/raises         0.0354  0.0326      0.0028 1.0873
actions flop, facing a bet: bet/raise     0.0920  0.0976     -0.0056 0.9426
actions flop, facing a bet: check/call    0.3084  0.3180     -0.0096 0.9697
actions flop, facing a bet: fold          0.5996  0.5844      0.0152 1.0261
actions flop, not facing: bet/raise       0.3560  0.3475      0.0085 1.0244
actions flop, not facing: check/call      0.6440  0.6513     -0.0073 0.9888
actions flop, not facing: fold            0.0000  0.0012     -0.0012 0.0000
actions preflop, facing a bet: bet/raise  0.1247  0.1225      0.0022 1.0177
actions preflop, facing a bet: check/call 0.2007  0.2049     -0.0042 0.9794
actions preflop, facing a bet: fold       0.6746  0.6726      0.0021 1.0031
actions preflop, not facing: bet/raise    0.1331  0.1260      0.0071 1.0562
actions preflop, not facing: check/call   0.8669  0.8705     -0.0036 0.9958
actions preflop, not facing: fold         0.0000  0.0035     -0.0035 0.0000
actions river, facing a bet: bet/raise    0.0827  0.0879     -0.0052 0.9412
actions river, facing a bet: check/call   0.3346  0.3376     -0.0030 0.9910
actions river, facing a bet: fold         0.5827  0.5745      0.0082 1.0143
actions river, not facing: bet/raise      0.3571  0.3524      0.0047 1.0133
actions river, not facing: check/call     0.6429  0.6456     -0.0027 0.9958
actions river, not facing: fold           0.0000  0.0020     -0.0020 0.0000
actions turn, facing a bet: bet/raise     0.0906  0.0900      0.0005 1.0059
actions turn, facing a bet: check/call    0.3976  0.3898      0.0078 1.0200
actions turn, facing a bet: fold          0.5118  0.5201     -0.0084 0.9839
actions turn, not facing: bet/raise       0.3690  0.3595      0.0095 1.0265
actions turn, not facing: check/call      0.6310  0.6401     -0.0090 0.9859
actions turn, not facing: fold            0.0000  0.0005     -0.0005 0.0000
```

## Per-player spread (players with >= 200 hands)

Real players differ from each other; the model players are one model whose only individual input is their own history.

```
           players    p10    p50    p90
sim VPIP    4.0000 0.2096 0.2860 0.4358
sim PFR     4.0000 0.0258 0.0719 0.1300
sim AF      4.0000 1.4779 2.0283 2.4967
real VPIP  87.0000 0.1727 0.2168 0.2882
real PFR   87.0000 0.0906 0.1522 0.1985
real AF    87.0000 1.7636 3.2000 5.5286
```

## Do players play to their profile?

Seated profiles grouped by their real VPIP (all their hands in the data). Per group: each stat pooled over the group's simulated hands (sim) vs the same profiles' real rates, weighted by their simulated hands (real). Profiles with few real hands have noisy real rates (and the model sees them shrunk to the population).

```
          seated player-hands   players  VPIP sim  VPIP real  PFR sim  PFR real  limp sim  limp real  3-bet sim  3-bet real  fold to 3-bet sim  fold to 3-bet real  c-bet sim  c-bet real  AF sim  AF real
0%-15%              2397.0000  282.0000    0.1852     0.1338   0.0897    0.0736    0.0983     0.0595     0.0338      0.0202             0.4483              0.5118     0.6506      0.5883  2.4138   2.6867
15%-20%            23532.0000 1049.0000    0.1931     0.1850   0.1317    0.1352    0.0460     0.0345     0.0447      0.0424             0.5895              0.5932     0.6508      0.6581  3.1225   3.5624
20%-25%            42282.0000 1707.0000    0.2262     0.2222   0.1422    0.1500    0.0667     0.0564     0.0467      0.0511             0.5359              0.5439     0.6463      0.6567  2.6348   3.1270
25%-35%            51002.0000 2195.0000    0.2872     0.2918   0.1235    0.1340    0.1647     0.1616     0.0376      0.0427             0.4811              0.4462     0.6387      0.6446  2.2684   2.8027
35%-50%            39619.0000 1984.0000    0.3853     0.4173   0.1220    0.1329    0.2806     0.3041     0.0361      0.0376             0.3357              0.2922     0.6260      0.6524  2.0126   2.3548
50%-101%           18597.0000 1152.0000    0.4833     0.5949   0.1387    0.1718    0.3685     0.4434     0.0442      0.0574             0.2424              0.2100     0.6394      0.6529  1.9139   2.3742
```

## Win rate by position (simulation; zero-sum, no rake)

```
          hands   bb/100     se
position                       
SB        30000 -24.1908 6.0837
BB        30000 -30.8994 6.7030
UTG       30000   1.2806 5.7626
HJ        30000  14.1145 6.1352
CO        30000  11.2050 6.2042
BTN       30000  28.4901 6.6389
```
