# Simulation: ONG 200NLH, 5 model players per table

Players: 6,591 real-player profiles from data/processed/profiles_v1/ONG_200NLH_5max (real stats as their starting history, real session lengths).

Stacks: each profile's own real starting stacks, drawn every hand. Stack bb p5/p25/p50/p75/p95: sim 25/79/102/133/240, real 25/78/102/133/239.

30,000 hands on 128 tables (238,219 decisions, 10 min), seed 0. Metrics on 30,000 hands (first 0 per table left out). Real: 32,256 hands with 5 players dealt from 60 sampled decisions_v2 files. Raises the table could not play (made calls): 0. Built by scripts/simulate.py.

Stats are pooled over player-hands (made / opportunities), as the population values in training.

## Largest relative gaps

```
                                           sim   real  sim - real  ratio
actions preflop, not facing: bet/raise  0.1790 0.1657      0.0133 1.0801
actions river, facing a bet: check/call 0.3514 0.3809     -0.0295 0.9226
stats: limp                             0.1200 0.1295     -0.0095 0.9270
actions river, facing a bet: bet/raise  0.0824 0.0778      0.0047 1.0602
sizing: allin_rate                      0.0511 0.0483      0.0028 1.0588
flow: all-in share of bets/raises       0.0511 0.0483      0.0028 1.0588
actions river, facing a bet: fold       0.5662 0.5414      0.0248 1.0458
actions flop, facing a bet: bet/raise   0.1063 0.1105     -0.0042 0.9621
stats: cbet                             0.6288 0.6453     -0.0165 0.9745
actions turn, facing a bet: fold        0.4758 0.4647      0.0111 1.0239
```

## All metrics

```
                                             sim   real  sim - real  ratio
stats: vpip                               0.3101 0.3087      0.0014 1.0045
stats: pfr                                0.1668 0.1639      0.0029 1.0179
stats: threebet                           0.0574 0.0583     -0.0009 0.9843
stats: limp                               0.1200 0.1295     -0.0095 0.9270
stats: fold_to_3bet                       0.4592 0.4620     -0.0028 0.9940
stats: cbet                               0.6288 0.6453     -0.0165 0.9745
stats: af                                 2.2128 2.1709      0.0418 1.0193
sizing: open_mult                         3.3823 3.3901     -0.0079 0.9977
sizing: open_min_rate                     0.1020 0.1038     -0.0019 0.9821
sizing: reraise_mult                      3.3122 3.2799      0.0323 1.0098
sizing: bet_frac                          0.6644 0.6637      0.0007 1.0011
sizing: postflop_raise_mult               3.1646 3.1975     -0.0329 0.9897
sizing: allin_rate                        0.0511 0.0483      0.0028 1.0588
flow: decisions per hand                  7.9406 7.9143      0.0263 1.0033
flow: hands reaching the flop             0.5301 0.5246      0.0055 1.0105
flow: hands reaching showdown             0.1817 0.1835     -0.0018 0.9904
flow: saw flop (per player-hand)          0.2529 0.2510      0.0019 1.0077
flow: WTSD (showdown | saw flop)          0.3060 0.3122     -0.0061 0.9803
flow: all-in share of bets/raises         0.0511 0.0483      0.0028 1.0588
actions flop, facing a bet: bet/raise     0.1063 0.1105     -0.0042 0.9621
actions flop, facing a bet: check/call    0.3454 0.3458     -0.0004 0.9989
actions flop, facing a bet: fold          0.5483 0.5438      0.0046 1.0084
actions flop, not facing: bet/raise       0.3667 0.3731     -0.0064 0.9830
actions flop, not facing: check/call      0.6333 0.6260      0.0072 1.0115
actions flop, not facing: fold            0.0000 0.0009     -0.0009 0.0000
actions preflop, facing a bet: bet/raise  0.1603 0.1577      0.0025 1.0160
actions preflop, facing a bet: check/call 0.1705 0.1710     -0.0005 0.9971
actions preflop, facing a bet: fold       0.6692 0.6712     -0.0020 0.9970
actions preflop, not facing: bet/raise    0.1790 0.1657      0.0133 1.0801
actions preflop, not facing: check/call   0.8210 0.8316     -0.0106 0.9872
actions preflop, not facing: fold         0.0000 0.0027     -0.0027 0.0000
actions river, facing a bet: bet/raise    0.0824 0.0778      0.0047 1.0602
actions river, facing a bet: check/call   0.3514 0.3809     -0.0295 0.9226
actions river, facing a bet: fold         0.5662 0.5414      0.0248 1.0458
actions river, not facing: bet/raise      0.3616 0.3618     -0.0001 0.9996
actions river, not facing: check/call     0.6384 0.6366      0.0017 1.0027
actions river, not facing: fold           0.0000 0.0016     -0.0016 0.0000
actions turn, facing a bet: bet/raise     0.0947 0.0966     -0.0019 0.9806
actions turn, facing a bet: check/call    0.4295 0.4387     -0.0092 0.9790
actions turn, facing a bet: fold          0.4758 0.4647      0.0111 1.0239
actions turn, not facing: bet/raise       0.3603 0.3669     -0.0066 0.9820
actions turn, not facing: check/call      0.6397 0.6327      0.0071 1.0111
actions turn, not facing: fold            0.0000 0.0005     -0.0005 0.0000
```

## Per-player spread (players with >= 200 hands)

Real players differ from each other; the model players are one model whose only individual input is their own history.

```
           players    p10    p50    p90
sim VPIP   16.0000 0.1918 0.2458 0.3825
sim PFR    16.0000 0.0939 0.1638 0.1984
sim AF     16.0000 1.4778 2.6458 4.7250
real VPIP 173.0000 0.1823 0.2294 0.3147
real PFR  173.0000 0.1237 0.1671 0.2153
real AF   172.0000 1.6781 2.8000 5.2450
```

## Do players play to their profile?

Seated profiles grouped by their real VPIP (all their hands in the data). Per group: each stat pooled over the group's simulated hands (sim) vs the same profiles' real rates, weighted by their simulated hands (real). Profiles with few real hands have noisy real rates (and the model sees them shrunk to the population).

```
          seated player-hands   players  VPIP sim  VPIP real  PFR sim  PFR real  limp sim  limp real  3-bet sim  3-bet real  fold to 3-bet sim  fold to 3-bet real  c-bet sim  c-bet real  AF sim  AF real
0%-15%               294.0000   18.0000    0.1701     0.1443   0.1190    0.0980    0.0169     0.0378     0.0490      0.0379             1.0000              0.5829     0.5000      0.6148  2.5714   3.0024
15%-20%            12374.0000  500.0000    0.1861     0.1826   0.1425    0.1398    0.0184     0.0199     0.0545      0.0517             0.5498              0.5465     0.6358      0.6558  2.9094   3.0652
20%-25%            43172.0000 2027.0000    0.2213     0.2258   0.1670    0.1695    0.0247     0.0303     0.0588      0.0613             0.5615              0.5535     0.6303      0.6440  2.7763   2.9157
25%-35%            42748.0000 1934.0000    0.2729     0.2870   0.1731    0.1844    0.0698     0.0754     0.0616      0.0658             0.4820              0.4711     0.6305      0.6395  2.4257   2.6936
35%-50%            28456.0000 1241.0000    0.3982     0.4160   0.1592    0.1626    0.2220     0.2499     0.0511      0.0503             0.3565              0.3298     0.6010      0.6310  1.9530   2.2380
50%-101%           18585.0000  842.0000    0.5524     0.6000   0.1804    0.1888    0.3715     0.4170     0.0569      0.0573             0.2773              0.2175     0.6536      0.6638  1.9574   2.2092
```

## Win rate by position (simulation; zero-sum, no rake)

```
          hands   bb/100     se
position                       
SB        30000 -26.5230 5.9888
BB        30000 -26.9956 5.8821
HJ        30000  10.9635 5.4543
CO        30000  14.7354 5.8789
BTN       30000  27.8198 5.9598
```
