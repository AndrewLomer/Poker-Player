# Simulation: PS 100NLH, 6 model players per table

Players: 6,442 real-player profiles from data/processed/profiles_v1/PS_100NLH_6max (real stats as their starting history, real session lengths).

Stacks: each profile's own real starting stacks, drawn every hand. Stack bb p5/p25/p50/p75/p95: sim 20/66/101/125/221, real 20/67/101/125/220.

30,000 hands on 128 tables (268,188 decisions, 11 min), seed 0. Metrics on 30,000 hands (first 0 per table left out). Real: 172,330 hands with 6 players dealt from 600 sampled decisions_v2 files. Raises the table could not play (made calls): 0. Built by scripts/simulate.py.

Stats are pooled over player-hands (made / opportunities), as the population values in training.

## Largest relative gaps

```
                                             sim   real  sim - real  ratio
sizing: allin_rate                        0.0522 0.0470      0.0052 1.1104
flow: all-in share of bets/raises         0.0522 0.0470      0.0052 1.1104
actions preflop, not facing: bet/raise    0.1555 0.1428      0.0127 1.0892
actions river, facing a bet: bet/raise    0.0856 0.0920     -0.0064 0.9305
sizing: open_min_rate                     0.0902 0.0967     -0.0066 0.9320
stats: limp                               0.1043 0.1006      0.0037 1.0369
flow: WTSD (showdown | saw flop)          0.2937 0.3020     -0.0083 0.9725
actions preflop, facing a bet: check/call 0.1429 0.1392      0.0037 1.0265
actions turn, facing a bet: bet/raise     0.1038 0.1063     -0.0025 0.9768
actions flop, not facing: bet/raise       0.3828 0.3754      0.0074 1.0197
```

## All metrics

```
                                             sim   real  sim - real  ratio
stats: vpip                               0.2652 0.2606      0.0046 1.0177
stats: pfr                                0.1439 0.1426      0.0013 1.0094
stats: threebet                           0.0495 0.0500     -0.0006 0.9888
stats: limp                               0.1043 0.1006      0.0037 1.0369
stats: fold_to_3bet                       0.4907 0.4842      0.0065 1.0135
stats: cbet                               0.6487 0.6560     -0.0074 0.9888
stats: af                                 2.2384 2.2242      0.0142 1.0064
sizing: open_mult                         3.3673 3.3523      0.0149 1.0045
sizing: open_min_rate                     0.0902 0.0967     -0.0066 0.9320
sizing: reraise_mult                      3.2739 3.2929     -0.0191 0.9942
sizing: bet_frac                          0.6123 0.6024      0.0099 1.0164
sizing: postflop_raise_mult               3.1087 3.1178     -0.0091 0.9971
sizing: allin_rate                        0.0522 0.0470      0.0052 1.1104
flow: decisions per hand                  8.9396 8.9424     -0.0028 0.9997
flow: hands reaching the flop             0.5244 0.5226      0.0018 1.0034
flow: hands reaching showdown             0.1748 0.1782     -0.0034 0.9812
flow: saw flop (per player-hand)          0.2088 0.2076      0.0012 1.0059
flow: WTSD (showdown | saw flop)          0.2937 0.3020     -0.0083 0.9725
flow: all-in share of bets/raises         0.0522 0.0470      0.0052 1.1104
actions flop, facing a bet: bet/raise     0.1170 0.1168      0.0002 1.0016
actions flop, facing a bet: check/call    0.3311 0.3370     -0.0059 0.9824
actions flop, facing a bet: fold          0.5519 0.5461      0.0057 1.0105
actions flop, not facing: bet/raise       0.3828 0.3754      0.0074 1.0197
actions flop, not facing: check/call      0.6172 0.6240     -0.0068 0.9891
actions flop, not facing: fold            0.0000 0.0006     -0.0006 0.0000
actions preflop, facing a bet: bet/raise  0.1395 0.1386      0.0009 1.0065
actions preflop, facing a bet: check/call 0.1429 0.1392      0.0037 1.0265
actions preflop, facing a bet: fold       0.7176 0.7222     -0.0046 0.9936
actions preflop, not facing: bet/raise    0.1555 0.1428      0.0127 1.0892
actions preflop, not facing: check/call   0.8445 0.8565     -0.0120 0.9860
actions preflop, not facing: fold         0.0000 0.0007     -0.0007 0.0000
actions river, facing a bet: bet/raise    0.0856 0.0920     -0.0064 0.9305
actions river, facing a bet: check/call   0.3767 0.3768     -0.0001 0.9997
actions river, facing a bet: fold         0.5377 0.5312      0.0065 1.0122
actions river, not facing: bet/raise      0.3863 0.3813      0.0050 1.0130
actions river, not facing: check/call     0.6137 0.6177     -0.0040 0.9936
actions river, not facing: fold           0.0000 0.0010     -0.0010 0.0000
actions turn, facing a bet: bet/raise     0.1038 0.1063     -0.0025 0.9768
actions turn, facing a bet: check/call    0.4197 0.4214     -0.0017 0.9959
actions turn, facing a bet: fold          0.4765 0.4723      0.0042 1.0089
actions turn, not facing: bet/raise       0.3766 0.3707      0.0059 1.0159
actions turn, not facing: check/call      0.6234 0.6289     -0.0055 0.9912
actions turn, not facing: fold            0.0000 0.0004     -0.0004 0.0000
```

## Per-player spread (players with >= 200 hands)

Real players differ from each other; the model players are one model whose only individual input is their own history.

```
           players    p10    p50     p90
sim VPIP   11.0000 0.2250 0.2429  0.3750
sim PFR    11.0000 0.1039 0.1538  0.2020
sim AF     11.0000 1.0909 2.5714 10.5000
real VPIP 917.0000 0.1537 0.2062  0.3098
real PFR  917.0000 0.0970 0.1474  0.1981
real AF   915.0000 1.4923 2.6250  5.1927
```

## Do players play to their profile?

Seated profiles grouped by their real VPIP (all their hands in the data). Per group: each stat pooled over the group's simulated hands (sim) vs the same profiles' real rates, weighted by their simulated hands (real). Profiles with few real hands have noisy real rates (and the model sees them shrunk to the population).

```
          seated player-hands   players  VPIP sim  VPIP real  PFR sim  PFR real  limp sim  limp real  3-bet sim  3-bet real  fold to 3-bet sim  fold to 3-bet real  c-bet sim  c-bet real  AF sim  AF real
0%-15%             13156.0000  468.0000    0.1579     0.1337   0.1159    0.1060    0.0269     0.0146     0.0515      0.0486             0.5556              0.5328     0.6168      0.6185  2.4212   3.5122
15%-20%            43601.0000 1466.0000    0.1936     0.1788   0.1384    0.1353    0.0331     0.0236     0.0477      0.0476             0.5781              0.5875     0.6455      0.6577  2.5574   3.2151
20%-25%            46243.0000 1503.0000    0.2229     0.2224   0.1533    0.1619    0.0436     0.0348     0.0531      0.0557             0.5705              0.5395     0.6598      0.6670  2.4823   3.1534
25%-35%            34888.0000 1248.0000    0.3012     0.2937   0.1459    0.1554    0.1400     0.1219     0.0457      0.0529             0.4458              0.4363     0.6297      0.6459  2.1874   2.6539
35%-50%            26734.0000 1083.0000    0.3794     0.4147   0.1455    0.1515    0.2303     0.2588     0.0482      0.0486             0.3326              0.3370     0.6534      0.6585  2.0838   2.4414
50%-101%           11861.0000  664.0000    0.4495     0.5979   0.1498    0.1808    0.3031     0.4147     0.0537      0.0552             0.2707              0.2815     0.6814      0.6540  1.9488   2.4967
```

## Win rate by position (simulation; zero-sum, no rake)

```
          hands   bb/100     se
position                       
SB        30000 -34.3451 5.2887
BB        30000 -37.7362 5.5295
UTG       30000  12.7081 4.6816
HJ        30000   9.9717 4.7272
CO        30000  21.6383 5.0115
BTN       30000  27.7633 5.5902
```
