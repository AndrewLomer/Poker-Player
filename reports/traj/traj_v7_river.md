# Latent-card whole-hand policy `models/traj_v7_river`

Data data/processed/traj_full (sites ['ABS', 'ONG', 'PTY']); train 12,000,000 trajectories, val 300,000 (458,659). 11720 steps, 33 min.

## Predictive action log loss on val (P(a_t | x_t, earlier actions of the player this hand))

```
              decisions   rows  traj model  main model  change %
                    all 458659      0.6279      0.6301   -0.3510
                preflop 313553      0.6244      0.6254   -0.1691
preflop, first decision 300000      0.6216      0.6223   -0.1205
         preflop, later  13553      0.6862      0.6941   -1.1330
                   flop  78616      0.6312      0.6345   -0.5186
                   turn  41176      0.6428      0.6479   -0.7983
                  river  25314      0.6369      0.6452   -1.2935
```

## Hand reading on shown val hands (posterior after all the player's actions)

```
{
  "shown trajectories": 18475,
  "mean log prior(true combo)": -6.918305265635696,
  "mean log posterior(true combo)": -5.55196557799276,
  "info gained (nats)": 1.366339687642935
}
```

## Preflop policy by hand class, first decision (val rows)

```
                spot hand   fold   call  raise
         unopened CO   AA 0.0002 0.1006 0.8992
         unopened CO   KK 0.0004 0.0822 0.9174
         unopened CO   QQ 0.0005 0.0669 0.9326
         unopened CO  AKs 0.0010 0.0643 0.9347
         unopened CO  AKo 0.0017 0.0619 0.9364
         unopened CO  JTs 0.0553 0.1641 0.7806
         unopened CO   77 0.0152 0.1422 0.8427
         unopened CO  54s 0.3540 0.1727 0.4733
         unopened CO  K9o 0.7920 0.0972 0.1108
         unopened CO  72o 0.9941 0.0040 0.0019
        unopened BTN   AA 0.0001 0.0829 0.9170
        unopened BTN   KK 0.0002 0.0682 0.9316
        unopened BTN   QQ 0.0003 0.0560 0.9436
        unopened BTN  AKs 0.0006 0.0543 0.9451
        unopened BTN  AKo 0.0010 0.0528 0.9462
        unopened BTN  JTs 0.0362 0.1626 0.8013
        unopened BTN   77 0.0101 0.1308 0.8591
        unopened BTN  54s 0.2535 0.1915 0.5550
        unopened BTN  K9o 0.5200 0.1107 0.3693
        unopened BTN  72o 0.9858 0.0054 0.0088
facing 1 raise (any)   AA 0.0024 0.1832 0.8144
facing 1 raise (any)   KK 0.0045 0.1681 0.8273
facing 1 raise (any)   QQ 0.0083 0.2178 0.7738
facing 1 raise (any)  AKs 0.0145 0.2171 0.7684
facing 1 raise (any)  AKo 0.0266 0.2392 0.7342
facing 1 raise (any)  JTs 0.2851 0.6143 0.1007
facing 1 raise (any)   77 0.1015 0.7424 0.1560
facing 1 raise (any)  54s 0.5824 0.3689 0.0487
facing 1 raise (any)  K9o 0.8611 0.1253 0.0136
facing 1 raise (any)  72o 0.9911 0.0081 0.0008
    facing 2+ raises   AA 0.0624 0.3270 0.6106
    facing 2+ raises   KK 0.1040 0.3010 0.5950
    facing 2+ raises   QQ 0.1717 0.3202 0.5082
    facing 2+ raises  AKs 0.2402 0.2602 0.4996
    facing 2+ raises  AKo 0.3409 0.2437 0.4154
    facing 2+ raises  JTs 0.8763 0.1126 0.0112
    facing 2+ raises   77 0.7508 0.2022 0.0470
    facing 2+ raises  54s 0.9574 0.0395 0.0030
    facing 2+ raises  K9o 0.9848 0.0132 0.0020
    facing 2+ raises  72o 0.9990 0.0009 0.0002
```

## Training

```
 step  train  mono  river_mono    val     min
 7000 1.4206   0.0      0.0000 1.2880 20.9023
 7500 1.4101   0.0      0.0000 1.2882 22.0863
 8000 1.4080   0.0      0.0001 1.2881 23.2662
 8500 1.3983   0.0      0.0000 1.2880 24.4505
 9000 1.4015   0.0      0.0000 1.2880 25.6253
 9500 1.4095   0.0      0.0000 1.2879 26.8054
10000 1.4079   0.0      0.0000 1.2880 27.9904
10500 1.4025   0.0      0.0000 1.2878 29.1766
11000 1.4068   0.0      0.0001 1.2879 30.3597
11500 1.4029   0.0      0.0001 1.2879 31.5455
```
