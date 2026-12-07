# Latent-card whole-hand policy `models/syn_full_s1`

Data data/processed/traj_abs_full (sites ['ABS']); train 4,817,044 trajectories, val 52,028 (88,675). 14115 steps, 42 min.

## Predictive action log loss on val (P(a_t | x_t, earlier actions of the player this hand))

```
              decisions  rows  traj model  main model  change %
                    all 88675      0.6504      0.6518   -0.2029
                preflop 54634      0.6641      0.6652   -0.1538
preflop, first decision 52028      0.6642      0.6648   -0.0940
         preflop, later  2606      0.6630      0.6719   -1.3344
                   flop 18462      0.6203      0.6216   -0.2047
                   turn  9660      0.6418      0.6426   -0.1214
                  river  5919      0.6320      0.6372   -0.8055
```

## Hand reading on shown val hands (posterior after all the player's actions)

```
{
  "shown trajectories": 3887,
  "mean log prior(true combo)": -6.899828649652872,
  "mean log posterior(true combo)": -5.723666744395335,
  "info gained (nats)": 1.176161905257537
}
```

## Preflop policy by hand class, first decision (val rows)

```
                spot hand   fold   call  raise
         unopened CO   AA 0.0001 0.1049 0.8951
         unopened CO   KK 0.0001 0.0893 0.9106
         unopened CO   QQ 0.0002 0.0829 0.9169
         unopened CO  AKs 0.0005 0.0873 0.9122
         unopened CO  AKo 0.0010 0.0984 0.9007
         unopened CO  JTs 0.0481 0.3340 0.6179
         unopened CO   77 0.0094 0.2915 0.6990
         unopened CO  54s 0.3429 0.3633 0.2937
         unopened CO  K9o 0.6735 0.1894 0.1371
         unopened CO  72o 0.9623 0.0337 0.0040
        unopened BTN   AA 0.0001 0.0826 0.9173
        unopened BTN   KK 0.0001 0.0702 0.9298
        unopened BTN   QQ 0.0001 0.0658 0.9340
        unopened BTN  AKs 0.0004 0.0703 0.9294
        unopened BTN  AKo 0.0007 0.0794 0.9198
        unopened BTN  JTs 0.0261 0.3174 0.6565
        unopened BTN   77 0.0061 0.2640 0.7299
        unopened BTN  54s 0.1955 0.3853 0.4192
        unopened BTN  K9o 0.5114 0.2121 0.2765
        unopened BTN  72o 0.9785 0.0133 0.0082
facing 1 raise (any)   AA 0.0016 0.2079 0.7905
facing 1 raise (any)   KK 0.0021 0.2242 0.7736
facing 1 raise (any)   QQ 0.0056 0.2984 0.6960
facing 1 raise (any)  AKs 0.0170 0.3786 0.6044
facing 1 raise (any)  AKo 0.0330 0.3775 0.5895
facing 1 raise (any)  JTs 0.2626 0.6421 0.0954
facing 1 raise (any)   77 0.0867 0.7579 0.1554
facing 1 raise (any)  54s 0.5225 0.4483 0.0292
facing 1 raise (any)  K9o 0.7687 0.2125 0.0188
facing 1 raise (any)  72o 0.9776 0.0215 0.0009
    facing 2+ raises   AA 0.0492 0.2925 0.6584
    facing 2+ raises   KK 0.0643 0.3223 0.6134
    facing 2+ raises   QQ 0.1436 0.3904 0.4660
    facing 2+ raises  AKs 0.3192 0.3790 0.3018
    facing 2+ raises  AKo 0.4553 0.3029 0.2418
    facing 2+ raises  JTs 0.8481 0.1382 0.0138
    facing 2+ raises   77 0.6431 0.3141 0.0428
    facing 2+ raises  54s 0.9390 0.0572 0.0038
    facing 2+ raises  K9o 0.9813 0.0170 0.0017
    facing 2+ raises  72o 0.9988 0.0011 0.0001
```

## Training

```
 step  train  mono  river_mono    val     min
 9500 1.4950   0.0         0.0 1.5339 28.9309
10000 1.5070   0.0         0.0 1.5339 30.2502
10500 1.5019   0.0         0.0 1.5337 31.5656
11000 1.4994   0.0         0.0 1.5334 32.8450
11500 1.5160   0.0         0.0 1.5328 34.1862
12000 1.5174   0.0         0.0 1.5323 35.4802
12500 1.4971   0.0         0.0 1.5324 36.8986
13000 1.5166   0.0         0.0 1.5320 38.3255
13500 1.4983   0.0         0.0 1.5321 39.7532
14000 1.4954   0.0         0.0 1.5320 41.1632
```
