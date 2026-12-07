# Latent-card whole-hand policy `models/syn_full`

Data data/processed/traj_abs_full (sites ['ABS']); train 4,817,044 trajectories, val 52,028 (88,675). 14115 steps, 45 min.

## Predictive action log loss on val (P(a_t | x_t, earlier actions of the player this hand))

```
              decisions  rows  traj model  main model  change %
                    all 88675      0.6503      0.6518   -0.2297
                preflop 54634      0.6640      0.6652   -0.1832
preflop, first decision 52028      0.6640      0.6648   -0.1289
         preflop, later  2606      0.6635      0.6719   -1.2556
                   flop 18462      0.6203      0.6216   -0.2061
                   turn  9660      0.6417      0.6426   -0.1362
                  river  5919      0.6314      0.6372   -0.9031
```

## Hand reading on shown val hands (posterior after all the player's actions)

```
{
  "shown trajectories": 3887,
  "mean log prior(true combo)": -6.899828649652872,
  "mean log posterior(true combo)": -5.7252138535958625,
  "info gained (nats)": 1.17461479605701
}
```

## Preflop policy by hand class, first decision (val rows)

```
                spot hand   fold   call  raise
         unopened CO   AA 0.0001 0.1052 0.8947
         unopened CO   KK 0.0001 0.0821 0.9178
         unopened CO   QQ 0.0002 0.0798 0.9200
         unopened CO  AKs 0.0008 0.0833 0.9159
         unopened CO  AKo 0.0011 0.0900 0.9089
         unopened CO  JTs 0.0471 0.3135 0.6394
         unopened CO   77 0.0107 0.2812 0.7080
         unopened CO  54s 0.3255 0.3620 0.3125
         unopened CO  K9o 0.6735 0.1854 0.1410
         unopened CO  72o 0.9660 0.0304 0.0036
        unopened BTN   AA 0.0000 0.0784 0.9216
        unopened BTN   KK 0.0001 0.0606 0.9393
        unopened BTN   QQ 0.0001 0.0598 0.9401
        unopened BTN  AKs 0.0006 0.0648 0.9346
        unopened BTN  AKo 0.0008 0.0700 0.9293
        unopened BTN  JTs 0.0262 0.2968 0.6770
        unopened BTN   77 0.0071 0.2554 0.7374
        unopened BTN  54s 0.1811 0.3815 0.4374
        unopened BTN  K9o 0.5097 0.2059 0.2844
        unopened BTN  72o 0.9840 0.0091 0.0069
facing 1 raise (any)   AA 0.0012 0.2011 0.7977
facing 1 raise (any)   KK 0.0024 0.2199 0.7777
facing 1 raise (any)   QQ 0.0054 0.2943 0.7003
facing 1 raise (any)  AKs 0.0258 0.4045 0.5697
facing 1 raise (any)  AKo 0.0316 0.3980 0.5704
facing 1 raise (any)  JTs 0.2614 0.6283 0.1102
facing 1 raise (any)   77 0.0921 0.7570 0.1509
facing 1 raise (any)  54s 0.5174 0.4498 0.0329
facing 1 raise (any)  K9o 0.7691 0.2109 0.0200
facing 1 raise (any)  72o 0.9840 0.0153 0.0008
    facing 2+ raises   AA 0.0390 0.2702 0.6908
    facing 2+ raises   KK 0.0724 0.3166 0.6111
    facing 2+ raises   QQ 0.1393 0.3888 0.4719
    facing 2+ raises  AKs 0.3901 0.3525 0.2574
    facing 2+ raises  AKo 0.4317 0.3233 0.2450
    facing 2+ raises  JTs 0.8426 0.1408 0.0165
    facing 2+ raises   77 0.6487 0.3089 0.0424
    facing 2+ raises  54s 0.9388 0.0571 0.0040
    facing 2+ raises  K9o 0.9814 0.0170 0.0016
    facing 2+ raises  72o 0.9991 0.0008 0.0001
```

## Training

```
 step  train  mono  river_mono    val     min
 9500 1.5111   0.0         0.0 1.5372 31.7349
10000 1.5016   0.0         0.0 1.5327 33.1853
10500 1.4969   0.0         0.0 1.5332 34.6624
11000 1.5081   0.0         0.0 1.5330 36.1528
11500 1.5067   0.0         0.0 1.5325 37.6114
12000 1.5001   0.0         0.0 1.5323 39.1025
12500 1.5105   0.0         0.0 1.5322 40.5771
13000 1.5086   0.0         0.0 1.5321 42.0408
13500 1.5036   0.0         0.0 1.5320 43.5241
14000 1.5049   0.0         0.0 1.5319 44.9993
```
