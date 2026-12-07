# Latent-card whole-hand policy `models/syn_hide_naive`

Data data/processed/traj_abs_hide (sites ['ABS']); train 4,817,044 trajectories, val 52,028 (88,675). 14115 steps, 46 min.

## Predictive action log loss on val (P(a_t | x_t, earlier actions of the player this hand))

```
              decisions  rows  traj model  main model  change %
                    all 88675      0.6504      0.6518   -0.2110
                preflop 54634      0.6640      0.6652   -0.1738
preflop, first decision 52028      0.6640      0.6648   -0.1189
         preflop, later  2606      0.6635      0.6719   -1.2586
                   flop 18462      0.6203      0.6216   -0.2008
                   turn  9660      0.6423      0.6426   -0.0400
                  river  5919      0.6315      0.6372   -0.8822
```

## Hand reading on shown val hands (posterior after all the player's actions)

```
{
  "shown trajectories": 2787,
  "mean log prior(true combo)": -6.940669731636992,
  "mean log posterior(true combo)": -5.736384574683456,
  "info gained (nats)": 1.2042851569535358
}
```

## Preflop policy by hand class, first decision (val rows)

```
                spot hand   fold   call  raise
         unopened CO   AA 0.0001 0.1038 0.8961
         unopened CO   KK 0.0001 0.0804 0.9195
         unopened CO   QQ 0.0002 0.0811 0.9187
         unopened CO  AKs 0.0011 0.0847 0.9143
         unopened CO  AKo 0.0013 0.0895 0.9092
         unopened CO  JTs 0.0535 0.3023 0.6442
         unopened CO   77 0.0112 0.2803 0.7085
         unopened CO  54s 0.3313 0.3439 0.3249
         unopened CO  K9o 0.6637 0.1902 0.1461
         unopened CO  72o 0.9654 0.0305 0.0041
        unopened BTN   AA 0.0001 0.0762 0.9237
        unopened BTN   KK 0.0001 0.0584 0.9416
        unopened BTN   QQ 0.0001 0.0597 0.9402
        unopened BTN  AKs 0.0007 0.0642 0.9351
        unopened BTN  AKo 0.0009 0.0676 0.9315
        unopened BTN  JTs 0.0287 0.2827 0.6886
        unopened BTN   77 0.0069 0.2506 0.7425
        unopened BTN  54s 0.1853 0.3626 0.4521
        unopened BTN  K9o 0.5017 0.2106 0.2877
        unopened BTN  72o 0.9823 0.0108 0.0069
facing 1 raise (any)   AA 0.0014 0.2248 0.7739
facing 1 raise (any)   KK 0.0025 0.2382 0.7593
facing 1 raise (any)   QQ 0.0051 0.3011 0.6938
facing 1 raise (any)  AKs 0.0293 0.4177 0.5530
facing 1 raise (any)  AKo 0.0336 0.4076 0.5588
facing 1 raise (any)  JTs 0.2725 0.6085 0.1190
facing 1 raise (any)   77 0.0858 0.7518 0.1624
facing 1 raise (any)  54s 0.5232 0.4417 0.0351
facing 1 raise (any)  K9o 0.7651 0.2151 0.0199
facing 1 raise (any)  72o 0.9829 0.0164 0.0007
    facing 2+ raises   AA 0.0471 0.3012 0.6516
    facing 2+ raises   KK 0.0790 0.3353 0.5857
    facing 2+ raises   QQ 0.1369 0.3924 0.4707
    facing 2+ raises  AKs 0.4198 0.3428 0.2374
    facing 2+ raises  AKo 0.4481 0.3208 0.2311
    facing 2+ raises  JTs 0.8463 0.1364 0.0174
    facing 2+ raises   77 0.6257 0.3249 0.0494
    facing 2+ raises  54s 0.9393 0.0563 0.0043
    facing 2+ raises  K9o 0.9815 0.0170 0.0015
    facing 2+ raises  72o 0.9991 0.0008 0.0001
```

## Training

```
 step  train  mono  river_mono    val     min
 9500 1.3960   0.0         0.0 1.4177 32.0042
10000 1.3848   0.0         0.0 1.4128 33.4912
10500 1.3835   0.0         0.0 1.4137 34.9657
11000 1.3991   0.0         0.0 1.4132 36.4103
11500 1.3931   0.0         0.0 1.4128 37.8430
12000 1.3861   0.0         0.0 1.4125 39.2778
12500 1.3937   0.0         0.0 1.4122 40.7092
13000 1.3974   0.0         0.0 1.4123 42.1938
13500 1.3910   0.0         0.0 1.4122 43.7191
14000 1.3939   0.0         0.0 1.4122 45.2092
```
