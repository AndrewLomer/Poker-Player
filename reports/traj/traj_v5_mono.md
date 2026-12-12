# Latent-card whole-hand policy `models/traj_v5_mono`

Data data/processed/traj_full (sites ['ABS', 'ONG', 'PTY']); train 12,000,000 trajectories, val 300,000 (458,659). 11720 steps, 33 min.

## Predictive action log loss on val (P(a_t | x_t, earlier actions of the player this hand))

```
              decisions   rows  traj model  main model  change %
                    all 458659      0.6279      0.6301   -0.3539
                preflop 313553      0.6244      0.6254   -0.1653
preflop, first decision 300000      0.6216      0.6223   -0.1181
         preflop, later  13553      0.6864      0.6941   -1.1033
                   flop  78616      0.6312      0.6345   -0.5190
                   turn  41176      0.6426      0.6479   -0.8182
                  river  25314      0.6365      0.6452   -1.3562
```

## Hand reading on shown val hands (posterior after all the player's actions)

```
{
  "shown trajectories": 18475,
  "mean log prior(true combo)": -6.918305265635696,
  "mean log posterior(true combo)": -5.54955277966227,
  "info gained (nats)": 1.3687524859734252
}
```

## Preflop policy by hand class, first decision (val rows)

```
                spot hand   fold   call  raise
         unopened CO   AA 0.0004 0.0986 0.9010
         unopened CO   KK 0.0006 0.0822 0.9171
         unopened CO   QQ 0.0009 0.0674 0.9317
         unopened CO  AKs 0.0013 0.0633 0.9354
         unopened CO  AKo 0.0024 0.0602 0.9374
         unopened CO  JTs 0.0577 0.1646 0.7777
         unopened CO   77 0.0167 0.1421 0.8412
         unopened CO  54s 0.3602 0.1734 0.4664
         unopened CO  K9o 0.7934 0.0974 0.1091
         unopened CO  72o 0.9938 0.0042 0.0020
        unopened BTN   AA 0.0002 0.0810 0.9188
        unopened BTN   KK 0.0004 0.0679 0.9317
        unopened BTN   QQ 0.0005 0.0563 0.9431
        unopened BTN  AKs 0.0008 0.0536 0.9457
        unopened BTN  AKo 0.0014 0.0514 0.9472
        unopened BTN  JTs 0.0374 0.1629 0.7997
        unopened BTN   77 0.0113 0.1298 0.8589
        unopened BTN  54s 0.2553 0.1922 0.5526
        unopened BTN  K9o 0.5239 0.1112 0.3648
        unopened BTN  72o 0.9849 0.0056 0.0095
facing 1 raise (any)   AA 0.0028 0.1809 0.8163
facing 1 raise (any)   KK 0.0048 0.1687 0.8265
facing 1 raise (any)   QQ 0.0092 0.2161 0.7748
facing 1 raise (any)  AKs 0.0132 0.2174 0.7694
facing 1 raise (any)  AKo 0.0265 0.2388 0.7347
facing 1 raise (any)  JTs 0.2869 0.6115 0.1017
facing 1 raise (any)   77 0.1028 0.7413 0.1559
facing 1 raise (any)  54s 0.5824 0.3680 0.0496
facing 1 raise (any)  K9o 0.8609 0.1254 0.0137
facing 1 raise (any)  72o 0.9908 0.0084 0.0008
    facing 2+ raises   AA 0.0419 0.3361 0.6220
    facing 2+ raises   KK 0.0729 0.3122 0.6149
    facing 2+ raises   QQ 0.1530 0.3306 0.5164
    facing 2+ raises  AKs 0.2041 0.2789 0.5170
    facing 2+ raises  AKo 0.3195 0.2627 0.4178
    facing 2+ raises  JTs 0.8809 0.1083 0.0109
    facing 2+ raises   77 0.7536 0.1985 0.0479
    facing 2+ raises  54s 0.9596 0.0375 0.0030
    facing 2+ raises  K9o 0.9850 0.0130 0.0020
    facing 2+ raises  72o 0.9989 0.0009 0.0002
```

## Training

```
 step  train  mono  river_mono    val     min
 7000 1.4207   0.0         0.0 1.2879 21.3862
 7500 1.4104   0.0         0.0 1.2881 22.5581
 8000 1.4080   0.0         0.0 1.2880 23.7314
 8500 1.3983   0.0         0.0 1.2879 24.9043
 9000 1.4013   0.0         0.0 1.2879 26.0725
 9500 1.4093   0.0         0.0 1.2878 27.2415
10000 1.4077   0.0         0.0 1.2879 28.4112
10500 1.4022   0.0         0.0 1.2878 29.5806
11000 1.4066   0.0         0.0 1.2878 30.7489
11500 1.4026   0.0         0.0 1.2878 31.9214
```
