# Latent-card whole-hand policy `models/traj_v4`

Data data/processed/traj_full (sites ['ABS', 'ONG', 'PTY']); train 47,369,391 trajectories, val 300,000 (458,659). 92528 steps, 233 min.

## Predictive action log loss on val (P(a_t | x_t, earlier actions of the player this hand))

```
              decisions   rows  traj model  main model  change %
                    all 458659      0.6279      0.6301   -0.3496
                preflop 313553      0.6244      0.6254   -0.1648
preflop, first decision 300000      0.6216      0.6223   -0.1172
         preflop, later  13553      0.6864      0.6941   -1.1097
                   flop  78616      0.6312      0.6345   -0.5101
                   turn  41176      0.6426      0.6479   -0.8201
                  river  25314      0.6368      0.6452   -1.3091
```

## Hand reading on shown val hands (posterior after all the player's actions)

```
{
  "shown trajectories": 18475,
  "mean log prior(true combo)": -6.918305265635696,
  "mean log posterior(true combo)": -5.548951065808091,
  "info gained (nats)": 1.3693541998276046
}
```

## Preflop policy by hand class, first decision (val rows)

```
                spot hand   fold   call  raise
         unopened CO   AA 0.0067 0.0971 0.8962
         unopened CO   KK 0.0036 0.0788 0.9176
         unopened CO   QQ 0.0023 0.0635 0.9342
         unopened CO  AKs 0.0063 0.0635 0.9302
         unopened CO  AKo 0.0060 0.0603 0.9336
         unopened CO  JTs 0.0498 0.1623 0.7879
         unopened CO   77 0.0152 0.1367 0.8481
         unopened CO  54s 0.3764 0.1721 0.4515
         unopened CO  K9o 0.7910 0.0981 0.1109
         unopened CO  72o 0.9934 0.0044 0.0022
        unopened BTN   AA 0.0051 0.0809 0.9140
        unopened BTN   KK 0.0028 0.0657 0.9315
        unopened BTN   QQ 0.0018 0.0538 0.9444
        unopened BTN  AKs 0.0046 0.0541 0.9412
        unopened BTN  AKo 0.0044 0.0519 0.9437
        unopened BTN  JTs 0.0333 0.1609 0.8058
        unopened BTN   77 0.0105 0.1252 0.8643
        unopened BTN  54s 0.2682 0.1932 0.5386
        unopened BTN  K9o 0.5217 0.1121 0.3662
        unopened BTN  72o 0.9835 0.0059 0.0106
facing 1 raise (any)   AA 0.0266 0.1633 0.8101
facing 1 raise (any)   KK 0.0174 0.1520 0.8306
facing 1 raise (any)   QQ 0.0168 0.2030 0.7802
facing 1 raise (any)  AKs 0.0354 0.2040 0.7607
facing 1 raise (any)  AKo 0.0419 0.2307 0.7274
facing 1 raise (any)  JTs 0.2602 0.6352 0.1046
facing 1 raise (any)   77 0.0971 0.7491 0.1538
facing 1 raise (any)  54s 0.5669 0.3836 0.0495
facing 1 raise (any)  K9o 0.8598 0.1261 0.0141
facing 1 raise (any)  72o 0.9904 0.0087 0.0009
    facing 2+ raises   AA 0.1539 0.2847 0.5614
    facing 2+ raises   KK 0.1103 0.2881 0.6016
    facing 2+ raises   QQ 0.1537 0.3315 0.5148
    facing 2+ raises  AKs 0.2568 0.2610 0.4822
    facing 2+ raises  AKo 0.3148 0.2643 0.4209
    facing 2+ raises  JTs 0.8666 0.1209 0.0126
    facing 2+ raises   77 0.7325 0.2185 0.0489
    facing 2+ raises  54s 0.9536 0.0428 0.0037
    facing 2+ raises  K9o 0.9852 0.0127 0.0021
    facing 2+ raises  72o 0.9988 0.0010 0.0002
```

## Training

```
 step  train  mono  river_mono    val      min
88000 1.3801   0.0         0.0 1.2878 221.6484
88500 1.3886   0.0         0.0 1.2878 222.8379
89000 1.3833   0.0         0.0 1.2878 224.0356
89500 1.3954   0.0         0.0 1.2878 225.2364
90000 1.3899   0.0         0.0 1.2878 226.4300
90500 1.3874   0.0         0.0 1.2878 227.6186
91000 1.3850   0.0         0.0 1.2878 228.8094
91500 1.3870   0.0         0.0 1.2878 230.0061
92000 1.3932   0.0         0.0 1.2878 231.2113
92500 1.3778   0.0         0.0 1.2878 232.4039
```
