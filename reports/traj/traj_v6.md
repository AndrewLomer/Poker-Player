# Latent-card whole-hand policy `models/traj_v6`

Data data/processed/traj_full (sites ['ABS', 'ONG', 'PTY']); train 47,368,766 trajectories, val 300,000 (457,630). 92526 steps, 221 min.

## Predictive action log loss on val (P(a_t | x_t, earlier actions of the player this hand))

```
              decisions   rows  traj model  main model  change %
                    all 457630      0.6275      0.6299   -0.3839
                preflop 313436      0.6233      0.6246   -0.2114
preflop, first decision 300000      0.6203      0.6211   -0.1261
         preflop, later  13436      0.6897      0.7031   -1.8946
                   flop  78548      0.6317      0.6354   -0.5849
                   turn  40766      0.6433      0.6484   -0.7805
                  river  24880      0.6410      0.6489   -1.2043
```

## Hand reading on shown val hands (posterior after all the player's actions)

```
{
  "shown trajectories": 18354,
  "mean log prior(true combo)": -6.917813376974044,
  "mean log posterior(true combo)": -5.551438273564655,
  "info gained (nats)": 1.3663751034093887
}
```

## Preflop policy by hand class, first decision (val rows)

```
                spot hand   fold   call  raise
         unopened CO   AA 0.0004 0.1013 0.8983
         unopened CO   KK 0.0006 0.0832 0.9162
         unopened CO   QQ 0.0008 0.0678 0.9314
         unopened CO  AKs 0.0012 0.0666 0.9322
         unopened CO  AKo 0.0024 0.0664 0.9313
         unopened CO  JTs 0.0526 0.1711 0.7763
         unopened CO   77 0.0165 0.1492 0.8343
         unopened CO  54s 0.3588 0.1869 0.4543
         unopened CO  K9o 0.7747 0.1099 0.1154
         unopened CO  72o 0.9785 0.0195 0.0020
        unopened BTN   AA 0.0002 0.0800 0.9198
        unopened BTN   KK 0.0003 0.0668 0.9329
        unopened BTN   QQ 0.0005 0.0562 0.9434
        unopened BTN  AKs 0.0007 0.0554 0.9439
        unopened BTN  AKo 0.0016 0.0559 0.9425
        unopened BTN  JTs 0.0320 0.1609 0.8071
        unopened BTN   77 0.0108 0.1307 0.8584
        unopened BTN  54s 0.2533 0.1945 0.5521
        unopened BTN  K9o 0.5098 0.1140 0.3762
        unopened BTN  72o 0.9849 0.0064 0.0087
facing 1 raise (any)   AA 0.0029 0.1697 0.8274
facing 1 raise (any)   KK 0.0050 0.1549 0.8402
facing 1 raise (any)   QQ 0.0095 0.2096 0.7809
facing 1 raise (any)  AKs 0.0138 0.2278 0.7584
facing 1 raise (any)  AKo 0.0286 0.2451 0.7263
facing 1 raise (any)  JTs 0.2654 0.6352 0.0994
facing 1 raise (any)   77 0.0982 0.7372 0.1646
facing 1 raise (any)  54s 0.5772 0.3751 0.0477
facing 1 raise (any)  K9o 0.8635 0.1235 0.0129
facing 1 raise (any)  72o 0.9905 0.0085 0.0010
    facing 2+ raises   AA 0.0508 0.3148 0.6344
    facing 2+ raises   KK 0.0879 0.2722 0.6398
    facing 2+ raises   QQ 0.1673 0.3263 0.5064
    facing 2+ raises  AKs 0.2067 0.3033 0.4899
    facing 2+ raises  AKo 0.3175 0.2760 0.4065
    facing 2+ raises  JTs 0.8705 0.1171 0.0124
    facing 2+ raises   77 0.7382 0.2127 0.0490
    facing 2+ raises  54s 0.9558 0.0409 0.0033
    facing 2+ raises  K9o 0.9854 0.0127 0.0018
    facing 2+ raises  72o 0.9990 0.0009 0.0001
```

## Training

```
 step  train  mono    val      min
88000 1.3984   0.0 1.2755 210.2452
88500 1.3857   0.0 1.2755 211.3782
89000 1.3955   0.0 1.2755 212.5146
89500 1.4000   0.0 1.2756 213.6393
90000 1.3868   0.0 1.2755 214.7728
90500 1.3936   0.0 1.2755 215.9045
91000 1.3951   0.0 1.2755 217.0327
91500 1.3900   0.0 1.2755 218.1759
92000 1.3846   0.0 1.2755 219.2994
92500 1.3898   0.0 1.2755 220.4251
```
