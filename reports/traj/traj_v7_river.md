# Latent-card whole-hand policy `models/traj_v7_river`

Data data/processed/traj_full (sites ['ABS', 'ONG', 'PTY']); train 12,000,000 trajectories, val 300,000 (457,630). 11720 steps, 39 min.

## Predictive action log loss on val (P(a_t | x_t, earlier actions of the player this hand))

```
              decisions   rows  traj model  main model  change %
                    all 457630      0.6273      0.6299   -0.4105
                preflop 313436      0.6231      0.6246   -0.2416
preflop, first decision 300000      0.6202      0.6211   -0.1469
         preflop, later  13436      0.6882      0.7031   -2.1097
                   flop  78548      0.6316      0.6354   -0.5991
                   turn  40766      0.6431      0.6484   -0.8123
                  river  24880      0.6410      0.6489   -1.2174
```

## Hand reading on shown val hands (posterior after all the player's actions)

```
{
  "shown trajectories": 18354,
  "mean log prior(true combo)": -6.917813376974044,
  "mean log posterior(true combo)": -5.550309563532003,
  "info gained (nats)": 1.3675038134420412
}
```

## Preflop policy by hand class, first decision (val rows)

```
                spot hand   fold   call  raise
         unopened CO   AA 0.0002 0.0926 0.9072
         unopened CO   KK 0.0002 0.0785 0.9213
         unopened CO   QQ 0.0004 0.0664 0.9332
         unopened CO  AKs 0.0007 0.0656 0.9337
         unopened CO  AKo 0.0010 0.0674 0.9316
         unopened CO  JTs 0.0482 0.1725 0.7793
         unopened CO   77 0.0116 0.1501 0.8384
         unopened CO  54s 0.3395 0.1867 0.4738
         unopened CO  K9o 0.7717 0.1121 0.1162
         unopened CO  72o 0.9785 0.0194 0.0021
        unopened BTN   AA 0.0001 0.0773 0.9226
        unopened BTN   KK 0.0002 0.0661 0.9338
        unopened BTN   QQ 0.0003 0.0564 0.9433
        unopened BTN  AKs 0.0005 0.0563 0.9432
        unopened BTN  AKo 0.0007 0.0579 0.9414
        unopened BTN  JTs 0.0306 0.1617 0.8077
        unopened BTN   77 0.0077 0.1323 0.8600
        unopened BTN  54s 0.2448 0.1926 0.5626
        unopened BTN  K9o 0.5001 0.1160 0.3839
        unopened BTN  72o 0.9848 0.0063 0.0089
facing 1 raise (any)   AA 0.0016 0.1571 0.8413
facing 1 raise (any)   KK 0.0028 0.1496 0.8476
facing 1 raise (any)   QQ 0.0065 0.2004 0.7931
facing 1 raise (any)  AKs 0.0120 0.2222 0.7658
facing 1 raise (any)  AKo 0.0195 0.2505 0.7299
facing 1 raise (any)  JTs 0.2698 0.6207 0.1095
facing 1 raise (any)   77 0.0913 0.7525 0.1562
facing 1 raise (any)  54s 0.5813 0.3702 0.0485
facing 1 raise (any)  K9o 0.8587 0.1266 0.0147
facing 1 raise (any)  72o 0.9910 0.0082 0.0008
    facing 2+ raises   AA 0.0374 0.2908 0.6718
    facing 2+ raises   KK 0.0697 0.2711 0.6592
    facing 2+ raises   QQ 0.1514 0.3185 0.5301
    facing 2+ raises  AKs 0.2111 0.2917 0.4972
    facing 2+ raises  AKo 0.2874 0.2764 0.4362
    facing 2+ raises  JTs 0.8563 0.1306 0.0132
    facing 2+ raises   77 0.7113 0.2405 0.0482
    facing 2+ raises  54s 0.9554 0.0415 0.0032
    facing 2+ raises  K9o 0.9847 0.0134 0.0018
    facing 2+ raises  72o 0.9991 0.0008 0.0001
```

## Training

```
 step  train  mono  river_mono    val     min
 7000 1.3989   0.0      0.0000 1.2754 26.9511
 7500 1.4066   0.0      0.0000 1.2755 28.1869
 8000 1.4044   0.0      0.0001 1.2754 29.4121
 8500 1.4053   0.0      0.0000 1.2754 30.6223
 9000 1.4078   0.0      0.0001 1.2752 31.8488
 9500 1.4022   0.0      0.0000 1.2754 33.0590
10000 1.4064   0.0      0.0000 1.2753 34.2856
10500 1.3880   0.0      0.0000 1.2752 35.5011
11000 1.4191   0.0      0.0000 1.2752 36.7142
11500 1.3838   0.0      0.0000 1.2752 37.9297
```
