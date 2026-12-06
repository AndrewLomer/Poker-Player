# Latent-card whole-hand policy `models/traj_v5_mono`

Data data/processed/traj_full (sites ['ABS', 'ONG', 'PTY']); train 12,000,000 trajectories, val 300,000 (457,630). 11720 steps, 33 min.

## Predictive action log loss on val (P(a_t | x_t, earlier actions of the player this hand))

```
              decisions   rows  traj model  main model  change %
                    all 457630      0.6273      0.6299   -0.4059
                preflop 313436      0.6232      0.6246   -0.2311
preflop, first decision 300000      0.6202      0.6211   -0.1391
         preflop, later  13436      0.6887      0.7031   -2.0461
                   flop  78548      0.6316      0.6354   -0.6019
                   turn  40766      0.6430      0.6484   -0.8200
                  river  24880      0.6408      0.6489   -1.2422
```

## Hand reading on shown val hands (posterior after all the player's actions)

```
{
  "shown trajectories": 18354,
  "mean log prior(true combo)": -6.917813376974044,
  "mean log posterior(true combo)": -5.549453346895161,
  "info gained (nats)": 1.3683600300788827
}
```

## Preflop policy by hand class, first decision (val rows)

```
                spot hand   fold   call  raise
         unopened CO   AA 0.0002 0.0934 0.9064
         unopened CO   KK 0.0003 0.0771 0.9225
         unopened CO   QQ 0.0005 0.0658 0.9337
         unopened CO  AKs 0.0008 0.0637 0.9355
         unopened CO  AKo 0.0014 0.0659 0.9328
         unopened CO  JTs 0.0508 0.1739 0.7753
         unopened CO   77 0.0116 0.1500 0.8384
         unopened CO  54s 0.3403 0.1870 0.4727
         unopened CO  K9o 0.7737 0.1114 0.1148
         unopened CO  72o 0.9786 0.0193 0.0021
        unopened BTN   AA 0.0002 0.0778 0.9221
        unopened BTN   KK 0.0003 0.0648 0.9350
        unopened BTN   QQ 0.0004 0.0558 0.9438
        unopened BTN  AKs 0.0006 0.0546 0.9448
        unopened BTN  AKo 0.0010 0.0565 0.9425
        unopened BTN  JTs 0.0321 0.1632 0.8047
        unopened BTN   77 0.0077 0.1319 0.8604
        unopened BTN  54s 0.2432 0.1925 0.5643
        unopened BTN  K9o 0.5066 0.1151 0.3783
        unopened BTN  72o 0.9848 0.0062 0.0090
facing 1 raise (any)   AA 0.0020 0.1601 0.8379
facing 1 raise (any)   KK 0.0033 0.1483 0.8484
facing 1 raise (any)   QQ 0.0070 0.2019 0.7911
facing 1 raise (any)  AKs 0.0122 0.2172 0.7706
facing 1 raise (any)  AKo 0.0213 0.2487 0.7300
facing 1 raise (any)  JTs 0.2705 0.6214 0.1081
facing 1 raise (any)   77 0.0913 0.7535 0.1552
facing 1 raise (any)  54s 0.5845 0.3677 0.0478
facing 1 raise (any)  K9o 0.8590 0.1263 0.0147
facing 1 raise (any)  72o 0.9913 0.0079 0.0008
    facing 2+ raises   AA 0.0302 0.2944 0.6753
    facing 2+ raises   KK 0.0563 0.2815 0.6623
    facing 2+ raises   QQ 0.1355 0.3363 0.5282
    facing 2+ raises  AKs 0.1811 0.3070 0.5119
    facing 2+ raises  AKo 0.2675 0.2922 0.4403
    facing 2+ raises  JTs 0.8613 0.1261 0.0126
    facing 2+ raises   77 0.7215 0.2312 0.0473
    facing 2+ raises  54s 0.9575 0.0394 0.0031
    facing 2+ raises  K9o 0.9845 0.0136 0.0019
    facing 2+ raises  72o 0.9991 0.0008 0.0001
```

## Training

```
 step  train  mono    val     min
 7000 1.3992   0.0 1.2754 21.3867
 7500 1.4068   0.0 1.2756 22.5889
 8000 1.4044   0.0 1.2755 23.7873
 8500 1.4053   0.0 1.2754 24.9793
 9000 1.4077   0.0 1.2753 26.1760
 9500 1.4022   0.0 1.2754 27.3689
10000 1.4063   0.0 1.2753 28.5797
10500 1.3880   0.0 1.2752 29.7792
11000 1.4189   0.0 1.2752 30.9783
11500 1.3835   0.0 1.2753 32.1769
```
