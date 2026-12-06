# Latent-card whole-hand policy `models/traj_v4`

Data data/processed/traj_full (sites ['ABS', 'ONG', 'PTY']); train 47,368,766 trajectories, val 300,000 (457,630). 92526 steps, 213 min.

## Predictive action log loss on val (P(a_t | x_t, earlier actions of the player this hand))

```
              decisions   rows  traj model  main model  change %
                    all 457630      0.6274      0.6299   -0.3991
                preflop 313436      0.6232      0.6246   -0.2243
preflop, first decision 300000      0.6203      0.6211   -0.1343
         preflop, later  13436      0.6890      0.7031   -2.0001
                   flop  78548      0.6316      0.6354   -0.5949
                   turn  40766      0.6430      0.6484   -0.8258
                  river  24880      0.6410      0.6489   -1.2153
```

## Hand reading on shown val hands (posterior after all the player's actions)

```
{
  "shown trajectories": 18354,
  "mean log prior(true combo)": -6.917813376974044,
  "mean log posterior(true combo)": -5.549553056233223,
  "info gained (nats)": 1.3682603207408206
}
```

## Preflop policy by hand class, first decision (val rows)

```
                spot hand   fold   call  raise
         unopened CO   AA 0.0049 0.1015 0.8936
         unopened CO   KK 0.0028 0.0811 0.9161
         unopened CO   QQ 0.0019 0.0670 0.9311
         unopened CO  AKs 0.0053 0.0662 0.9285
         unopened CO  AKo 0.0056 0.0660 0.9284
         unopened CO  JTs 0.0502 0.1728 0.7770
         unopened CO   77 0.0145 0.1492 0.8363
         unopened CO  54s 0.3381 0.1878 0.4742
         unopened CO  K9o 0.7817 0.1106 0.1077
         unopened CO  72o 0.9779 0.0195 0.0025
        unopened BTN   AA 0.0040 0.0828 0.9132
        unopened BTN   KK 0.0023 0.0666 0.9311
        unopened BTN   QQ 0.0016 0.0555 0.9430
        unopened BTN  AKs 0.0042 0.0557 0.9401
        unopened BTN  AKo 0.0045 0.0555 0.9400
        unopened BTN  JTs 0.0304 0.1613 0.8083
        unopened BTN   77 0.0094 0.1302 0.8604
        unopened BTN  54s 0.2331 0.1952 0.5717
        unopened BTN  K9o 0.5099 0.1154 0.3747
        unopened BTN  72o 0.9816 0.0065 0.0119
facing 1 raise (any)   AA 0.0215 0.1684 0.8101
facing 1 raise (any)   KK 0.0139 0.1530 0.8331
facing 1 raise (any)   QQ 0.0145 0.1982 0.7873
facing 1 raise (any)  AKs 0.0346 0.2150 0.7504
facing 1 raise (any)  AKo 0.0425 0.2411 0.7164
facing 1 raise (any)  JTs 0.2590 0.6333 0.1078
facing 1 raise (any)   77 0.0987 0.7457 0.1556
facing 1 raise (any)  54s 0.5662 0.3831 0.0507
facing 1 raise (any)  K9o 0.8629 0.1227 0.0144
facing 1 raise (any)  72o 0.9905 0.0084 0.0010
    facing 2+ raises   AA 0.1366 0.2781 0.5853
    facing 2+ raises   KK 0.1006 0.2782 0.6212
    facing 2+ raises   QQ 0.1523 0.3356 0.5122
    facing 2+ raises  AKs 0.2427 0.2900 0.4673
    facing 2+ raises  AKo 0.2920 0.2833 0.4246
    facing 2+ raises  JTs 0.8593 0.1277 0.0130
    facing 2+ raises   77 0.7411 0.2124 0.0465
    facing 2+ raises  54s 0.9538 0.0427 0.0036
    facing 2+ raises  K9o 0.9853 0.0129 0.0018
    facing 2+ raises  72o 0.9988 0.0010 0.0002
```

## Training

```
 step  train    val      min
88000 1.3983 1.2753 202.6732
88500 1.3857 1.2753 203.7090
89000 1.3953 1.2753 204.7534
89500 1.3997 1.2753 205.8950
90000 1.3867 1.2753 207.0099
90500 1.3934 1.2753 208.0853
91000 1.3949 1.2753 209.0852
91500 1.3896 1.2753 210.2069
92000 1.3850 1.2753 211.2823
92500 1.3899 1.2753 212.3487
```
