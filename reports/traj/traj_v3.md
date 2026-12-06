# Latent-card whole-hand policy `models/traj_v3`

Data data/processed/traj_v1 (sites ['ABS', 'ONG', 'PTY']); train 8,000,000 trajectories (12,732,698 decisions), val 300,000 (454,861). 23439 steps, 57 min.

## Predictive action log loss on val (P(a_t | x_t, earlier actions of the player this hand))

```
              decisions   rows  traj model  main model  change %
                    all 454861      0.6257      0.6270   -0.2032
                preflop 313325      0.6207      0.6214   -0.1167
preflop, first decision 300000      0.6177      0.6180   -0.0477
         preflop, later  13325      0.6870      0.6974   -1.4927
                   flop  77098      0.6307      0.6321   -0.2267
                   turn  39832      0.6449      0.6480   -0.4719
                  river  24606      0.6438      0.6487   -0.7531
```

## Hand reading on shown val hands (posterior after all the player's actions)

```
{
  "shown trajectories": 17957,
  "mean log prior(true combo)": -6.9174628521171,
  "mean log posterior(true combo)": -5.568589944154906,
  "info gained (nats)": 1.3488729079621946
}
```

## Preflop policy by hand class, first decision (val rows)

```
                spot hand   fold   call  raise
         unopened CO   AA 0.0001 0.0990 0.9010
         unopened CO   KK 0.0001 0.0811 0.9188
         unopened CO   QQ 0.0002 0.0661 0.9337
         unopened CO  AKs 0.0006 0.0623 0.9371
         unopened CO  AKo 0.0009 0.0675 0.9316
         unopened CO  JTs 0.0455 0.1745 0.7800
         unopened CO   77 0.0092 0.1444 0.8464
         unopened CO  54s 0.3441 0.2029 0.4531
         unopened CO  K9o 0.7781 0.1050 0.1169
         unopened CO  72o 0.9780 0.0197 0.0023
        unopened BTN   AA 0.0000 0.0764 0.9236
        unopened BTN   KK 0.0001 0.0625 0.9374
        unopened BTN   QQ 0.0001 0.0513 0.9486
        unopened BTN  AKs 0.0004 0.0491 0.9505
        unopened BTN  AKo 0.0005 0.0538 0.9457
        unopened BTN  JTs 0.0283 0.1585 0.8132
        unopened BTN   77 0.0063 0.1270 0.8667
        unopened BTN  54s 0.2169 0.2004 0.5827
        unopened BTN  K9o 0.5266 0.1053 0.3681
        unopened BTN  72o 0.9820 0.0071 0.0109
facing 1 raise (any)   AA 0.0008 0.1793 0.8199
facing 1 raise (any)   KK 0.0018 0.1673 0.8309
facing 1 raise (any)   QQ 0.0050 0.2227 0.7723
facing 1 raise (any)  AKs 0.0180 0.2298 0.7522
facing 1 raise (any)  AKo 0.0263 0.2486 0.7251
facing 1 raise (any)  JTs 0.2826 0.6145 0.1029
facing 1 raise (any)   77 0.0805 0.7670 0.1525
facing 1 raise (any)  54s 0.5802 0.3813 0.0385
facing 1 raise (any)  K9o 0.8536 0.1333 0.0131
facing 1 raise (any)  72o 0.9905 0.0088 0.0007
    facing 2+ raises   AA 0.0286 0.3102 0.6612
    facing 2+ raises   KK 0.0578 0.2923 0.6499
    facing 2+ raises   QQ 0.1266 0.3354 0.5380
    facing 2+ raises  AKs 0.2842 0.2814 0.4344
    facing 2+ raises  AKo 0.3339 0.2682 0.3980
    facing 2+ raises  JTs 0.8869 0.1001 0.0129
    facing 2+ raises   77 0.7130 0.2357 0.0513
    facing 2+ raises  54s 0.9599 0.0370 0.0030
    facing 2+ raises  K9o 0.9855 0.0128 0.0018
    facing 2+ raises  72o 0.9993 0.0005 0.0001
```

## Training

```
 step  train    val     min
18500 1.4020 1.3123 45.9705
19000 1.4041 1.3120 47.0425
19500 1.3900 1.3123 48.1690
20000 1.3966 1.3122 49.2942
20500 1.3992 1.3121 50.4103
21000 1.3939 1.3121 51.5124
21500 1.4020 1.3122 52.6375
22000 1.4079 1.3121 53.7673
22500 1.4111 1.3120 54.8951
23000 1.4126 1.3121 56.0239
```
