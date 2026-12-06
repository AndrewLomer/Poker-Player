# Latent-card whole-hand policy `models/traj_v2`

Data data/processed/traj_v1 (sites ['ABS', 'ONG', 'PTY']); train 8,000,000 trajectories (12,732,698 decisions), val 300,000 (454,861). 23439 steps, 58 min.

## Predictive action log loss on val (P(a_t | x_t, earlier actions of the player this hand))

```
              decisions   rows  traj model  main model  change %
                    all 454861      0.6293      0.6270    0.3593
                preflop 313325      0.6220      0.6214    0.1033
preflop, first decision 300000      0.6190      0.6180    0.1608
         preflop, later  13325      0.6902      0.6974   -1.0429
                   flop  77098      0.6358      0.6321    0.5912
                   turn  39832      0.6533      0.6480    0.8222
                  river  24606      0.6619      0.6487    2.0257
```

## Hand reading on shown val hands (posterior after all the player's actions)

```
{
  "shown trajectories": 17957,
  "mean log prior(true combo)": -6.9174628521171,
  "mean log posterior(true combo)": -5.7419379412905505,
  "info gained (nats)": 1.1755249108265495
}
```

## Preflop policy by hand class, first decision (val rows)

```
                spot hand   fold   call  raise
         unopened CO   AA 0.0000 0.0944 0.9056
         unopened CO   KK 0.0001 0.0783 0.9216
         unopened CO   QQ 0.0001 0.0685 0.9313
         unopened CO  AKs 0.0007 0.0612 0.9381
         unopened CO  AKo 0.0011 0.0665 0.9323
         unopened CO  JTs 0.0618 0.1670 0.7712
         unopened CO   77 0.0150 0.1463 0.8387
         unopened CO  54s 0.3401 0.1860 0.4739
         unopened CO  K9o 0.7793 0.1032 0.1175
         unopened CO  72o 0.9773 0.0207 0.0020
        unopened BTN   AA 0.0000 0.0776 0.9224
        unopened BTN   KK 0.0000 0.0642 0.9358
        unopened BTN   QQ 0.0001 0.0561 0.9438
        unopened BTN  AKs 0.0004 0.0504 0.9492
        unopened BTN  AKo 0.0007 0.0549 0.9444
        unopened BTN  JTs 0.0371 0.1516 0.8113
        unopened BTN   77 0.0092 0.1299 0.8609
        unopened BTN  54s 0.1872 0.1780 0.6348
        unopened BTN  K9o 0.5470 0.1012 0.3518
        unopened BTN  72o 0.9817 0.0089 0.0094
facing 1 raise (any)   AA 0.0003 0.1862 0.8136
facing 1 raise (any)   KK 0.0012 0.1771 0.8218
facing 1 raise (any)   QQ 0.0034 0.2177 0.7789
facing 1 raise (any)  AKs 0.0173 0.2354 0.7473
facing 1 raise (any)  AKo 0.0249 0.2418 0.7334
facing 1 raise (any)  JTs 0.3220 0.5700 0.1080
facing 1 raise (any)   77 0.0938 0.7606 0.1457
facing 1 raise (any)  54s 0.6199 0.3398 0.0403
facing 1 raise (any)  K9o 0.8485 0.1387 0.0128
facing 1 raise (any)  72o 0.9887 0.0108 0.0005
    facing 2+ raises   AA 0.0168 0.2724 0.7108
    facing 2+ raises   KK 0.0583 0.2681 0.6735
    facing 2+ raises   QQ 0.1255 0.3091 0.5653
    facing 2+ raises  AKs 0.3048 0.2515 0.4437
    facing 2+ raises  AKo 0.3754 0.2331 0.3916
    facing 2+ raises  JTs 0.8773 0.1055 0.0172
    facing 2+ raises   77 0.6786 0.2691 0.0523
    facing 2+ raises  54s 0.9546 0.0405 0.0049
    facing 2+ raises  K9o 0.9857 0.0127 0.0016
    facing 2+ raises  72o 0.9996 0.0004 0.0001
```

## Training

```
 step  train    val     min
18500 1.4341 1.3446 46.3709
19000 1.4560 1.3409 47.5056
19500 1.4411 1.3529 48.6378
20000 1.4387 1.3425 49.7678
20500 1.4521 1.3301 50.9058
21000 1.4636 1.3431 52.0343
21500 1.4512 1.3383 53.1641
22000 1.4572 1.3425 54.2989
22500 1.4592 1.3496 55.4330
23000 1.4656 1.3424 56.5674
```
