# Latent-card whole-hand policy `models/traj_v1`

Data data/processed/traj_v1 (sites ['ABS', 'ONG', 'PTY']); train 8,000,000 trajectories (12,732,698 decisions), val 300,000 (454,861). 23439 steps, 54 min.

## Predictive action log loss on val (P(a_t | x_t, earlier actions of the player this hand))

```
              decisions   rows  traj model  main model  change %
                    all 454861      0.6304      0.6270    0.5344
                preflop 313325      0.6223      0.6214    0.1487
preflop, first decision 300000      0.6192      0.6180    0.1871
         preflop, later  13325      0.6931      0.6974   -0.6177
                   flop  77098      0.6388      0.6321    1.0695
                   turn  39832      0.6574      0.6480    1.4489
                  river  24606      0.6625      0.6487    2.1256
```

## Hand reading on shown val hands (posterior after all the player's actions)

```
{
  "shown trajectories": 17957,
  "mean log prior(true combo)": -6.9174628521171,
  "mean log posterior(true combo)": -5.77893455048317,
  "info gained (nats)": 1.1385283016339305
}
```

## Preflop policy by hand class, first decision (val rows)

```
                spot hand   fold   call  raise
         unopened CO   AA 0.0000 0.1040 0.8960
         unopened CO   KK 0.0000 0.0834 0.9166
         unopened CO   QQ 0.0002 0.0653 0.9346
         unopened CO  AKs 0.0005 0.0662 0.9333
         unopened CO  AKo 0.0010 0.0686 0.9304
         unopened CO  JTs 0.0505 0.1782 0.7713
         unopened CO   77 0.0088 0.1420 0.8492
         unopened CO  54s 0.3190 0.1820 0.4990
         unopened CO  K9o 0.7872 0.1033 0.1095
         unopened CO  72o 0.9790 0.0192 0.0019
        unopened BTN   AA 0.0000 0.0802 0.9198
        unopened BTN   KK 0.0000 0.0644 0.9356
        unopened BTN   QQ 0.0001 0.0514 0.9486
        unopened BTN  AKs 0.0002 0.0523 0.9475
        unopened BTN  AKo 0.0004 0.0548 0.9447
        unopened BTN  JTs 0.0282 0.1655 0.8063
        unopened BTN   77 0.0042 0.1237 0.8721
        unopened BTN  54s 0.1900 0.1808 0.6292
        unopened BTN  K9o 0.5211 0.1014 0.3775
        unopened BTN  72o 0.9875 0.0061 0.0064
facing 1 raise (any)   AA 0.0003 0.1787 0.8210
facing 1 raise (any)   KK 0.0009 0.1644 0.8346
facing 1 raise (any)   QQ 0.0044 0.2120 0.7835
facing 1 raise (any)  AKs 0.0138 0.2134 0.7728
facing 1 raise (any)  AKo 0.0269 0.2365 0.7366
facing 1 raise (any)  JTs 0.2351 0.6666 0.0983
facing 1 raise (any)   77 0.0781 0.7814 0.1405
facing 1 raise (any)  54s 0.5662 0.3855 0.0483
facing 1 raise (any)  K9o 0.8619 0.1264 0.0117
facing 1 raise (any)  72o 0.9929 0.0063 0.0008
    facing 2+ raises   AA 0.0121 0.3240 0.6640
    facing 2+ raises   KK 0.0399 0.3018 0.6583
    facing 2+ raises   QQ 0.1322 0.3173 0.5506
    facing 2+ raises  AKs 0.2609 0.2608 0.4784
    facing 2+ raises  AKo 0.3397 0.2426 0.4177
    facing 2+ raises  JTs 0.8760 0.1110 0.0130
    facing 2+ raises   77 0.7201 0.2381 0.0418
    facing 2+ raises  54s 0.9608 0.0351 0.0041
    facing 2+ raises  K9o 0.9868 0.0112 0.0020
    facing 2+ raises  72o 0.9996 0.0003 0.0001
```

## Training

```
 step  train    val     min
18500 1.4503 1.3623 42.1775
19000 1.4629 1.3534 43.3060
19500 1.4597 1.3306 44.4343
20000 1.4623 1.3303 45.5592
20500 1.4496 1.3457 46.6923
21000 1.4694 1.3458 47.8174
21500 1.4492 1.3384 48.9461
22000 1.4696 1.3363 50.0771
22500 1.4534 1.3332 51.2062
23000 1.4604 1.3286 52.3371
```
