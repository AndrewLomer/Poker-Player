# Latent-card whole-hand policy `models/traj_v8_all`

Data data/processed/traj_all2 (sites ['ABS', 'FTP', 'IPN', 'ONG', 'PS', 'PTY']); train 24,000,000 trajectories, val 300,000 (449,342). 23440 steps, 64 min.

## Predictive action log loss on val (P(a_t | x_t, earlier actions of the player this hand))

```
              decisions   rows  traj model  main model  change %
                    all 449342      0.6163      0.6184   -0.3409
                preflop 313509      0.6074      0.6086   -0.2101
preflop, first decision 300000      0.6035      0.6044   -0.1492
         preflop, later  13509      0.6940      0.7037   -1.3707
                   flop  74069      0.6283      0.6320   -0.5785
                   turn  38376      0.6464      0.6501   -0.5753
                  river  23388      0.6488      0.6544   -0.8636
```

## Hand reading on shown val hands (posterior after all the player's actions)

```
{
  "shown trajectories": 15474,
  "mean log prior(true combo)": -6.948448953755499,
  "mean log posterior(true combo)": -5.572428078587949,
  "info gained (nats)": 1.376020875167551
}
```

## Preflop policy by hand class, first decision (val rows)

```
                spot hand   fold   call  raise
         unopened CO   AA 0.0003 0.0926 0.9070
         unopened CO   KK 0.0007 0.0798 0.9195
         unopened CO   QQ 0.0009 0.0623 0.9367
         unopened CO  AKs 0.0015 0.0608 0.9377
         unopened CO  AKo 0.0026 0.0602 0.9373
         unopened CO  JTs 0.0780 0.1565 0.7655
         unopened CO   77 0.0245 0.1438 0.8318
         unopened CO  54s 0.4104 0.1647 0.4249
         unopened CO  K9o 0.7783 0.0945 0.1272
         unopened CO  72o 0.9937 0.0040 0.0022
        unopened BTN   AA 0.0002 0.0742 0.9256
        unopened BTN   KK 0.0004 0.0643 0.9353
        unopened BTN   QQ 0.0006 0.0506 0.9489
        unopened BTN  AKs 0.0009 0.0499 0.9492
        unopened BTN  AKo 0.0016 0.0498 0.9486
        unopened BTN  JTs 0.0513 0.1584 0.7903
        unopened BTN   77 0.0163 0.1307 0.8530
        unopened BTN  54s 0.3021 0.1861 0.5118
        unopened BTN  K9o 0.5180 0.1094 0.3727
        unopened BTN  72o 0.9861 0.0053 0.0085
facing 1 raise (any)   AA 0.0032 0.1761 0.8207
facing 1 raise (any)   KK 0.0062 0.1638 0.8301
facing 1 raise (any)   QQ 0.0106 0.2030 0.7864
facing 1 raise (any)  AKs 0.0175 0.2092 0.7733
facing 1 raise (any)  AKo 0.0305 0.2322 0.7373
facing 1 raise (any)  JTs 0.3261 0.5739 0.1000
facing 1 raise (any)   77 0.1292 0.6737 0.1971
facing 1 raise (any)  54s 0.6058 0.3531 0.0411
facing 1 raise (any)  K9o 0.8435 0.1356 0.0209
facing 1 raise (any)  72o 0.9907 0.0083 0.0010
    facing 2+ raises   AA 0.0621 0.3485 0.5894
    facing 2+ raises   KK 0.1026 0.3133 0.5840
    facing 2+ raises   QQ 0.1590 0.3286 0.5124
    facing 2+ raises  AKs 0.2222 0.2813 0.4965
    facing 2+ raises  AKo 0.3051 0.2666 0.4283
    facing 2+ raises  JTs 0.8948 0.0961 0.0091
    facing 2+ raises   77 0.7482 0.2023 0.0495
    facing 2+ raises  54s 0.9644 0.0333 0.0023
    facing 2+ raises  K9o 0.9869 0.0113 0.0018
    facing 2+ raises  72o 0.9992 0.0006 0.0001
```

## Training

```
 step  train  mono  river_mono    val     min
18500 1.2870   0.0         0.0 1.2389 50.9486
19000 1.2847   0.0         0.0 1.2390 52.1708
19500 1.2810   0.0         0.0 1.2388 53.4037
20000 1.2849   0.0         0.0 1.2387 54.6329
20500 1.2864   0.0         0.0 1.2387 55.8526
21000 1.2882   0.0         0.0 1.2387 57.0836
21500 1.2950   0.0         0.0 1.2387 58.3091
22000 1.2836   0.0         0.0 1.2387 59.5374
22500 1.2928   0.0         0.0 1.2387 60.7711
23000 1.2846   0.0         0.0 1.2387 61.9963
```

## Learned loser show rates (trajnet.ShowModel)

```
site             situation  same category  1 category below  3 below
 ABS   all-in before river         1.0000            1.0000   1.0000
 ABS river, last aggressor         1.0000            1.0000   1.0000
 ABS         river, called         1.0000            1.0000   1.0000
 FTP   all-in before river         1.0000            1.0000   1.0000
 FTP river, last aggressor         1.0000            1.0000   1.0000
 FTP         river, called         0.2329            0.2082   0.1323
 IPN   all-in before river         1.0000            0.9999   1.0000
 IPN river, last aggressor         0.3361            0.4012   0.4520
 IPN         river, called         0.0115            0.0128   0.0129
 ONG   all-in before river         1.0000            1.0000   1.0000
 ONG river, last aggressor         1.0000            1.0000   1.0000
 ONG         river, called         1.0000            1.0000   1.0000
  PS   all-in before river         0.5195            0.5120   0.5122
  PS river, last aggressor         0.6535            0.6650   0.6281
  PS         river, called         0.4181            0.3392   0.1391
 PTY   all-in before river         0.9906            0.9883   0.9888
 PTY river, last aggressor         0.9888            0.9893   0.9899
 PTY         river, called         0.9932            0.9930   0.9941
```
