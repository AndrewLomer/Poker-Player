# Latent-card whole-hand policy `models/traj_v9_sizes`

Data data/processed/traj_all2 (sites ['ABS', 'FTP', 'IPN', 'ONG', 'PS', 'PTY']); train 24,000,000 trajectories, val 300,000 (449,082). 23440 steps, 82 min.

## Predictive action log loss on val (P(a_t | x_t, earlier actions of the player this hand))

```
              decisions   rows  traj model  main model  change %
                    all 449082      0.6169      0.6195   -0.4147
                preflop 313459      0.6092      0.6107   -0.2390
preflop, first decision 300000      0.6055      0.6064   -0.1392
         preflop, later  13459      0.6913      0.7065   -2.1484
                   flop  74212      0.6292      0.6325   -0.5246
                   turn  38014      0.6463      0.6523   -0.9166
                  river  23397      0.6336      0.6431   -1.4796
```

## Predictive size log loss on val (P(size | x_t, earlier actions and this raise; cards marginalised) vs models/sizing_v2)

```
bets/raises  rows  traj model  size model  change %
        all 86965      0.8950      0.8963   -0.1477
    preflop 48977      0.8204      0.8211   -0.0848
       flop 21206      0.8862      0.8872   -0.1088
       turn 10458      1.0369      1.0385   -0.1495
      river  6324      1.2675      1.2745   -0.5493
```

## Hand reading on shown val hands (posterior after all the player's actions)

```
{
  "shown trajectories": 15388,
  "mean log prior(true combo)": -6.948222043578086,
  "mean log posterior(true combo)": -5.543589391807844,
  "info gained (nats)": 1.4046326517702419
}
```

## Preflop policy by hand class, first decision (val rows)

```
                spot hand   fold   call  raise
         unopened CO   AA 0.0002 0.0963 0.9034
         unopened CO   KK 0.0004 0.0762 0.9234
         unopened CO   QQ 0.0005 0.0626 0.9368
         unopened CO  AKs 0.0009 0.0610 0.9381
         unopened CO  AKo 0.0015 0.0635 0.9350
         unopened CO  JTs 0.0759 0.1693 0.7548
         unopened CO   77 0.0178 0.1445 0.8378
         unopened CO  54s 0.3994 0.1777 0.4229
         unopened CO  K9o 0.7667 0.1056 0.1277
         unopened CO  72o 0.9782 0.0192 0.0026
        unopened BTN   AA 0.0002 0.0773 0.9226
        unopened BTN   KK 0.0003 0.0612 0.9385
        unopened BTN   QQ 0.0004 0.0506 0.9490
        unopened BTN  AKs 0.0007 0.0501 0.9492
        unopened BTN  AKo 0.0011 0.0519 0.9470
        unopened BTN  JTs 0.0529 0.1639 0.7832
        unopened BTN   77 0.0130 0.1312 0.8558
        unopened BTN  54s 0.3092 0.1859 0.5049
        unopened BTN  K9o 0.5147 0.1065 0.3789
        unopened BTN  72o 0.9852 0.0051 0.0097
facing 1 raise (any)   AA 0.0028 0.1749 0.8224
facing 1 raise (any)   KK 0.0049 0.1530 0.8421
facing 1 raise (any)   QQ 0.0094 0.1953 0.7953
facing 1 raise (any)  AKs 0.0167 0.2204 0.7629
facing 1 raise (any)  AKo 0.0271 0.2420 0.7309
facing 1 raise (any)  JTs 0.3133 0.5826 0.1041
facing 1 raise (any)   77 0.1290 0.6696 0.2014
facing 1 raise (any)  54s 0.5943 0.3636 0.0422
facing 1 raise (any)  K9o 0.8495 0.1298 0.0207
facing 1 raise (any)  72o 0.9908 0.0081 0.0011
    facing 2+ raises   AA 0.0479 0.3110 0.6411
    facing 2+ raises   KK 0.0847 0.2879 0.6274
    facing 2+ raises   QQ 0.1630 0.3274 0.5096
    facing 2+ raises  AKs 0.2235 0.2973 0.4792
    facing 2+ raises  AKo 0.3009 0.2657 0.4334
    facing 2+ raises  JTs 0.8864 0.1027 0.0110
    facing 2+ raises   77 0.7489 0.1946 0.0565
    facing 2+ raises  54s 0.9623 0.0353 0.0024
    facing 2+ raises  K9o 0.9875 0.0109 0.0016
    facing 2+ raises  72o 0.9993 0.0006 0.0001
```

## Training

```
 step  train  mono  river_mono    val     min
18500 1.5392   0.0         0.0 1.4968 66.0391
19000 1.5519   0.0         0.0 1.4968 67.5990
19500 1.5361   0.0         0.0 1.4969 69.1554
20000 1.5505   0.0         0.0 1.4969 70.7206
20500 1.5445   0.0         0.0 1.4969 72.3136
21000 1.5453   0.0         0.0 1.4968 73.9213
21500 1.5406   0.0         0.0 1.4968 75.4834
22000 1.5467   0.0         0.0 1.4968 77.0548
22500 1.5528   0.0         0.0 1.4968 78.6220
23000 1.5328   0.0         0.0 1.4968 80.1780
```

## Learned loser show rates (trajnet.ShowModel)

```
site             situation  same category  1 category below  3 below
 ABS   all-in before river         1.0000            1.0000   1.0000
 ABS river, last aggressor         1.0000            1.0000   1.0000
 ABS         river, called         1.0000            1.0000   1.0000
 FTP   all-in before river         1.0000            1.0000   1.0000
 FTP river, last aggressor         1.0000            1.0000   1.0000
 FTP         river, called         0.2467            0.2119   0.1377
 IPN   all-in before river         1.0000            0.9999   1.0000
 IPN river, last aggressor         0.3275            0.3999   0.4569
 IPN         river, called         0.0110            0.0135   0.0133
 ONG   all-in before river         1.0000            1.0000   1.0000
 ONG river, last aggressor         1.0000            1.0000   1.0000
 ONG         river, called         1.0000            1.0000   1.0000
  PS   all-in before river         0.5386            0.5214   0.5144
  PS river, last aggressor         0.6709            0.6621   0.6339
  PS         river, called         0.4217            0.3392   0.1347
 PTY   all-in before river         0.9917            0.9897   0.9909
 PTY river, last aggressor         0.9885            0.9902   0.9911
 PTY         river, called         0.9911            0.9926   0.9938
```
