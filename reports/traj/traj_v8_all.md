# Latent-card whole-hand policy `models/traj_v8_all`

Data data/processed/traj_all (sites ['ABS', 'FTP', 'IPN', 'ONG', 'PS', 'PTY']); train 24,000,000 trajectories, val 300,000 (449,082). 23440 steps, 60 min.

## Predictive action log loss on val (P(a_t | x_t, earlier actions of the player this hand))

```
              decisions   rows  traj model  main model  change %
                    all 449082      0.6172      0.6195   -0.3634
                preflop 313459      0.6094      0.6107   -0.2084
preflop, first decision 300000      0.6056      0.6064   -0.1238
         preflop, later  13459      0.6936      0.7065   -1.8258
                   flop  74212      0.6296      0.6325   -0.4669
                   turn  38014      0.6467      0.6523   -0.8532
                  river  23397      0.6353      0.6431   -1.2053
```

## Hand reading on shown val hands (posterior after all the player's actions)

```
{
  "shown trajectories": 15388,
  "mean log prior(true combo)": -6.948222043578086,
  "mean log posterior(true combo)": -5.567403271348873,
  "info gained (nats)": 1.3808187722292138
}
```

## Preflop policy by hand class, first decision (val rows)

```
                spot hand   fold   call  raise
         unopened CO   AA 0.0003 0.0963 0.9033
         unopened CO   KK 0.0005 0.0774 0.9221
         unopened CO   QQ 0.0007 0.0628 0.9365
         unopened CO  AKs 0.0013 0.0616 0.9372
         unopened CO  AKo 0.0021 0.0649 0.9331
         unopened CO  JTs 0.0767 0.1684 0.7549
         unopened CO   77 0.0190 0.1460 0.8350
         unopened CO  54s 0.3955 0.1776 0.4269
         unopened CO  K9o 0.7687 0.1054 0.1259
         unopened CO  72o 0.9783 0.0191 0.0026
        unopened BTN   AA 0.0002 0.0761 0.9236
        unopened BTN   KK 0.0004 0.0615 0.9382
        unopened BTN   QQ 0.0005 0.0503 0.9492
        unopened BTN  AKs 0.0009 0.0504 0.9487
        unopened BTN  AKo 0.0015 0.0531 0.9454
        unopened BTN  JTs 0.0539 0.1633 0.7828
        unopened BTN   77 0.0136 0.1323 0.8542
        unopened BTN  54s 0.3089 0.1841 0.5070
        unopened BTN  K9o 0.5160 0.1073 0.3767
        unopened BTN  72o 0.9853 0.0051 0.0096
facing 1 raise (any)   AA 0.0032 0.1757 0.8211
facing 1 raise (any)   KK 0.0053 0.1560 0.8387
facing 1 raise (any)   QQ 0.0102 0.1948 0.7950
facing 1 raise (any)  AKs 0.0179 0.2193 0.7629
facing 1 raise (any)  AKo 0.0290 0.2417 0.7293
facing 1 raise (any)  JTs 0.3179 0.5765 0.1057
facing 1 raise (any)   77 0.1267 0.6727 0.2006
facing 1 raise (any)  54s 0.5949 0.3642 0.0409
facing 1 raise (any)  K9o 0.8478 0.1309 0.0213
facing 1 raise (any)  72o 0.9912 0.0077 0.0010
    facing 2+ raises   AA 0.0529 0.3331 0.6140
    facing 2+ raises   KK 0.0890 0.2992 0.6118
    facing 2+ raises   QQ 0.1717 0.3253 0.5030
    facing 2+ raises  AKs 0.2280 0.2945 0.4775
    facing 2+ raises  AKo 0.3034 0.2657 0.4309
    facing 2+ raises  JTs 0.8881 0.1008 0.0111
    facing 2+ raises   77 0.7463 0.1963 0.0574
    facing 2+ raises  54s 0.9627 0.0349 0.0024
    facing 2+ raises  K9o 0.9876 0.0108 0.0017
    facing 2+ raises  72o 0.9993 0.0006 0.0001
```

## Training

```
 step  train  mono  river_mono    val     min
18500 1.2861   0.0         0.0 1.2389 48.3166
19000 1.2943   0.0         0.0 1.2388 49.4490
19500 1.2827   0.0         0.0 1.2389 50.5751
20000 1.2920   0.0         0.0 1.2389 51.7079
20500 1.2882   0.0         0.0 1.2389 52.8398
21000 1.2841   0.0         0.0 1.2389 53.9716
21500 1.2833   0.0         0.0 1.2389 55.1019
22000 1.2896   0.0         0.0 1.2388 56.2470
22500 1.2973   0.0         0.0 1.2388 57.3835
23000 1.2808   0.0         0.0 1.2388 58.5110
```

## Learned loser show rates (trajnet.ShowModel)

```
site             situation  same category  1 category below  3 below
 ABS   all-in before river         1.0000            1.0000   1.0000
 ABS river, last aggressor         1.0000            1.0000   1.0000
 ABS         river, called         1.0000            1.0000   1.0000
 FTP   all-in before river         1.0000            1.0000   1.0000
 FTP river, last aggressor         1.0000            1.0000   1.0000
 FTP         river, called         0.2469            0.2118   0.1375
 IPN   all-in before river         1.0000            0.9999   1.0000
 IPN river, last aggressor         0.3309            0.3961   0.4554
 IPN         river, called         0.0111            0.0134   0.0133
 ONG   all-in before river         1.0000            1.0000   1.0000
 ONG river, last aggressor         1.0000            1.0000   1.0000
 ONG         river, called         1.0000            1.0000   1.0000
  PS   all-in before river         0.5395            0.5209   0.5138
  PS river, last aggressor         0.6727            0.6606   0.6327
  PS         river, called         0.4222            0.3390   0.1346
 PTY   all-in before river         0.9917            0.9897   0.9909
 PTY river, last aggressor         0.9885            0.9901   0.9911
 PTY         river, called         0.9911            0.9926   0.9938
```
