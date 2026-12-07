# Latent-card whole-hand policy `models/traj_v8_clean`

Data data/processed/traj_all (sites ['ABS', 'FTP', 'IPN', 'ONG', 'PS', 'PTY']); train 24,000,000 trajectories, val 300,000 (449,082). 23440 steps, 67 min.

## Predictive action log loss on val (P(a_t | x_t, earlier actions of the player this hand))

```
              decisions   rows  traj model  main model  change %
                    all 449082      0.6428      0.6195    3.7713
                preflop 313459      0.6427      0.6107    5.2475
preflop, first decision 300000      0.6394      0.6064    5.4478
         preflop, later  13459      0.7165      0.7065    1.4164
                   flop  74212      0.6345      0.6325    0.3018
                   turn  38014      0.6579      0.6523    0.8537
                  river  23397      0.6471      0.6431    0.6238
```

## Hand reading on shown val hands (posterior after all the player's actions)

```
{
  "shown trajectories": 15388,
  "mean log prior(true combo)": -6.948222043578086,
  "mean log posterior(true combo)": -5.652622589809045,
  "info gained (nats)": 1.2955994537690412
}
```

## Preflop policy by hand class, first decision (val rows)

```
                spot hand   fold   call  raise
         unopened CO   AA 0.0070 0.0783 0.9147
         unopened CO   KK 0.0150 0.0742 0.9108
         unopened CO   QQ 0.0245 0.0729 0.9026
         unopened CO  AKs 0.0356 0.0735 0.8909
         unopened CO  AKo 0.0489 0.0762 0.8749
         unopened CO  JTs 0.1931 0.1639 0.6430
         unopened CO   77 0.1269 0.1462 0.7269
         unopened CO  54s 0.4623 0.1641 0.3736
         unopened CO  K9o 0.7439 0.1125 0.1437
         unopened CO  72o 0.9586 0.0283 0.0130
        unopened BTN   AA 0.0050 0.0596 0.9354
        unopened BTN   KK 0.0120 0.0619 0.9261
        unopened BTN   QQ 0.0203 0.0661 0.9136
        unopened BTN  AKs 0.0294 0.0685 0.9021
        unopened BTN  AKo 0.0404 0.0716 0.8880
        unopened BTN  JTs 0.1480 0.1616 0.6904
        unopened BTN   77 0.1048 0.1386 0.7565
        unopened BTN  54s 0.3694 0.1678 0.4628
        unopened BTN  K9o 0.5449 0.1168 0.3383
        unopened BTN  72o 0.9451 0.0152 0.0397
facing 1 raise (any)   AA 0.0355 0.1706 0.7939
facing 1 raise (any)   KK 0.0619 0.2085 0.7295
facing 1 raise (any)   QQ 0.0914 0.2705 0.6382
facing 1 raise (any)  AKs 0.1272 0.2790 0.5938
facing 1 raise (any)  AKo 0.1631 0.2878 0.5491
facing 1 raise (any)  JTs 0.4091 0.4990 0.0918
facing 1 raise (any)   77 0.2694 0.5807 0.1499
facing 1 raise (any)  54s 0.6514 0.3110 0.0377
facing 1 raise (any)  K9o 0.8421 0.1406 0.0173
facing 1 raise (any)  72o 0.9773 0.0206 0.0021
    facing 2+ raises   AA 0.3291 0.2311 0.4398
    facing 2+ raises   KK 0.4038 0.2151 0.3811
    facing 2+ raises   QQ 0.4860 0.2288 0.2852
    facing 2+ raises  AKs 0.5448 0.1935 0.2617
    facing 2+ raises  AKo 0.6037 0.1684 0.2279
    facing 2+ raises  JTs 0.9123 0.0783 0.0094
    facing 2+ raises   77 0.8425 0.1289 0.0285
    facing 2+ raises  54s 0.9675 0.0298 0.0027
    facing 2+ raises  K9o 0.9868 0.0115 0.0017
    facing 2+ raises  72o 0.9984 0.0014 0.0002
```

## Training

```
 step  train  mono  river_mono    val     min
18500 1.4061   0.0         0.0 1.2900 53.9407
19000 1.4003   0.0         0.0 1.2906 55.2402
19500 1.4034   0.0         0.0 1.2909 56.5340
20000 1.4045   0.0         0.0 1.2905 57.8301
20500 1.4083   0.0         0.0 1.2900 59.1325
21000 1.3983   0.0         0.0 1.2895 60.4335
21500 1.4015   0.0         0.0 1.2900 61.7299
22000 1.4157   0.0         0.0 1.2898 63.0294
22500 1.4186   0.0         0.0 1.2900 64.3505
23000 1.4074   0.0         0.0 1.2900 65.6667
```

## Learned loser show rates (trajnet.ShowModel)

```
site             situation  same category  1 category below  3 below
 ABS   all-in before river         1.0000            1.0000   1.0000
 ABS river, last aggressor         1.0000            1.0000   1.0000
 ABS         river, called         1.0000            1.0000   1.0000
 FTP   all-in before river         0.5000            0.5000   0.5000
 FTP river, last aggressor         0.5000            0.5000   0.5000
 FTP         river, called         0.5000            0.5000   0.5000
 IPN   all-in before river         0.5000            0.5000   0.5000
 IPN river, last aggressor         0.5000            0.5000   0.5000
 IPN         river, called         0.5000            0.5000   0.5000
 ONG   all-in before river         1.0000            1.0000   1.0000
 ONG river, last aggressor         1.0000            1.0000   1.0000
 ONG         river, called         1.0000            1.0000   1.0000
  PS   all-in before river         0.5000            0.5000   0.5000
  PS river, last aggressor         0.5000            0.5000   0.5000
  PS         river, called         0.5000            0.5000   0.5000
 PTY   all-in before river         0.9910            0.9896   0.9897
 PTY river, last aggressor         0.9890            0.9886   0.9895
 PTY         river, called         0.9919            0.9931   0.9939
```
