# Latent-card whole-hand policy `models/syn_hide_sd_s1`

Data data/processed/traj_abs_hide (sites ['ABS']); train 4,817,044 trajectories, val 52,028 (88,675). 14115 steps, 46 min.

## Predictive action log loss on val (P(a_t | x_t, earlier actions of the player this hand))

```
              decisions  rows  traj model  main model  change %
                    all 88675      0.6504      0.6518   -0.2081
                preflop 54634      0.6642      0.6652   -0.1394
preflop, first decision 52028      0.6643      0.6648   -0.0773
         preflop, later  2606      0.6627      0.6719   -1.3665
                   flop 18462      0.6201      0.6216   -0.2396
                   turn  9660      0.6418      0.6426   -0.1201
                  river  5919      0.6313      0.6372   -0.9186
```

## Hand reading on shown val hands (posterior after all the player's actions)

```
{
  "shown trajectories": 2787,
  "mean log prior(true combo)": -6.940669731636992,
  "mean log posterior(true combo)": -5.7479038433571805,
  "info gained (nats)": 1.1927658882798111
}
```

## Preflop policy by hand class, first decision (val rows)

```
                spot hand   fold   call  raise
         unopened CO   AA 0.0001 0.1024 0.8975
         unopened CO   KK 0.0002 0.0893 0.9105
         unopened CO   QQ 0.0003 0.0823 0.9174
         unopened CO  AKs 0.0009 0.0894 0.9097
         unopened CO  AKo 0.0016 0.0993 0.8991
         unopened CO  JTs 0.0597 0.3248 0.6155
         unopened CO   77 0.0121 0.2871 0.7007
         unopened CO  54s 0.3647 0.3477 0.2876
         unopened CO  K9o 0.6737 0.1913 0.1350
         unopened CO  72o 0.9585 0.0363 0.0052
        unopened BTN   AA 0.0001 0.0778 0.9221
        unopened BTN   KK 0.0001 0.0677 0.9322
        unopened BTN   QQ 0.0002 0.0630 0.9367
        unopened BTN  AKs 0.0007 0.0704 0.9289
        unopened BTN  AKo 0.0012 0.0781 0.9207
        unopened BTN  JTs 0.0331 0.3074 0.6595
        unopened BTN   77 0.0080 0.2563 0.7357
        unopened BTN  54s 0.2138 0.3676 0.4186
        unopened BTN  K9o 0.5148 0.2133 0.2719
        unopened BTN  72o 0.9721 0.0182 0.0097
facing 1 raise (any)   AA 0.0026 0.2153 0.7821
facing 1 raise (any)   KK 0.0035 0.2337 0.7628
facing 1 raise (any)   QQ 0.0086 0.3019 0.6895
facing 1 raise (any)  AKs 0.0255 0.3885 0.5860
facing 1 raise (any)  AKo 0.0400 0.3821 0.5779
facing 1 raise (any)  JTs 0.2752 0.6247 0.1002
facing 1 raise (any)   77 0.0892 0.7451 0.1657
facing 1 raise (any)  54s 0.5348 0.4349 0.0303
facing 1 raise (any)  K9o 0.7669 0.2146 0.0185
facing 1 raise (any)  72o 0.9730 0.0261 0.0010
    facing 2+ raises   AA 0.0686 0.2785 0.6530
    facing 2+ raises   KK 0.0867 0.3096 0.6037
    facing 2+ raises   QQ 0.1770 0.3630 0.4600
    facing 2+ raises  AKs 0.3698 0.3487 0.2815
    facing 2+ raises  AKo 0.4656 0.2926 0.2418
    facing 2+ raises  JTs 0.8444 0.1401 0.0155
    facing 2+ raises   77 0.6205 0.3301 0.0494
    facing 2+ raises  54s 0.9388 0.0571 0.0041
    facing 2+ raises  K9o 0.9815 0.0170 0.0015
    facing 2+ raises  72o 0.9986 0.0012 0.0001
```

## Training

```
 step  train  mono  river_mono    val     min
 9500 1.4160   0.0         0.0 1.4452 31.9552
10000 1.4274   0.0         0.0 1.4452 33.4625
10500 1.4246   0.0         0.0 1.4449 34.9818
11000 1.4185   0.0         0.0 1.4444 36.4906
11500 1.4332   0.0         0.0 1.4440 37.9952
12000 1.4363   0.0         0.0 1.4435 39.5221
12500 1.4155   0.0         0.0 1.4435 41.0453
13000 1.4321   0.0         0.0 1.4432 42.5474
13500 1.4175   0.0         0.0 1.4433 44.0776
14000 1.4143   0.0         0.0 1.4433 45.5943
```

## Learned loser show rates (trajnet.ShowModel)

```
site             situation  same category  1 category below  3 below
 ABS   all-in before river         0.5067            0.4998   0.4910
 ABS river, last aggressor         0.6537            0.6470   0.6477
 ABS         river, called         0.4130            0.2911   0.2222
 FTP   all-in before river         0.5000            0.5000   0.5000
 FTP river, last aggressor         0.5000            0.5000   0.5000
 FTP         river, called         0.5000            0.5000   0.5000
 IPN   all-in before river         0.5000            0.5000   0.5000
 IPN river, last aggressor         0.5000            0.5000   0.5000
 IPN         river, called         0.5000            0.5000   0.5000
 ONG   all-in before river         0.5000            0.5000   0.5000
 ONG river, last aggressor         0.5000            0.5000   0.5000
 ONG         river, called         0.5000            0.5000   0.5000
  PS   all-in before river         0.5000            0.5000   0.5000
  PS river, last aggressor         0.5000            0.5000   0.5000
  PS         river, called         0.5000            0.5000   0.5000
 PTY   all-in before river         0.5000            0.5000   0.5000
 PTY river, last aggressor         0.5000            0.5000   0.5000
 PTY         river, called         0.5000            0.5000   0.5000
```
