# Latent-card whole-hand policy `models/syn_hide_sd`

Data data/processed/traj_abs_hide (sites ['ABS']); train 4,817,044 trajectories, val 52,028 (88,675). 14115 steps, 48 min.

## Predictive action log loss on val (P(a_t | x_t, earlier actions of the player this hand))

```
              decisions  rows  traj model  main model  change %
                    all 88675      0.6502      0.6518   -0.2351
                preflop 54634      0.6640      0.6652   -0.1795
preflop, first decision 52028      0.6640      0.6648   -0.1257
         preflop, later  2606      0.6636      0.6719   -1.2419
                   flop 18462      0.6201      0.6216   -0.2398
                   turn  9660      0.6417      0.6426   -0.1358
                  river  5919      0.6313      0.6372   -0.9195
```

## Hand reading on shown val hands (posterior after all the player's actions)

```
{
  "shown trajectories": 2787,
  "mean log prior(true combo)": -6.940669731636992,
  "mean log posterior(true combo)": -5.7473372679950945,
  "info gained (nats)": 1.1933324636418972
}
```

## Preflop policy by hand class, first decision (val rows)

```
                spot hand   fold   call  raise
         unopened CO   AA 0.0002 0.1044 0.8954
         unopened CO   KK 0.0002 0.0810 0.9188
         unopened CO   QQ 0.0004 0.0806 0.9190
         unopened CO  AKs 0.0015 0.0866 0.9119
         unopened CO  AKo 0.0019 0.0919 0.9062
         unopened CO  JTs 0.0536 0.2999 0.6465
         unopened CO   77 0.0136 0.2765 0.7099
         unopened CO  54s 0.3313 0.3492 0.3195
         unopened CO  K9o 0.6680 0.1875 0.1445
         unopened CO  72o 0.9649 0.0308 0.0043
        unopened BTN   AA 0.0001 0.0739 0.9260
        unopened BTN   KK 0.0001 0.0569 0.9430
        unopened BTN   QQ 0.0003 0.0578 0.9420
        unopened BTN  AKs 0.0011 0.0649 0.9340
        unopened BTN  AKo 0.0014 0.0687 0.9299
        unopened BTN  JTs 0.0313 0.2804 0.6883
        unopened BTN   77 0.0094 0.2469 0.7438
        unopened BTN  54s 0.1902 0.3668 0.4430
        unopened BTN  K9o 0.5080 0.2063 0.2858
        unopened BTN  72o 0.9806 0.0119 0.0075
facing 1 raise (any)   AA 0.0023 0.2112 0.7864
facing 1 raise (any)   KK 0.0040 0.2297 0.7663
facing 1 raise (any)   QQ 0.0079 0.2913 0.7008
facing 1 raise (any)  AKs 0.0345 0.4076 0.5579
facing 1 raise (any)  AKo 0.0415 0.3945 0.5640
facing 1 raise (any)  JTs 0.2662 0.6149 0.1189
facing 1 raise (any)   77 0.0956 0.7461 0.1582
facing 1 raise (any)  54s 0.5171 0.4487 0.0342
facing 1 raise (any)  K9o 0.7670 0.2126 0.0204
facing 1 raise (any)  72o 0.9816 0.0177 0.0007
    facing 2+ raises   AA 0.0637 0.2766 0.6597
    facing 2+ raises   KK 0.0998 0.3088 0.5914
    facing 2+ raises   QQ 0.1668 0.3587 0.4746
    facing 2+ raises  AKs 0.4281 0.3315 0.2404
    facing 2+ raises  AKo 0.4695 0.2989 0.2316
    facing 2+ raises  JTs 0.8353 0.1462 0.0185
    facing 2+ raises   77 0.6304 0.3233 0.0464
    facing 2+ raises  54s 0.9352 0.0601 0.0047
    facing 2+ raises  K9o 0.9814 0.0169 0.0017
    facing 2+ raises  72o 0.9991 0.0008 0.0001
```

## Training

```
 step  train  mono  river_mono    val     min
 9500 1.4278   0.0         0.0 1.4482 33.8427
10000 1.4173   0.0         0.0 1.4436 35.3490
10500 1.4148   0.0         0.0 1.4446 36.8520
11000 1.4304   0.0         0.0 1.4442 38.3592
11500 1.4254   0.0         0.0 1.4437 39.8656
12000 1.4181   0.0         0.0 1.4433 41.3752
12500 1.4255   0.0         0.0 1.4432 42.8794
13000 1.4295   0.0         0.0 1.4433 44.3794
13500 1.4227   0.0         0.0 1.4431 45.8785
14000 1.4258   0.0         0.0 1.4431 47.3876
```

## Learned loser show rates (trajnet.ShowModel)

```
site             situation  same category  1 category below  3 below
 ABS   all-in before river         0.5100            0.5053   0.4938
 ABS river, last aggressor         0.6582            0.6477   0.6525
 ABS         river, called         0.4155            0.2888   0.2186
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
