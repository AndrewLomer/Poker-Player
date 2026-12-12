# Latent-card whole-hand policy `models/traj_v9_sizes`

Data data/processed/traj_all2 (sites ['ABS', 'FTP', 'IPN', 'ONG', 'PS', 'PTY']); train 24,000,000 trajectories, val 300,000 (449,342). 23440 steps, 81 min.

## Predictive action log loss on val (P(a_t | x_t, earlier actions of the player this hand))

```
              decisions   rows  traj model  main model  change %
                    all 449342      0.6160      0.6184   -0.3906
                preflop 313509      0.6072      0.6086   -0.2343
preflop, first decision 300000      0.6034      0.6044   -0.1661
         preflop, later  13509      0.6929      0.7037   -1.5359
                   flop  74069      0.6280      0.6320   -0.6320
                   turn  38376      0.6455      0.6501   -0.7098
                  river  23388      0.6473      0.6544   -1.0805
```

## Predictive size log loss on val (P(size | x_t, earlier actions and this raise; cards marginalised) vs models/sizing_v2)

```
bets/raises  rows  traj model  size model  change %
        all 86496      0.8958      0.8970   -0.1326
    preflop 48412      0.8116      0.8123   -0.0917
       flop 20928      0.8985      0.8993   -0.0946
       turn 10593      1.0417      1.0439   -0.2137
      river  6563      1.2737      1.2776   -0.3028
```

## Hand reading on shown val hands (posterior after all the player's actions)

```
{
  "shown trajectories": 15474,
  "mean log prior(true combo)": -6.948448953755499,
  "mean log posterior(true combo)": -5.547019783988609,
  "info gained (nats)": 1.4014291697668908
}
```

## Preflop policy by hand class, first decision (val rows)

```
                spot hand   fold   call  raise
         unopened CO   AA 0.0003 0.0923 0.9074
         unopened CO   KK 0.0006 0.0789 0.9205
         unopened CO   QQ 0.0008 0.0616 0.9376
         unopened CO  AKs 0.0013 0.0608 0.9378
         unopened CO  AKo 0.0023 0.0597 0.9381
         unopened CO  JTs 0.0747 0.1564 0.7689
         unopened CO   77 0.0256 0.1450 0.8293
         unopened CO  54s 0.4057 0.1642 0.4301
         unopened CO  K9o 0.7790 0.0948 0.1262
         unopened CO  72o 0.9937 0.0040 0.0023
        unopened BTN   AA 0.0002 0.0752 0.9246
        unopened BTN   KK 0.0004 0.0643 0.9353
        unopened BTN   QQ 0.0006 0.0504 0.9491
        unopened BTN  AKs 0.0009 0.0499 0.9492
        unopened BTN  AKo 0.0015 0.0494 0.9491
        unopened BTN  JTs 0.0503 0.1576 0.7921
        unopened BTN   77 0.0172 0.1314 0.8514
        unopened BTN  54s 0.3007 0.1862 0.5131
        unopened BTN  K9o 0.5222 0.1093 0.3685
        unopened BTN  72o 0.9859 0.0053 0.0088
facing 1 raise (any)   AA 0.0030 0.1782 0.8189
facing 1 raise (any)   KK 0.0055 0.1617 0.8328
facing 1 raise (any)   QQ 0.0095 0.1977 0.7928
facing 1 raise (any)  AKs 0.0164 0.2074 0.7762
facing 1 raise (any)  AKo 0.0277 0.2308 0.7415
facing 1 raise (any)  JTs 0.3243 0.5781 0.0976
facing 1 raise (any)   77 0.1324 0.6684 0.1992
facing 1 raise (any)  54s 0.6007 0.3580 0.0414
facing 1 raise (any)  K9o 0.8437 0.1358 0.0206
facing 1 raise (any)  72o 0.9907 0.0083 0.0011
    facing 2+ raises   AA 0.0603 0.3430 0.5967
    facing 2+ raises   KK 0.0952 0.3083 0.5965
    facing 2+ raises   QQ 0.1469 0.3310 0.5221
    facing 2+ raises  AKs 0.2163 0.2857 0.4979
    facing 2+ raises  AKo 0.2915 0.2725 0.4360
    facing 2+ raises  JTs 0.8950 0.0963 0.0088
    facing 2+ raises   77 0.7536 0.1981 0.0482
    facing 2+ raises  54s 0.9633 0.0344 0.0023
    facing 2+ raises  K9o 0.9865 0.0117 0.0017
    facing 2+ raises  72o 0.9992 0.0006 0.0001
```

## Training

```
 step  train  mono  river_mono    val     min
18500 1.5406   0.0         0.0 1.4943 64.9582
19000 1.5445   0.0         0.0 1.4944 66.5258
19500 1.5369   0.0         0.0 1.4942 68.1038
20000 1.5349   0.0         0.0 1.4941 69.6728
20500 1.5421   0.0         0.0 1.4941 71.2463
21000 1.5439   0.0         0.0 1.4941 72.8243
21500 1.5490   0.0         0.0 1.4941 74.3946
22000 1.5368   0.0         0.0 1.4941 75.9739
22500 1.5472   0.0         0.0 1.4941 77.5584
23000 1.5419   0.0         0.0 1.4941 79.1286
```

## Learned loser show rates (trajnet.ShowModel)

```
site             situation  same category  1 category below  3 below
 ABS   all-in before river         1.0000            1.0000   1.0000
 ABS river, last aggressor         1.0000            1.0000   1.0000
 ABS         river, called         1.0000            1.0000   1.0000
 FTP   all-in before river         1.0000            1.0000   1.0000
 FTP river, last aggressor         1.0000            1.0000   1.0000
 FTP         river, called         0.2328            0.2080   0.1325
 IPN   all-in before river         1.0000            0.9999   1.0000
 IPN river, last aggressor         0.3331            0.4046   0.4539
 IPN         river, called         0.0115            0.0129   0.0130
 ONG   all-in before river         1.0000            1.0000   1.0000
 ONG river, last aggressor         1.0000            1.0000   1.0000
 ONG         river, called         1.0000            1.0000   1.0000
  PS   all-in before river         0.5185            0.5123   0.5130
  PS river, last aggressor         0.6519            0.6667   0.6288
  PS         river, called         0.4177            0.3392   0.1392
 PTY   all-in before river         0.9905            0.9884   0.9889
 PTY river, last aggressor         0.9887            0.9894   0.9900
 PTY         river, called         0.9932            0.9930   0.9941
```
