# Trajectory models by site (test, data/processed/traj_all2, up to 150,000 trajectories per site)

Predictive action log loss, change vs the main model in % (negative = better). Hand reading = nats gained on the true combo of shown hands (selected sample on PS/FTP/IPN: compare models only).

## all %

```
model  v8_all      v9
site                 
ABS   -0.4042 -0.4594
FTP   -0.3452 -0.3830
IPN   -0.2833 -0.3454
ONG   -0.4444 -0.4843
PS    -0.3694 -0.4309
PTY   -0.3352 -0.3641
```

## pre %

```
model  v8_all      v9
site                 
ABS   -0.2740 -0.3009
FTP   -0.1708 -0.1972
IPN   -0.1509 -0.1896
ONG   -0.3037 -0.3195
PS    -0.2227 -0.2530
PTY   -0.1678 -0.1770
```

## flop %

```
model  v8_all      v9
site                 
ABS   -0.5433 -0.5279
FTP   -0.4779 -0.4930
IPN   -0.3767 -0.4620
ONG   -0.5025 -0.5244
PS    -0.3825 -0.4649
PTY   -0.4817 -0.5340
```

## turn %

```
model  v8_all      v9
site                 
ABS   -0.6327 -0.7951
FTP   -0.9218 -1.0093
IPN   -0.7709 -0.8821
ONG   -0.7663 -0.8959
PS    -0.7535 -0.9331
PTY   -0.8418 -0.9355
```

## river %

```
model  v8_all      v9
site                 
ABS   -0.8852 -1.2485
FTP   -1.2848 -1.4679
IPN   -0.8851 -1.0928
ONG   -1.3590 -1.5829
PS    -1.3034 -1.4545
PTY   -1.1708 -1.2691
```

## hand reading

```
model  v8_all      v9
site                 
ABS    1.3144  1.3413
FTP    1.4342  1.4608
IPN    1.4056  1.4360
ONG    1.3050  1.3308
PS     1.2550  1.2852
PTY    1.4107  1.4326
```

## size loss

```
model  v8_all      v9
site                 
ABS       NaN  0.9248
FTP       NaN  0.9135
IPN       NaN  0.8882
ONG       NaN  0.9554
PS        NaN  0.8415
PTY       NaN  0.9157
```

## sizer

```
model  v8_all      v9
site                 
ABS       NaN  0.9264
FTP       NaN  0.9148
IPN       NaN  0.8896
ONG       NaN  0.9569
PS        NaN  0.8428
PTY       NaN  0.9178
```

## size %

```
model  v8_all      v9
site                 
ABS       NaN -0.1728
FTP       NaN -0.1481
IPN       NaN -0.1567
ONG       NaN -0.1549
PS        NaN -0.1542
PTY       NaN -0.2321
```

## size pre %

```
model  v8_all      v9
site                 
ABS       NaN -0.1479
FTP       NaN -0.0327
IPN       NaN -0.1876
ONG       NaN -0.1323
PS        NaN -0.1434
PTY       NaN -0.2382
```

## size flop %

```
model  v8_all      v9
site                 
ABS       NaN -0.0729
FTP       NaN -0.0680
IPN       NaN -0.0061
ONG       NaN -0.0308
PS        NaN -0.1062
PTY       NaN -0.1129
```

## size turn %

```
model  v8_all      v9
site                 
ABS       NaN -0.0505
FTP       NaN -0.3621
IPN       NaN -0.1511
ONG       NaN -0.1631
PS        NaN -0.1189
PTY       NaN -0.2537
```

## size river %

```
model  v8_all      v9
site                 
ABS       NaN -0.6731
FTP       NaN -0.6271
IPN       NaN -0.3602
ONG       NaN -0.5310
PS        NaN -0.3448
PTY       NaN -0.4393
```

## All sites pooled

```
v8_all: loss 0.62523 vs main 0.62750 (-0.362%)
v9: loss 0.62493 vs main 0.62750 (-0.408%)
```