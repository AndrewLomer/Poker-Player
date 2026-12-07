# Trajectory models by site (test, data/processed/traj_all, up to 150,000 trajectories per site)

Predictive action log loss, change vs the main model in % (negative = better). Hand reading = nats gained on the true combo of shown hands (selected sample on PS/FTP/IPN: compare models only).

## all %

```
model       v7  v8_clean  v8_all
site                            
ABS    -0.4098   -0.4310 -0.4309
FTP    10.3640   10.2571 -0.3572
IPN     4.0254    5.0583 -0.2767
ONG    -0.4555   -0.4746 -0.4601
PS      8.9750    9.7761 -0.3610
PTY    -0.3602   -0.3839 -0.3734
```

## pre %

```
model       v7  v8_clean  v8_all
site                            
ABS    -0.2747   -0.2834 -0.2866
FTP    14.8696   14.7030 -0.1931
IPN     4.5819    5.9784 -0.1541
ONG    -0.2811   -0.2895 -0.2778
PS     13.2235   14.3826 -0.2044
PTY    -0.2232   -0.2373 -0.2458
```

## flop %

```
model      v7  v8_clean  v8_all
site                           
ABS   -0.5064   -0.5446 -0.5428
FTP   -0.1146   -0.0972 -0.5497
IPN    1.8453    1.9584 -0.4385
ONG   -0.4973   -0.5112 -0.5285
PS     0.3116    0.3775 -0.3526
PTY   -0.4306   -0.4816 -0.4024
```

## turn %

```
model      v7  v8_clean  v8_all
site                           
ABS   -0.6659   -0.6911 -0.6717
FTP    0.3969    0.3913 -0.9368
IPN    4.1259    4.5034 -0.5510
ONG   -0.9883   -1.0279 -0.9463
PS     0.9009    1.0387 -0.7848
PTY   -0.8390   -0.8579 -0.8443
```

## river %

```
model      v7  v8_clean  v8_all
site                           
ABS   -1.0168   -1.1014 -1.1058
FTP    0.5345    0.6609 -0.9618
IPN    3.3628    3.5960 -0.9236
ONG   -1.4745   -1.5993 -1.5643
PS     1.0028    1.1214 -1.4130
PTY   -1.0679   -1.1352 -1.1030
```

## hand reading

```
model      v7  v8_clean  v8_all
site                           
ABS    1.3151    1.3183  1.3170
FTP    1.3350    1.3350  1.4221
IPN    1.1984    1.1778  1.4287
ONG    1.3166    1.3198  1.3172
PS     1.0997    1.0850  1.2602
PTY    1.4163    1.4194  1.4174
```

## All sites pooled

```
v7: loss 0.65308 vs main 0.62770 (+4.043%)
v8_clean: loss 0.65501 vs main 0.62770 (+4.350%)
v8_all: loss 0.62536 vs main 0.62770 (-0.373%)
```