# Trajectory models by site (test, data/processed/traj_all2, up to 150,000 trajectories per site)

Predictive action log loss, change vs the main model in % (negative = better). Hand reading = nats gained on the true combo of shown hands (selected sample on PS/FTP/IPN: compare models only).

## all %

```
model  v8_all      v9
site                 
ABS   -0.4309 -0.4853
FTP   -0.3572 -0.4057
IPN   -0.2767 -0.3378
ONG   -0.4601 -0.5001
PS    -0.3610 -0.4264
PTY   -0.3734 -0.4071
```

## pre %

```
model  v8_all      v9
site                 
ABS   -0.2866 -0.3186
FTP   -0.1931 -0.2214
IPN   -0.1541 -0.2052
ONG   -0.2778 -0.2979
PS    -0.2044 -0.2496
PTY   -0.2458 -0.2502
```

## flop %

```
model  v8_all      v9
site                 
ABS   -0.5428 -0.5236
FTP   -0.5497 -0.6084
IPN   -0.4385 -0.4853
ONG   -0.5285 -0.5826
PS    -0.3526 -0.4270
PTY   -0.4024 -0.4626
```

## turn %

```
model  v8_all      v9
site                 
ABS   -0.6717 -0.8325
FTP   -0.9368 -1.0202
IPN   -0.5510 -0.6930
ONG   -0.9463 -1.0045
PS    -0.7848 -0.9481
PTY   -0.8443 -0.9843
```

## river %

```
model  v8_all      v9
site                 
ABS   -1.1058 -1.4218
FTP   -0.9618 -1.1903
IPN   -0.9236 -1.0239
ONG   -1.5643 -1.7617
PS    -1.4130 -1.5175
PTY   -1.1030 -1.2468
```

## hand reading

```
model  v8_all      v9
site                 
ABS    1.3170  1.3427
FTP    1.4221  1.4493
IPN    1.4287  1.4592
ONG    1.3172  1.3443
PS     1.2602  1.2893
PTY    1.4174  1.4402
```

## size loss

```
model  v8_all      v9
site                 
ABS       NaN  0.9211
FTP       NaN  0.9126
IPN       NaN  0.8886
ONG       NaN  0.9627
PS        NaN  0.8453
PTY       NaN  0.9130
```

## sizer

```
model  v8_all      v9
site                 
ABS       NaN  0.9228
FTP       NaN  0.9142
IPN       NaN  0.8899
ONG       NaN  0.9636
PS        NaN  0.8470
PTY       NaN  0.9146
```

## size %

```
model  v8_all      v9
site                 
ABS       NaN -0.1864
FTP       NaN -0.1680
IPN       NaN -0.1431
ONG       NaN -0.0900
PS        NaN -0.2002
PTY       NaN -0.1840
```

## size pre %

```
model  v8_all      v9
site                 
ABS       NaN -0.1145
FTP       NaN -0.1310
IPN       NaN -0.1259
ONG       NaN  0.0046
PS        NaN -0.2113
PTY       NaN -0.1610
```

## size flop %

```
model  v8_all      v9
site                 
ABS       NaN -0.1056
FTP       NaN -0.0569
IPN       NaN -0.0795
ONG       NaN -0.0705
PS        NaN -0.0601
PTY       NaN -0.1281
```

## size turn %

```
model  v8_all      v9
site                 
ABS       NaN -0.1132
FTP       NaN -0.1858
IPN       NaN -0.1992
ONG       NaN -0.1729
PS        NaN -0.0498
PTY       NaN -0.1609
```

## size river %

```
model  v8_all      v9
site                 
ABS       NaN -0.7448
FTP       NaN -0.6099
IPN       NaN -0.3015
ONG       NaN -0.5297
PS        NaN -0.6545
PTY       NaN -0.4454
```

## All sites pooled

```
v8_all: loss 0.62536 vs main 0.62770 (-0.373%)
v9: loss 0.62504 vs main 0.62770 (-0.423%)
```