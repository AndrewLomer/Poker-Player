# End-to-end API evaluation (test split)

36,115 test decisions from 33 site x stakes folders (ABS, FTP, IPN, ONG, PS, PTY; iPoker with unknown stacks). Built by scripts/eval_api.py in 26 min. Test decisions the API rejected as illegal states (skipped): {"ABS": 35, "FTP": 63, "ONG": 18, "PTY": 15}.

## Public path (no hero cards), as an API user without cards gets it

```
         decisions  action loss  action acc    raises  size loss  size acc  joint loss  p=0 events
all     36115.0000       0.6363      0.7152 7270.0000     0.8774    0.6590      0.8129      4.0000
ABS      5893.0000       0.6436      0.7037 1321.0000     0.7454    0.7184      0.8107      1.0000
FTP      5685.0000       0.6095      0.7379 1021.0000     0.9347    0.6317      0.7773      0.0000
IPN      5597.0000       0.6374      0.7104 1200.0000     0.8256    0.6992      0.8144      0.0000
ONG      4393.0000       0.6645      0.6934  940.0000     1.0303    0.5766      0.8850      1.0000
PS       6534.0000       0.6343      0.7202 1347.0000     0.9023    0.6295      0.8203      1.0000
PTY      8013.0000       0.6355      0.7187 1441.0000     0.8778    0.6718      0.7933      1.0000
flop     6323.0000       0.6302      0.6941 1763.0000     0.8529    0.6546      0.8680      2.0000
preflop 24434.0000       0.6350      0.7339 4037.0000     0.8060    0.7000      0.7682      0.0000
river    2064.0000       0.6629      0.6594  571.0000     1.2257    0.4956      1.0019      2.0000
turn     3294.0000       0.6411      0.6515  899.0000     1.0249    0.5873      0.9208      0.0000
```

## API vs raw component models on the same rows

```
 API action loss  neural main  LightGBM main  API size loss  sizing_v2
          0.6363       0.6358         0.6369         0.8774     0.8775
```

The API gives folding when checking is free probability 0 (a design choice). Real players did it 4 times in 8,570 free-check spots; those rows score at the 1e-6 floor. Without the 4 rows the API gave probability 0: API 0.63486 vs the raw action model 0.63518, so the rule costs 0.00146 nats per decision and the rest of the API adds no error.
