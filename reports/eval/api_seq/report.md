# End-to-end API evaluation (test split)

36,115 test decisions from 33 site x stakes folders (ABS, FTP, IPN, ONG, PS, PTY; iPoker with unknown stacks). Built by scripts/eval_api.py in 32 min. Test decisions the API rejected as illegal states (skipped): {"ABS": 35, "FTP": 63, "ONG": 18, "PTY": 15}.

## Public path (no hero cards), as an API user without cards gets it

```
         decisions  action loss  action acc    raises  size loss  size acc  joint loss  p=0 events
all     36115.0000       0.6362      0.7157 7270.0000     0.8806    0.6574      0.8135      4.0000
ABS      5893.0000       0.6430      0.7058 1321.0000     0.7508    0.7222      0.8113      1.0000
FTP      5685.0000       0.6099      0.7344 1021.0000     0.9426    0.6200      0.7792      0.0000
IPN      5597.0000       0.6374      0.7109 1200.0000     0.8260    0.6917      0.8145      0.0000
ONG      4393.0000       0.6647      0.6970  940.0000     1.0557    0.5840      0.8906      1.0000
PS       6534.0000       0.6345      0.7218 1347.0000     0.8938    0.6347      0.8188      1.0000
PTY      8013.0000       0.6351      0.7186 1441.0000     0.8745    0.6648      0.7923      1.0000
flop     6323.0000       0.6301      0.6948 1763.0000     0.8539    0.6557      0.8682      2.0000
preflop 24434.0000       0.6352      0.7339 4037.0000     0.8123    0.6963      0.7694      0.0000
river    2064.0000       0.6617      0.6609  571.0000     1.2165    0.5079      0.9982      2.0000
turn     3294.0000       0.6401      0.6557  899.0000     1.0260    0.5806      0.9201      0.0000
```

## API vs raw component models on the same rows

```
 API action loss  neural main  LightGBM main  API size loss  sizing_v2
          0.6362       0.6357         0.6371         0.8806     0.8807
```

The API gives folding when checking is free probability 0 (a design choice). Real players did it 4 times in 8,570 free-check spots; those rows score at the 1e-6 floor. Without the 4 rows the API gave probability 0: API 0.63479 vs the raw action model 0.63512, so the rule costs 0.00146 nats per decision and the rest of the API adds no error.
