# Bet-size model `/tmp/claude-1000/s/050714808785/scratchpad/sizing_smoke_model`

Test: 599 bets/raises. Log loss 1.0195 vs lookup table 1.3861 (26.4% better); accuracy 59.4% vs 45.9%; within one bucket 77.6% vs 70.3%. Calibration error 0.60 pts.

## Slices

```
         value  rows  logloss_model  logloss_table  acc_model  acc_table  acc_within_1_model  acc_within_1_table  ll_gain_pct
           all   599         1.0195         1.3861     0.5943     0.4591              0.7763              0.7028      26.4488
       preflop   341         0.9694         1.3540     0.6129     0.5279              0.7361              0.6364      28.4085
  postflop bet   229         1.1097         1.4362     0.5590     0.3843              0.8297              0.8122      22.7305
postflop raise    29         0.8968         1.3684     0.6552     0.2414              0.8276              0.6207      34.4629
       preflop   341         0.9694         1.3540     0.6129     0.5279              0.7361              0.6364      28.4085
          turn    84         1.1472         1.5281     0.5476     0.2738              0.7857              0.6786      24.9262
          flop   130         0.9582         1.3109     0.6385     0.4538              0.9000              0.8615      26.9067
         river    44         1.3457         1.5863     0.4091     0.2955              0.7045              0.7955      15.1665
           FTP   150         0.7050         1.0320     0.7533     0.7000              0.9067              0.8933      31.6866
           IPN   222         1.0815         1.4293     0.6126     0.4865              0.8108              0.7613      24.3301
           PTY   168         1.1303         1.5281     0.5119     0.2738              0.7024              0.5000      26.0288
            PS    59         1.2703         1.7200     0.3559     0.2712              0.5254              0.5763      26.1451
        400NLH   150         0.7050         1.0320     0.7533     0.7000              0.9067              0.8933      31.6866
        100NLH    87         1.0976         1.4845     0.6092     0.4483              0.7701              0.7241      26.0597
         25NLH   168         1.1303         1.5281     0.5119     0.2738              0.7024              0.5000      26.0288
        200NLH    52         1.1758         1.3757     0.5192     0.5192              0.8269              0.8269      14.5301
         50NLH    59         1.2703         1.7200     0.3559     0.2712              0.5254              0.5763      26.1451
        600NLH    83         1.0056         1.4050     0.6747     0.5060              0.8434              0.7590      28.4265
```

## Actual vs predicted bucket share per context (test)

```
       context              bucket  actual  predicted
       preflop      pre min (<=2x)  0.1378     0.1094
       preflop           pre ~2.5x  0.0088     0.0212
       preflop             pre ~3x  0.4927     0.4191
       preflop           pre ~3.5x  0.1026     0.1328
       preflop             pre ~4x  0.1642     0.2219
       preflop           pre 4.5x+  0.0557     0.0635
       preflop              all-in  0.0381     0.0320
  postflop bet        bet <40% pot  0.1441     0.1500
  postflop bet        bet ~50% pot  0.2795     0.2618
  postflop bet        bet ~70% pot  0.4017     0.3734
  postflop bet            bet ~pot  0.1397     0.1492
  postflop bet bet overbet (>115%)  0.0087     0.0393
  postflop bet              all-in  0.0262     0.0264
postflop raise    raise min (<=2x)  0.2069     0.2013
postflop raise         raise ~2-3x  0.2759     0.3444
postflop raise        raise 3.25x+  0.2759     0.2388
postflop raise              all-in  0.2414     0.2154
```

## Top features (gain share)

```
               index  gain
          to_call_bb 0.189
             board_n 0.109
              pot_bb 0.071
           hero_limp 0.067
    last_raise_to_bb 0.055
                 spr 0.051
 callers_since_raise 0.033
            stack_bb 0.027
    to_call_frac_pot 0.024
board_max_rank_count 0.023
           hero_vpip 0.022
     hero_hands_seen 0.021
            pot_odds 0.018
       hero_threebet 0.017
   hero_fold_to_3bet 0.016
```
