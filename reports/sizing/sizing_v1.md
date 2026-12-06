# Bet-size model `models/sizing_v1`

Test: 772,390 bets/raises. Log loss 1.1273 vs lookup table 1.4809 (23.9% better); accuracy 53.8% vs 41.9%; within one bucket 79.6% vs 73.1%. Calibration error 0.42 pts.

## Slices

```
         value   rows  logloss_model  logloss_table  acc_model  acc_table  acc_within_1_model  acc_within_1_table  ll_gain_pct
           all 772390         1.1273         1.4809     0.5381     0.4193              0.7964              0.7309      23.8756
       preflop 427956         1.1641         1.5305     0.5348     0.4389              0.7727              0.6677      23.9401
  postflop bet 300696         1.0960         1.4330     0.5392     0.3999              0.8251              0.8163      23.5158
postflop raise  43738         0.9830         1.3251     0.5627     0.3615              0.8315              0.7635      25.8206
       preflop 427956         1.1641         1.5305     0.5348     0.4389              0.7727              0.6677      23.9401
          turn  95562         1.1133         1.4759     0.5320     0.3427              0.8265              0.7816      24.5691
          flop 191305         0.9968         1.3358     0.5776     0.4591              0.8480              0.8692      25.3822
         river  57567         1.3113         1.6027     0.4412     0.2691              0.7514              0.6578      18.1841
           FTP 139016         1.0948         1.5122     0.5472     0.4183              0.7995              0.7386      27.6065
           IPN 250969         1.1629         1.4564     0.5322     0.4465              0.7950              0.7658      20.1544
           PTY 180069         1.1093         1.4844     0.5410     0.3878              0.8018              0.6874      25.2711
            PS  61137         1.0043         1.4010     0.5915     0.4694              0.7762              0.7075      28.3158
           ONG 124549         1.1892         1.5295     0.5061     0.3960              0.7973              0.7259      22.2496
           ABS  16650         1.0478         1.4807     0.5626     0.3501              0.8008              0.7359      29.2372
        400NLH 159911         1.1115         1.4537     0.5414     0.4567              0.7976              0.7596      23.5378
        100NLH 114553         1.0998         1.4216     0.5473     0.4318              0.7753              0.7371      22.6402
         25NLH  70856         1.1573         1.5768     0.5115     0.2893              0.7396              0.5963      26.6031
        200NLH 223691         1.1454         1.4734     0.5268     0.4171              0.8089              0.7388      22.2593
         50NLH  47435         1.0905         1.4929     0.5444     0.3530              0.7396              0.6265      26.9556
        600NLH  63982         1.0987         1.4765     0.5669     0.4645              0.8192              0.7670      25.5897
       1000NLH  91962         1.1609         1.5433     0.5454     0.4472              0.8474              0.7867      24.7747
```

## Actual vs predicted bucket share per context (test)

```
       context              bucket  actual  predicted
       preflop      pre min (<=2x)  0.1102     0.1042
       preflop           pre ~2.5x  0.0533     0.0449
       preflop             pre ~3x  0.4083     0.4136
       preflop           pre ~3.5x  0.1841     0.1878
       preflop             pre ~4x  0.1521     0.1529
       preflop           pre 4.5x+  0.0641     0.0687
       preflop              all-in  0.0280     0.0280
  postflop bet        bet <40% pot  0.1259     0.1229
  postflop bet        bet ~50% pot  0.2682     0.2646
  postflop bet        bet ~70% pot  0.4053     0.4017
  postflop bet            bet ~pot  0.1494     0.1588
  postflop bet bet overbet (>115%)  0.0241     0.0250
  postflop bet              all-in  0.0271     0.0270
postflop raise    raise min (<=2x)  0.2224     0.2297
postflop raise         raise ~2-3x  0.3052     0.2954
postflop raise        raise 3.25x+  0.2753     0.2805
postflop raise              all-in  0.1971     0.1944
```

## Top features (gain share)

```
               index  gain
          to_call_bb 0.211
             board_n 0.142
              pot_bb 0.086
           hero_limp 0.076
    last_raise_to_bb 0.067
                 spr 0.050
 callers_since_raise 0.035
board_max_rank_count 0.035
            stack_bb 0.031
    to_call_frac_pot 0.027
                site 0.024
           hero_vpip 0.017
           big_blind 0.014
          facing_bet 0.014
     hero_hands_seen 0.011
```
