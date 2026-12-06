# Bet-size model `models/sizing_v2`

Test: 772,390 bets/raises. Log loss 0.9089 vs lookup table 1.4809 (38.6% better); accuracy 64.4% vs 41.9%; within one bucket 85.9% vs 73.1%. Calibration error 0.14 pts.

## Slices

```
         value   rows  logloss_model  logloss_table  acc_model  acc_table  acc_within_1_model  acc_within_1_table  ll_gain_pct
           all 772390         0.9089         1.4809     0.6437     0.4193              0.8594              0.7309      38.6232
       preflop 427956         0.8375         1.5305     0.6868     0.4389              0.8603              0.6677      45.2776
  postflop bet 300696         1.0070         1.4330     0.5897     0.3999              0.8593              0.8163      29.7261
postflop raise  43738         0.9333         1.3251     0.5929     0.3615              0.8508              0.7635      29.5704
       preflop 427956         0.8375         1.5305     0.6868     0.4389              0.8603              0.6677      45.2776
          turn  95562         1.0376         1.4759     0.5729     0.3427              0.8567              0.7816      29.7008
          flop 191305         0.8946         1.3358     0.6350     0.4591              0.8840              0.8692      33.0319
         river  57567         1.2740         1.6027     0.4695     0.2691              0.7750              0.6578      20.5103
           FTP 139016         0.9177         1.5122     0.6383     0.4183              0.8422              0.7386      39.3176
           IPN 250969         0.8864         1.4564     0.6547     0.4465              0.8631              0.7658      39.1343
           PTY 180069         0.9183         1.4844     0.6384     0.3878              0.8636              0.6874      38.1372
            PS  61137         0.8433         1.4010     0.6612     0.4694              0.8344              0.7075      39.8085
           ONG 124549         0.9613         1.5295     0.6278     0.3960              0.8788              0.7259      37.1477
           ABS  16650         0.9228         1.4807     0.6352     0.3501              0.8461              0.7359      37.6774
        400NLH 159911         0.8698         1.4537     0.6649     0.4567              0.8708              0.7596      40.1687
        100NLH 114553         0.8827         1.4216     0.6507     0.4318              0.8479              0.7371      37.9128
         25NLH  70856         0.9872         1.5768     0.6013     0.2893              0.8018              0.5963      37.3897
        200NLH 223691         0.9528         1.4734     0.6274     0.4171              0.8662              0.7388      35.3313
         50NLH  47435         0.9276         1.4929     0.6229     0.3530              0.8143              0.6265      37.8633
        600NLH  63982         0.8777         1.4765     0.6602     0.4645              0.8727              0.7670      40.5575
       1000NLH  91962         0.8548         1.5433     0.6698     0.4472              0.8955              0.7867      44.6141
```

## Actual vs predicted bucket share per context (test)

```
       context              bucket  actual  predicted
       preflop      pre min (<=2x)  0.1102     0.1126
       preflop           pre ~2.5x  0.0533     0.0489
       preflop             pre ~3x  0.4083     0.4172
       preflop           pre ~3.5x  0.1841     0.1815
       preflop             pre ~4x  0.1521     0.1456
       preflop           pre 4.5x+  0.0641     0.0664
       preflop              all-in  0.0280     0.0278
  postflop bet        bet <40% pot  0.1259     0.1251
  postflop bet        bet ~50% pot  0.2682     0.2691
  postflop bet        bet ~70% pot  0.4053     0.4000
  postflop bet            bet ~pot  0.1494     0.1548
  postflop bet bet overbet (>115%)  0.0241     0.0241
  postflop bet              all-in  0.0271     0.0270
postflop raise    raise min (<=2x)  0.2224     0.2252
postflop raise         raise ~2-3x  0.3052     0.2998
postflop raise        raise 3.25x+  0.2753     0.2787
postflop raise              all-in  0.1971     0.1962
```

## Top features (gain share)

```
               index  gain
          to_call_bb 0.168
             board_n 0.144
              pot_bb 0.086
      hero_open_mult 0.065
  hero_open_min_rate 0.057
    last_raise_to_bb 0.048
                 spr 0.040
           hero_limp 0.038
       hero_bet_frac 0.036
board_max_rank_count 0.032
          facing_bet 0.028
 callers_since_raise 0.022
    to_call_frac_pot 0.020
            stack_bb 0.019
                site 0.017
```

## Leak check: gain vs v1 by player history (test rows)

| Earlier opens (preflop rows) | Rows | v1 | v2 | Gain |
|---|---|---|---|---|
| 0 | 5,504 | 1.376 | 1.350 | 1.8% |
| 1-4 | 15,275 | 1.344 | 1.176 | 12.5% |
| 5-19 | 31,418 | 1.288 | 1.040 | 19.2% |
| 20-99 | 67,725 | 1.182 | 0.910 | 23.0% |
| 100-499 | 113,492 | 1.104 | 0.794 | 28.1% |
| 500+ | 194,542 | 1.153 | 0.764 | 33.7% |

| Earlier bets (postflop rows) | Rows | v1 | v2 | Gain |
|---|---|---|---|---|
| 0 | 6,950 | 1.267 | 1.265 | 0.2% |
| 1-4 | 17,931 | 1.271 | 1.220 | 4.1% |
| 5-19 | 40,421 | 1.228 | 1.156 | 5.9% |
| 20-99 | 84,851 | 1.177 | 1.089 | 7.4% |
| 100-499 | 106,027 | 1.053 | 0.955 | 9.2% |
| 500+ | 88,254 | 0.905 | 0.822 | 9.2% |

No history, no gain: the tendencies carry only earlier-hand information.
