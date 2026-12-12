# Bet-size model `models/sizing_v2`

Test: 772,400 bets/raises. Log loss 0.9099 vs lookup table 1.4806 (38.5% better); accuracy 64.4% vs 41.9%; within one bucket 85.9% vs 73.1%. Calibration error 0.18 pts.

## Slices

```
         value   rows  logloss_model  logloss_table  acc_model  acc_table  acc_within_1_model  acc_within_1_table  ll_gain_pct
           all 772400         0.9099         1.4806     0.6441     0.4194              0.8593              0.7310      38.5495
       preflop 427958         0.8390         1.5305     0.6878     0.4389              0.8602              0.6677      45.1781
  postflop bet 300703         1.0076         1.4324     0.5890     0.4001              0.8594              0.8165      29.6542
postflop raise  43739         0.9309         1.3251     0.5947     0.3615              0.8504              0.7635      29.7469
       preflop 427958         0.8390         1.5305     0.6878     0.4389              0.8602              0.6677      45.1781
          turn  95565         1.0388         1.4756     0.5714     0.3427              0.8560              0.7819      29.5999
          flop 191309         0.8940         1.3351     0.6353     0.4593              0.8844              0.8693      33.0393
         river  57568         1.2752         1.6025     0.4687     0.2693              0.7753              0.6581      20.4233
           FTP 139021         0.9137         1.5121     0.6405     0.4183              0.8431              0.7387      39.5753
           IPN 250969         0.8931         1.4562     0.6541     0.4465              0.8635              0.7659      38.6696
           PTY 180069         0.9179         1.4842     0.6365     0.3879              0.8620              0.6875      38.1572
            PS  61137         0.8425         1.4009     0.6628     0.4693              0.8349              0.7075      39.8573
           ONG 124554         0.9588         1.5290     0.6313     0.3963              0.8788              0.7260      37.2935
           ABS  16650         0.9264         1.4808     0.6318     0.3503              0.8477              0.7356      37.4355
        400NLH 159911         0.8661         1.4535     0.6673     0.4568              0.8717              0.7597      40.4087
        100NLH 114553         0.8793         1.4215     0.6524     0.4317              0.8486              0.7372      38.1382
         25NLH  70860         0.9902         1.5765     0.6014     0.2893              0.8017              0.5964      37.1860
        200NLH 223696         0.9528         1.4730     0.6264     0.4173              0.8650              0.7389      35.3178
         50NLH  47436         0.9295         1.4926     0.6230     0.3531              0.8142              0.6267      37.7241
        600NLH  63982         0.8762         1.4764     0.6612     0.4645              0.8719              0.7670      40.6531
       1000NLH  91962         0.8708         1.5431     0.6683     0.4473              0.8963              0.7868      43.5656
```

## Actual vs predicted bucket share per context (test)

```
       context              bucket  actual  predicted
       preflop      pre min (<=2x)  0.1102     0.1118
       preflop           pre ~2.5x  0.0533     0.0477
       preflop             pre ~3x  0.4083     0.4193
       preflop           pre ~3.5x  0.1841     0.1809
       preflop             pre ~4x  0.1521     0.1458
       preflop           pre 4.5x+  0.0641     0.0665
       preflop              all-in  0.0280     0.0279
  postflop bet        bet <40% pot  0.1261     0.1252
  postflop bet        bet ~50% pot  0.2686     0.2697
  postflop bet        bet ~70% pot  0.4053     0.4004
  postflop bet            bet ~pot  0.1491     0.1540
  postflop bet bet overbet (>115%)  0.0238     0.0238
  postflop bet              all-in  0.0271     0.0270
postflop raise    raise min (<=2x)  0.2224     0.2247
postflop raise         raise ~2-3x  0.3052     0.3004
postflop raise        raise 3.25x+  0.2753     0.2785
postflop raise              all-in  0.1971     0.1965
```

## Top features (gain share)

```
               index  gain
          to_call_bb 0.164
             board_n 0.147
              pot_bb 0.086
      hero_open_mult 0.064
  hero_open_min_rate 0.058
            pot_odds 0.056
    last_raise_to_bb 0.046
                 spr 0.040
       hero_bet_frac 0.037
           hero_limp 0.036
board_max_rank_count 0.032
            stack_bb 0.019
 callers_since_raise 0.019
                site 0.016
             limpers 0.013
```

## Leak check: gain vs v1 by player history (test rows)

Measured on the sizing_v2 trained before the posted-blind fix (2026-12-11); sizing_v1 has since been deleted, so it
was not rerun. The retrained model scores within 0.1% of it overall.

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
