# Card-dependent preflop sizing probe `models/sizing_cards_probe`

Shown preflop raises only (naive: showdown selection not corrected). Test rows 66,490.

## Log loss / accuracy on shown test rows

```
              slice                model  rows  logloss    acc  within_1
          all shown               public 66490   0.9299 0.6525    0.8152
          all shown                cards 66490   0.9102 0.6594    0.8245
          all shown sizing_v2 (all rows) 66490   0.9612 0.6443    0.8168
open (no raise yet)               public 46510   0.8728 0.6724    0.8272
open (no raise yet)                cards 46510   0.8520 0.6795    0.8367
open (no raise yet) sizing_v2 (all rows) 46510   0.8952 0.6697    0.8293
              3-bet               public 14304   1.1175 0.5788    0.7898
              3-bet                cards 14304   1.1016 0.5845    0.7989
              3-bet sizing_v2 (all rows) 14304   1.1685 0.5542    0.7930
             4-bet+               public  5676   0.9255 0.6757    0.7810
             4-bet+                cards  5676   0.9050 0.6838    0.7891
             4-bet+ sizing_v2 (all rows)  5676   0.9799 0.6633    0.7741
         not all-in               public 58509   0.9782 0.6264    0.8082
         not all-in                cards 58509   0.9598 0.6335    0.8184
         not all-in sizing_v2 (all rows) 58509   0.9830 0.6270    0.8131
```

## Average open size (x the bet faced) by hand group, unopened non-all-in opens

```
            hands  rows  actual  cards  public  actual_min_share
            AA-QQ  4740   3.405  3.412   3.329             0.095
            JJ-99  3983   3.453  3.453   3.337             0.082
            88-22  4617   3.239  3.248   3.241             0.132
               AK  3361   3.457  3.470   3.322             0.082
            AQ-AJ  5107   3.358  3.358   3.284             0.107
suited connectors  1464   3.143  3.165   3.245             0.143
     weak offsuit   225   2.776  2.820   2.924             0.311
```

## Card model: top features (gain share)

```
              index  gain
 hero_open_min_rate 0.152
                spr 0.148
     hero_open_mult 0.117
             pot_bb 0.074
callers_since_raise 0.049
         hand_class 0.049
   last_raise_to_bb 0.046
    hero_allin_rate 0.038
          hero_limp 0.032
  hero_reraise_mult 0.029
               site 0.028
           stack_bb 0.023
```
