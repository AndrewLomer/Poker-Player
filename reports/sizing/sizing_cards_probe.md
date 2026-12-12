# Card-dependent preflop sizing probe `models/sizing_cards_probe`

Shown preflop raises only (naive: showdown selection not corrected). Test rows 66,492.

## Log loss / accuracy on shown test rows

```
              slice                model  rows  logloss    acc  within_1
          all shown               public 66492   0.9281 0.6538    0.8165
          all shown                cards 66492   0.9083 0.6600    0.8250
          all shown sizing_v2 (all rows) 66492   0.9615 0.6440    0.8164
open (no raise yet)               public 46512   0.8708 0.6732    0.8284
open (no raise yet)                cards 46512   0.8495 0.6814    0.8364
open (no raise yet) sizing_v2 (all rows) 46512   0.8956 0.6688    0.8281
              3-bet               public 14304   1.1163 0.5817    0.7920
              3-bet                cards 14304   1.1002 0.5832    0.8017
              3-bet sizing_v2 (all rows) 14304   1.1700 0.5549    0.7947
             4-bet+               public  5676   0.9238 0.6771    0.7803
             4-bet+                cards  5676   0.9066 0.6788    0.7900
             4-bet+ sizing_v2 (all rows)  5676   0.9767 0.6649    0.7750
         not all-in               public 58511   0.9765 0.6276    0.8093
         not all-in                cards 58511   0.9576 0.6343    0.8186
         not all-in sizing_v2 (all rows) 58511   0.9834 0.6267    0.8128
```

## Average open size (x the bet faced) by hand group, unopened non-all-in opens

```
            hands  rows  actual  cards  public  actual_min_share
            AA-QQ  4740   3.405  3.411   3.329             0.095
            JJ-99  3983   3.453  3.451   3.335             0.082
            88-22  4617   3.239  3.248   3.240             0.132
               AK  3361   3.457  3.469   3.323             0.082
            AQ-AJ  5107   3.358  3.358   3.282             0.107
suited connectors  1464   3.143  3.163   3.241             0.143
     weak offsuit   225   2.776  2.812   2.918             0.311
```

## Card model: top features (gain share)

```
              index  gain
 hero_open_min_rate 0.144
                spr 0.134
     hero_open_mult 0.112
             pot_bb 0.070
callers_since_raise 0.064
   last_raise_to_bb 0.054
         hand_class 0.047
    hero_allin_rate 0.035
  hero_reraise_mult 0.033
          hero_limp 0.030
           stack_bb 0.026
           pot_odds 0.026
```
