# Card-dependent postflop sizing probe `models/sizing_cards_post_probe`

Shown postflop bets/raises only (naive: showdown selection not corrected). Test rows 105,363.

## Log loss / accuracy on shown test rows

```
               slice                model   rows  logloss    acc  within_1
           all shown               public 105363   1.0110 0.5857    0.8423
           all shown                cards 105363   0.9930 0.5929    0.8493
           all shown sizing_v2 (all rows) 105363   1.0409 0.5737    0.8390
                flop               public  47624   0.9252 0.6232    0.8597
                flop                cards  47624   0.9182 0.6282    0.8645
                flop sizing_v2 (all rows)  47624   0.9519 0.6142    0.8591
                turn               public  32665   1.0007 0.5911    0.8482
                turn                cards  32665   0.9886 0.5934    0.8523
                turn sizing_v2 (all rows)  32665   1.0328 0.5769    0.8455
               river               public  25074   1.1874 0.5075    0.8015
               river                cards  25074   1.1408 0.5253    0.8166
               river sizing_v2 (all rows)  25074   1.2203 0.4926    0.7924
    bet (not facing)               public  84810   1.0434 0.5761    0.8457
    bet (not facing)                cards  84810   1.0216 0.5839    0.8534
    bet (not facing) sizing_v2 (all rows)  84810   1.0672 0.5668    0.8437
raise (facing a bet)               public  20553   0.8775 0.6253    0.8281
raise (facing a bet)                cards  20553   0.8749 0.6303    0.8323
raise (facing a bet) sizing_v2 (all rows)  20553   0.9321 0.6021    0.8197
          not all-in               public  94042   1.0422 0.5653    0.8499
          not all-in                cards  94042   1.0228 0.5729    0.8571
          not all-in sizing_v2 (all rows)  94042   1.0594 0.5588    0.8513
```

## Bet size (pot fraction, non-all-in) and overbet/all-in share by hand group: shown bets

```
street                    hands  rows  actual frac  cards frac  public frac  actual overbet+allin %  cards overbet+allin %
  flop   air (no pair, no draw)  8228       0.6376      0.6395       0.6514                  7.2193                 6.9108
  flop            draw, no pair  3295       0.6671      0.6701       0.6761                  6.2215                 5.8456
  flop weak pair (2nd or lower)  7135       0.6299      0.6343       0.6588                  5.6342                 5.5417
  flop                 top pair  8076       0.6754      0.6751       0.6560                  4.4081                 4.9671
  flop                 overpair  3141       0.6854      0.6854       0.6581                  7.8319                 7.2440
  flop                 two pair  3587       0.6698      0.6684       0.6481                  5.5478                 5.4256
  flop              set / trips  1701       0.6342      0.6451       0.6537                  2.5279                 3.1752
  flop       straight or better   612       0.6662      0.6806       0.6755                  4.2484                 4.3193
 river   air (no pair, no draw)  3513       0.6233      0.6144       0.5954                  8.3974                 7.9786
 river weak pair (2nd or lower)  2098       0.4856      0.4877       0.5679                  6.1487                 5.9370
 river                 top pair  1851       0.5233      0.5290       0.5835                  5.0783                 5.6635
 river                 overpair   222       0.5159      0.5690       0.5723                 13.0631                14.8527
 river                 two pair  5441       0.5395      0.5431       0.5847                  7.0575                 7.2613
 river              set / trips  2183       0.6526      0.6400       0.6007                 12.1393                10.9790
 river       straight or better  5788       0.6753      0.6650       0.6046                 12.5086                12.3214
```

## Card model: top features (gain share)

```
             index   gain
        to_call_bb 0.1571
  last_raise_to_bb 0.1557
               spr 0.1223
     hero_bet_frac 0.0748
            pot_bb 0.0647
          pot_odds 0.0645
         hero_limp 0.0549
        hand_class 0.0541
          stack_bb 0.0323
hero_open_min_rate 0.0318
  to_call_frac_pot 0.0206
            street 0.0195
              site 0.0130
   hero_allin_rate 0.0124
            hs_cat 0.0090
```
