# Card-dependent postflop sizing probe `models/sizing_cards_post_probe`

Shown postflop bets/raises only (naive: showdown selection not corrected). Test rows 105,355.

## Log loss / accuracy on shown test rows

```
               slice                model   rows  logloss    acc  within_1
           all shown               public 105355   1.0118 0.5850    0.8420
           all shown                cards 105355   0.9946 0.5914    0.8489
           all shown sizing_v2 (all rows) 105355   1.0404 0.5745    0.8394
                flop               public  47620   0.9274 0.6221    0.8596
                flop                cards  47620   0.9212 0.6270    0.8644
                flop sizing_v2 (all rows)  47620   0.9521 0.6132    0.8581
                turn               public  32662   1.0003 0.5907    0.8480
                turn                cards  32662   0.9891 0.5936    0.8521
                turn sizing_v2 (all rows)  32662   1.0319 0.5803    0.8476
               river               public  25073   1.1870 0.5071    0.8006
               river                cards  25073   1.1409 0.5210    0.8153
               river sizing_v2 (all rows)  25073   1.2191 0.4936    0.7933
    bet (not facing)               public  84803   1.0441 0.5754    0.8459
    bet (not facing)                cards  84803   1.0236 0.5826    0.8533
    bet (not facing) sizing_v2 (all rows)  84803   1.0658 0.5680    0.8446
raise (facing a bet)               public  20552   0.8783 0.6248    0.8260
raise (facing a bet)                cards  20552   0.8746 0.6277    0.8308
raise (facing a bet) sizing_v2 (all rows)  20552   0.9357 0.6013    0.8180
          not all-in               public  94035   1.0429 0.5646    0.8495
          not all-in                cards  94035   1.0244 0.5714    0.8567
          not all-in sizing_v2 (all rows)  94035   1.0584 0.5598    0.8520
```

## Bet size (pot fraction, non-all-in) and overbet/all-in share by hand group: shown bets

```
street                    hands  rows  actual frac  cards frac  public frac  actual overbet+allin %  cards overbet+allin %
  flop   air (no pair, no draw)  8227       0.6382      0.6401       0.6517                  7.2201                 6.9775
  flop            draw, no pair  3294       0.6675      0.6705       0.6764                  6.2234                 5.9564
  flop weak pair (2nd or lower)  7135       0.6304      0.6342       0.6585                  5.6622                 5.5557
  flop                 top pair  8076       0.6759      0.6756       0.6560                  4.4329                 4.9999
  flop                 overpair  3141       0.6866      0.6860       0.6585                  7.9274                 7.2696
  flop                 two pair  3586       0.6707      0.6693       0.6483                  5.6051                 5.4965
  flop              set / trips  1701       0.6346      0.6466       0.6537                  2.5279                 3.2296
  flop       straight or better   612       0.6679      0.6821       0.6755                  4.2484                 4.3523
 river   air (no pair, no draw)  3512       0.6238      0.6136       0.5952                  8.4282                 7.9033
 river weak pair (2nd or lower)  2098       0.4857      0.4874       0.5687                  6.1487                 5.9232
 river                 top pair  1851       0.5233      0.5306       0.5843                  5.0783                 5.6761
 river                 overpair   222       0.5159      0.5680       0.5686                 13.0631                14.7847
 river                 two pair  5441       0.5396      0.5437       0.5843                  7.0759                 7.2946
 river              set / trips  2183       0.6530      0.6400       0.6004                 12.1851                10.8908
 river       straight or better  5788       0.6755      0.6658       0.6049                 12.5086                12.3712
```

## Card model: top features (gain share)

```
             index   gain
        to_call_bb 0.1683
  last_raise_to_bb 0.1524
               spr 0.1243
     hero_bet_frac 0.0742
            pot_bb 0.0656
          pot_odds 0.0638
         hero_limp 0.0578
        hand_class 0.0514
          stack_bb 0.0322
hero_open_min_rate 0.0315
  to_call_frac_pot 0.0209
            street 0.0195
              site 0.0134
   hero_allin_rate 0.0122
            hs_cat 0.0092
```
