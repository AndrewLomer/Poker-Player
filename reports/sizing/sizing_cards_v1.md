# Preflop card-dependent sizing `models/sizing_cards_v1`

Tilt of sizing_v2 by P_cards / P_public (both fit on shown raises), rescaled on first decisions so the policy_v4 raising range averages back to sizing_v2 (poker_player.models.CardSizer).

## 1. Log loss of the size on shown test raises (20,000 sampled)

Shown rows are a selected sample: the naive model is fit to exactly that selection.

```
         slice  rows  sizing_v2  naive   tilt  fixed
     all shown 20000     0.9578 0.9064 0.9495 0.9416
first decision 18158     0.9560 0.9087 0.9486 0.9399
later decision  1842     0.9755 0.8837 0.9584 0.9584
        all-in  2452     0.8245 0.5577 0.7903 0.8010
    not all-in 17548     0.9764 0.9551 0.9718 0.9613
```

## 2. All-in anchor (4,716 shown first-decision all-in raises; shown iff called, so unbiased)

Higher log P = the model better knows which hands shove.

```
              model  log P(shown class)  implied equity
         range only             -3.7979          0.6521
              naive             -3.7708          0.6404
               tilt             -3.7740          0.6387
              fixed             -3.7750          0.6386
shown hands (truth)                 NaN          0.6430
```

## 3. What the model says: 10,000 first-decision unopened raises (shown or not)

Average non-all-in open size, all-in share and min-raise share per hand group.

```
            hands  open x (fixed)  all-in % (fixed)  min-raise % (fixed)  open x (naive)  all-in % (naive)  min-raise % (naive)
            AA-QQ          3.2742            0.3109               9.4658          3.2484            0.4603              10.6242
            JJ-99          3.3089            0.5591               7.9192          3.2868            0.8899               8.8044
            88-22          3.2088            1.1000              10.8986          3.1774            2.0531              12.0648
               AK          3.3335            0.5944               7.6034          3.3134            0.9483               8.4321
            AQ-AJ          3.2765            0.5645               8.5863          3.2532            0.9347               9.5418
suited connectors          3.1255            0.5850              14.1254          3.0919            1.0185              15.6272
     weak offsuit          3.0985            1.0094              16.3702          3.0516            2.1133              18.3566
```

All-in share of opens over the range (%): fixed 0.69, naive 1.27, tilt 0.76, sizing_v2 0.69
