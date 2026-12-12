# What matters most to the model's decisions

2,000 test-player decisions (ABS, FTP, ONG, PS, PTY; 500 per street, seed 0), built by scripts/explain_importance.py in 8 min. One input changed at a time, same model; effect = share of decisions that change (total variation distance between the action distributions). Script docstring has the exact changes.

Mean effect:

```
                  preflop   flop   turn  river    all
your stats          16.2%   7.2%   5.9%   6.1%   8.9%
opponents' stats     1.2%   1.0%   1.0%   0.9%   1.0%
stacks               0.9%   1.3%   2.0%   1.5%   1.4%
bet faced x2        10.5%  12.1%  14.4%  12.6%  12.2%
stakes               0.9%   0.8%   0.8%   0.7%   0.8%
cards               37.6%  21.2%  16.5%  19.2%  19.9%
```

Share of spots where the change moves more than 10% of decisions:

```
                  preflop   flop   turn  river    all
your stats          72.6%  24.4%  20.6%  20.4%  34.5%
opponents' stats     0.0%   0.0%   0.0%   0.0%   0.0%
stacks               1.2%   2.4%   3.4%   2.6%   2.4%
bet faced x2        32.8%  68.8%  79.3%  66.4%  59.7%
stakes               0.0%   0.0%   0.0%   0.0%   0.0%
cards               81.6%  60.2%  60.6%  70.9%  66.6%
```

Spots measured:

```
                  preflop  flop  turn  river   all
your stats            500   500   500    500  2000
opponents' stats      500   500   500    500  2000
stacks                500   498   497    492  1987
bet faced x2          186   173   135    119   613
stakes                500   500   500    500  2000
cards                  38   108   188    285   619
```

'cards' is measured only on spots whose cards are known (hands that reached showdown), so it is a selected sample. 'bet faced x2' only on spots facing a bet where doubling it is legal.
