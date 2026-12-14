# Do players adjust to their opponents? (test split, non-IPN)

Real action rate vs the main model's predicted rate on the same test rows, by the villain's stats (last bettor / raiser, else the only opponent; from earlier hands). Model = LightGBM main probabilities, the base the neural model builds on. Built by scripts/opponent_effect.py.

## How much history backs the stats

| street | villain known | villain earlier hands (25% / median / 75%) | acting player median |
|---|---|---|---|
| preflop | 47% | 295 / 1,630 / 6,443 | 1,807 |
| flop | 85% | 153 / 822 / 4,156 | 843 |
| turn | 91% | 137 / 701 / 3,635 | 792 |
| river | 94% | 128 / 639 / 3,313 | 748 |

## BB facing a steal (CO/BTN/SB single open): fold %

By villain `vil_pfr` quintile (villain >= 200 hands, n = 82,933), and for scale by the acting player's own VPIP:

| villain bin | n | real | model | | own VPIP bin | real | model |
|---|---|---|---|---|---|---|---|
| 0.00-0.13 | 16,587 | 72.0 | 72.2 | | 0.02-0.20 | 81.0 | 81.2 |
| 0.13-0.16 | 16,586 | 69.9 | 70.1 | | 0.20-0.22 | 76.9 | 77.5 |
| 0.16-0.19 | 16,587 | 69.4 | 69.2 | | 0.22-0.25 | 74.8 | 75.5 |
| 0.19-0.21 | 16,586 | 68.4 | 68.4 | | 0.25-0.30 | 69.9 | 70.4 |
| 0.21-0.61 | 16,587 | 67.3 | 67.1 | | 0.30-0.87 | 56.0 | 54.9 |

Extreme villains (>= 500 hands): `vil_pfr` < 0.08: real 72.4 ± 1.9 (n 2,176), model 74.3; > 0.35: real 66.2 ± 4.3 (n 462), model 66.3.

## Heads-up flop facing a c-bet: fold %

By villain `vil_cbet` quintile (villain >= 200 hands, n = 48,588), and for scale by the acting player's own VPIP:

| villain bin | n | real | model | | own VPIP bin | real | model |
|---|---|---|---|---|---|---|---|
| 0.08-0.59 | 9,718 | 49.9 | 50.0 | | 0.05-0.21 | 52.5 | 53.0 |
| 0.59-0.67 | 9,717 | 48.6 | 48.8 | | 0.21-0.26 | 48.7 | 49.9 |
| 0.67-0.72 | 9,718 | 47.9 | 48.3 | | 0.26-0.32 | 50.8 | 48.3 |
| 0.72-0.79 | 9,717 | 47.5 | 48.1 | | 0.32-0.43 | 46.0 | 48.1 |
| 0.79-0.99 | 9,718 | 48.1 | 48.1 | | 0.43-0.90 | 45.9 | 46.8 |

Extreme villains (>= 500 hands): `vil_cbet` < 0.45: real 49.3 ± 2.8 (n 1,208), model 51.2; > 0.9: real 48.1 ± 2.9 (n 1,132), model 47.4.

## Heads-up flop c-bet chance (checked to the preflop raiser): bet/raise %

By villain `vil_vpip` quintile (villain >= 200 hands, n = 54,574), and for scale by the acting player's own VPIP:

| villain bin | n | real | model | | own VPIP bin | real | model |
|---|---|---|---|---|---|---|---|
| 0.06-0.21 | 10,915 | 70.2 | 69.4 | | 0.02-0.20 | 72.3 | 71.4 |
| 0.21-0.26 | 10,915 | 68.9 | 68.6 | | 0.20-0.23 | 70.5 | 69.9 |
| 0.26-0.33 | 10,914 | 69.7 | 68.9 | | 0.23-0.26 | 71.1 | 70.4 |
| 0.33-0.45 | 10,915 | 69.3 | 68.8 | | 0.26-0.34 | 68.9 | 67.7 |
| 0.45-0.93 | 10,915 | 67.7 | 67.0 | | 0.34-0.84 | 65.6 | 64.3 |

Extreme villains (>= 500 hands): `vil_vpip` < 0.15: real 69.9 ± 2.4 (n 1,460), model 69.6; > 0.55: real 65.8 ± 1.7 (n 2,972), model 64.3.

## Heads-up river facing a bet: fold %

By villain `vil_af` quintile (villain >= 200 hands, n = 25,747), and for scale by the acting player's own VPIP:

| villain bin | n | real | model | | own VPIP bin | real | model |
|---|---|---|---|---|---|---|---|
| 0.36-1.77 | 5,150 | 54.6 | 56.4 | | 0.03-0.20 | 54.6 | 56.5 |
| 1.77-2.20 | 5,149 | 54.2 | 54.6 | | 0.20-0.24 | 55.5 | 56.9 |
| 2.20-2.64 | 5,149 | 54.3 | 54.5 | | 0.24-0.29 | 54.9 | 55.3 |
| 2.64-3.21 | 5,149 | 53.3 | 53.6 | | 0.29-0.40 | 52.5 | 53.5 |
| 3.21-22.26 | 5,150 | 51.2 | 52.4 | | 0.40-0.90 | 53.1 | 53.6 |

Extreme villains (>= 500 hands): `vil_af` < 1.2: real 56.0 ± 3.8 (n 663), model 59.5; > 5.0: real 53.7 ± 5.2 (n 356), model 52.3.

## Residual: does the model under-use the villain's stats?

All heads-up postflop spots facing a bet (villain >= 200 hands, n = 154,825): real minus model fold %, by villain-stat decile. A trend would mean real players react more than the model.

- `vil_af`: -0.5, -0.4, +0.2, -0.6, -0.4, +0.0, -0.0, -1.3, -0.4, +0.5
- `vil_vpip`: +0.0, -0.6, -0.2, -0.4, +0.1, -0.1, -0.4, +0.0, -0.5, -0.9
- `vil_cbet`: -0.4, +0.3, -0.2, -0.2, -0.7, -0.4, -0.1, -0.5, -0.3, -0.3
