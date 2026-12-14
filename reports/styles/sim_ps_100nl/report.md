# Real-data styles at a simulated table: PS 100NLH

Seats: tight-aggressive, tight-passive, loose-aggressive, loose-passive, maniac, tight-aggressive. 30,000 hands on 128 tables (272,102 decisions, 14 min), 100 bb stacks, seed 0. Each seat starts with 1000 hands of its style's real history and keeps updating it. Built by scripts/style_table.py.

Each cell: simulated / real players of the style at full tables with the same number of players dealt (400 sampled decisions_v2 files; the fair target) / preset = the style's stats over all table sizes, which the model is given. bb/100 is the simulated win rate at this table.

| style | player-hands | VPIP | PFR | limp | 3-bet | fold to 3-bet | c-bet | AF | bb/100 |
|---|---|---|---|---|---|---|---|---|---|
| tight-aggressive | 59,224 | 15.9 / 17.8 / 16.1 | 11.4 / 13.9 / 12.6 | 1.9 / 1.8 / 2.2 | 4.9 / 5.1 / 4.9 | 65.2 / 60.7 / 59.2 | 69.3 / 68.3 / 69.2 | 3.05 / 3.29 / 3.44 | +7.5 ± 6.9 |
| tight-passive | 29,543 | 18.5 / 20.9 / 18.9 | 10.8 / 10.9 / 10.0 | 5.3 / 8.2 / 7.6 | 3.1 / 2.9 / 2.9 | 50.8 / 48.4 / 48.7 | 55.7 / 58.9 / 59.2 | 2.14 / 1.75 / 1.79 | -4.2 ± 9.5 |
| loose-aggressive | 29,508 | 25.7 / 24.9 / 28.7 | 20.0 / 17.8 / 20.9 | 1.2 / 3.6 / 4.0 | 5.5 / 6.5 / 7.2 | 48.1 / 51.3 / 50.6 | 62.3 / 65.2 / 65.1 | 2.56 / 2.31 / 2.38 | +6.8 ± 12.4 |
| loose-passive | 29,120 | 47.5 / 44.7 / 49.7 | 11.9 / 10.2 / 12.4 | 35.6 / 37.6 / 40.1 | 3.0 / 3.1 / 4.0 | 36.0 / 32.4 / 32.1 | 63.7 / 67.1 / 67.2 | 1.94 / 1.98 / 2.00 | -15.8 ± 13.7 |
| maniac | 29,653 | 40.9 / 33.5 / 59.1 | 27.0 / 22.5 / 44.9 | 6.6 / 5.8 / 6.5 | 9.5 / 9.0 / 16.2 | 44.7 / 32.2 / 41.3 | 68.1 / 62.7 / 62.2 | 2.62 / 2.12 / 2.56 | -1.7 ± 16.4 |
