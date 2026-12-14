# Player styles from real data

Built by scripts/build_styles.py from data/processed/profiles_v1 (6-max folders), players with >= 300 hands (33,612 players). k-means with k = 5 on VPIP, PFR, limp, 3-bet, log AF (standardised; folders weighted equally). Stats below are pooled over each style's members (whole month).

Real styles are a continuum: silhouette by k 2: 0.452, 3: 0.311, 4: 0.244, 5: 0.237, 6: 0.23, 7: 0.211 (0.25 = weak structure). A style is a typical point of a region of that continuum.

| style | players | share of 6-max hands | their hands at 6-max | VPIP | PFR | limp | 3-bet | fold to 3-bet | c-bet | AF | open x | min-open |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| tight-aggressive | 8,375 | 43.1% | 26% | 16.1 | 12.1 | 2.9 | 4.7 | 56.6 | 71.2 | 3.46 | 3.61 | 5.4 |
| tight-passive | 11,476 | 22.5% | 18% | 19.9 | 8.4 | 11.8 | 2.5 | 41.8 | 62.4 | 1.84 | 3.52 | 9.5 |
| loose-aggressive | 5,883 | 25.5% | 38% | 28.5 | 20.0 | 5.4 | 7.2 | 50.3 | 66.1 | 2.50 | 3.41 | 7.6 |
| loose-passive | 6,724 | 8.3% | 27% | 46.9 | 10.0 | 41.1 | 3.2 | 24.0 | 66.5 | 1.80 | 3.08 | 35.9 |
| maniac | 1,154 | 0.6% | 8% | 57.9 | 43.2 | 7.4 | 15.6 | 40.8 | 64.1 | 2.58 | 3.12 | 11.5 |

Share of hands at full 6-handed tables by site x stakes (players below the hand minimum are not classified; their share in the last column; Ongame has few 6-handed hands):

| site x stakes | tight-aggressive | tight-passive | loose-aggressive | loose-passive | maniac | not classified |
|---|---|---|---|---|---|---|
| ABS|100NLH | 36.9% | 25.7% | 24.0% | 12.2% | 1.2% | 29.4% |
| FTP|100NLH | 52.1% | 17.8% | 27.1% | 2.4% | 0.6% | 30.8% |
| IPN|100NLH | 45.6% | 14.2% | 33.6% | 5.8% | 0.8% | 11.2% |
| ONG|200NLH | 33.5% | 54.9% | 3.7% | 7.7% | 0.2% | 16.4% |
| PS|100NLH | 48.3% | 19.3% | 27.4% | 4.1% | 0.9% | 29.2% |
| PS|25NLH | 35.9% | 33.2% | 17.7% | 12.7% | 0.5% | 19.0% |
| PS|400NLH | 44.0% | 12.8% | 39.0% | 3.6% | 0.7% | 17.2% |
| PTY|50NLH | 47.4% | 22.6% | 19.6% | 10.0% | 0.4% | 15.3% |

VPIP / PFR by site x stakes (presets use these where a style has >= 30 players there, else the pooled row above):

| site x stakes | tight-aggressive | tight-passive | loose-aggressive | loose-passive | maniac |
|---|---|---|---|---|---|
| ABS|100NLH | 19.3 / 13.0 | 23.4 / 7.6 | 30.8 / 21.2 | 46.7 / 11.2 | 58.4 / 44.0 |
| FTP|100NLH | 15.5 / 11.9 | 18.9 / 9.0 | 27.0 / 19.3 | 46.5 / 10.3 | 57.4 / 45.6 |
| IPN|100NLH | 16.7 / 13.1 | 20.8 / 8.8 | 27.5 / 20.2 | 49.3 / 11.1 | 55.4 / 41.5 |
| ONG|200NLH | 19.1 / 13.7 | 22.9 / 9.6 | 28.7 / 20.3 | 48.7 / 11.8 | 57.5 / 35.8 |
| PS|100NLH | 16.1 / 12.6 | 18.9 / 10.0 | 28.7 / 20.9 | 49.7 / 12.4 | 59.1 / 44.9 |
| PS|25NLH | 14.6 / 10.4 | 19.1 / 7.8 | 30.6 / 19.5 | 45.9 / 9.2 | 60.2 / 33.7 |
| PS|400NLH | 17.7 / 14.7 | 22.6 / 10.9 | 26.9 / 19.5 | 46.6 / 10.6 | 59.7 / 47.7 |
| PTY|50NLH | 17.5 / 13.4 | 21.2 / 9.4 | 27.8 / 19.3 | 46.0 / 9.7 | 59.9 / 35.9 |
