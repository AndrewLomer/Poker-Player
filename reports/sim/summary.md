# Simulator vs real play by site x stakes

Each cell: sim / real (percent for rates). 6 players dealt per table unless the name says otherwise (real: hands with the same number of players dealt; PS/FTP also the same table size); real-player profiles. iPoker: no real stacks (sim 100 bb), all-ins unmarked in the real data (all-in share not compared, real postflop raise size inflated), session lengths copied from PS 100NL. Built by scripts/compare_sims.py from each run's summary.json.

```
                       PS 100NL      PS 25NL     PS 400NL    FTP 100NL ONG 200NL 5p     PTY 50NL    ABS 100NL    IPN 100NL
VPIP                26.5 / 26.1  28.9 / 27.9  25.6 / 25.2  25.9 / 25.8  31.1 / 30.8  26.3 / 26.2  30.3 / 30.1  25.1 / 24.7
PFR                 14.4 / 14.3  12.5 / 12.6  15.7 / 15.6  14.3 / 14.2  16.2 / 16.3  13.1 / 13.2  12.8 / 12.9  14.5 / 14.4
3-bet                 4.9 / 5.0    4.0 / 4.2    6.4 / 6.4    4.7 / 5.0    5.4 / 5.6    4.2 / 4.5    4.0 / 4.1    5.4 / 5.4
limp                10.4 / 10.1  16.8 / 15.3    7.7 / 7.3    9.5 / 9.7  12.9 / 12.5  12.8 / 12.5  17.6 / 17.2    9.1 / 8.7
fold to 3-bet       49.1 / 48.4  36.7 / 39.5  53.0 / 51.9  51.7 / 51.4  46.8 / 45.5  48.9 / 49.0  44.8 / 44.9  52.7 / 53.0
c-bet               64.9 / 65.6  66.6 / 66.1  65.8 / 66.5  65.8 / 65.4  64.8 / 64.2  68.2 / 67.6  64.2 / 64.2  67.1 / 67.5
AF                  2.24 / 2.22  2.04 / 2.07  2.33 / 2.34  2.29 / 2.31  2.20 / 2.19  2.19 / 2.16  2.18 / 2.16  2.31 / 2.32
open size (x)       3.37 / 3.35  3.66 / 3.63  2.90 / 2.92  3.37 / 3.40  3.40 / 3.39  3.71 / 3.70  3.56 / 3.63  3.45 / 3.42
min-open              9.0 / 9.7  11.1 / 10.4  25.0 / 23.7    8.4 / 8.0  10.4 / 10.8  10.7 / 11.2   10.2 / 9.9    8.0 / 7.7
bet (pot)           0.61 / 0.60  0.60 / 0.60  0.60 / 0.59  0.65 / 0.65  0.67 / 0.66  0.63 / 0.62  0.66 / 0.65  0.69 / 0.69
postflop raise (x)  3.11 / 3.12  3.08 / 3.22  3.13 / 3.12  3.18 / 3.22  3.16 / 3.20  3.08 / 3.22  3.43 / 3.57  3.42 / 3.58
all-in share          5.2 / 4.7    5.0 / 4.6    8.5 / 8.1    4.8 / 4.6    5.3 / 4.8    4.4 / 4.3    3.6 / 3.3    4.3 / 2.7
flop                52.4 / 52.3  63.1 / 62.0  47.1 / 46.3  50.0 / 51.1  54.0 / 53.7  54.7 / 54.0  65.3 / 65.3  46.7 / 46.4
showdown            17.5 / 17.8  21.8 / 21.8  17.3 / 17.1  15.9 / 16.6  18.6 / 18.5  17.8 / 18.0  20.4 / 21.2  14.0 / 15.8
WTSD                29.4 / 30.2  29.2 / 30.2  33.2 / 33.5  28.1 / 28.9  30.5 / 30.6  28.7 / 29.3  26.2 / 27.2  26.9 / 30.4
```

Share of these metrics within 10% of real: PS 100NL 93%, PS 25NL 93%, PS 400NL 100%, FTP 100NL 100%, ONG 200NL 5p 100%, PTY 50NL 100%, ABS 100NL 100%, IPN 100NL 86%

- PS 100NL: 30,000 sim hands vs 172,330 real, stacks real; largest gaps: all-in share +11%, min-open -7%, limp +4% (reports/sim/ps_100nl_sessions)
- PS 25NL: 30,000 sim hands vs 124,563 real, stacks real; largest gaps: limp +10%, all-in share +10%, fold to 3-bet -7% (reports/sim/ps_25nl)
- PS 400NL: 30,000 sim hands vs 230,488 real, stacks real; largest gaps: limp +6%, min-open +5%, all-in share +5% (reports/sim/ps_400nl)
- FTP 100NL: 30,000 sim hands vs 137,266 real, stacks real; largest gaps: 3-bet -5%, min-open +5%, all-in share +5% (reports/sim/ftp_100nl)
- ONG 200NL 5p: 30,000 sim hands vs 327,645 real, stacks real; largest gaps: all-in share +9%, 3-bet -5%, min-open -4% (reports/sim/ong_200nl_5max)
- PTY 50NL: 30,000 sim hands vs 239,905 real, stacks real; largest gaps: 3-bet -7%, min-open -4%, postflop raise (x) -4% (reports/sim/pty_50nl)
- ABS 100NL: 30,000 sim hands vs 90,384 real, stacks real; largest gaps: all-in share +9%, postflop raise (x) -4%, WTSD -4% (reports/sim/abs_100nl)
- IPN 100NL: 30,000 sim hands vs 171,515 real, stacks fixed; largest gaps: WTSD -12%, showdown -11%, limp +5% (reports/sim/ipn_100nl)
