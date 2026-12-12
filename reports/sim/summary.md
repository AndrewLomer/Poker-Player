# Simulator vs real play by site x stakes

Each cell: sim / real (percent for rates). 6 players dealt per table unless the name says otherwise (real: hands with the same number of players dealt; PS/FTP also the same table size); real-player profiles. iPoker: no real stacks (sim 100 bb), all-ins unmarked in the real data (all-in share not compared, real postflop raise size inflated), session lengths copied from PS 100NL. Built by scripts/compare_sims.py from each run's summary.json.

```
                       PS 100NL      PS 25NL     PS 400NL    FTP 100NL ONG 200NL 5p     PTY 50NL    ABS 100NL    IPN 100NL
VPIP                26.6 / 26.2  28.9 / 27.7  25.2 / 24.9  25.7 / 26.3  30.7 / 30.5  26.2 / 26.2  30.1 / 30.0  24.7 / 25.0
PFR                 14.5 / 14.2  12.6 / 12.6  15.7 / 15.6  14.3 / 14.3  16.5 / 16.4  13.4 / 13.1  12.9 / 12.8  14.6 / 14.4
3-bet                 4.8 / 5.1    4.0 / 4.1    6.4 / 6.4    4.6 / 5.0    5.7 / 5.8    4.5 / 4.4    3.9 / 4.0    5.5 / 5.4
limp                10.4 / 10.2  16.6 / 15.3    7.3 / 6.9   9.6 / 10.2  12.2 / 12.2  12.3 / 12.5  17.2 / 17.3    8.3 / 9.2
fold to 3-bet       48.3 / 48.8  38.1 / 39.7  51.7 / 51.4  52.2 / 52.0  46.6 / 46.2  50.3 / 47.2  44.4 / 46.3  54.5 / 51.2
c-bet               65.5 / 64.8  66.7 / 66.8  66.1 / 66.0  65.2 / 65.8  63.8 / 64.5  67.4 / 67.3  64.1 / 64.0  67.6 / 67.9
AF                  2.21 / 2.19  2.05 / 2.06  2.34 / 2.34  2.36 / 2.33  2.22 / 2.17  2.21 / 2.15  2.23 / 2.18  2.33 / 2.32
open size (x)       3.38 / 3.35  3.67 / 3.64  2.89 / 2.93  3.39 / 3.41  3.40 / 3.39  3.69 / 3.66  3.57 / 3.63  3.42 / 3.42
min-open             9.0 / 10.0  10.8 / 10.6  25.1 / 22.0    7.2 / 7.8  10.3 / 10.4  10.7 / 12.6    9.3 / 9.5    7.7 / 8.3
bet (pot)           0.61 / 0.60  0.61 / 0.60  0.59 / 0.60  0.66 / 0.66  0.67 / 0.66  0.63 / 0.62  0.66 / 0.65  0.69 / 0.68
postflop raise (x)  3.04 / 3.10  3.10 / 3.20  3.06 / 3.14  3.13 / 3.25  3.13 / 3.20  3.08 / 3.20  3.34 / 3.61  3.34 / 3.72
all-in share          5.2 / 4.8    4.9 / 4.5    8.6 / 8.0    4.8 / 4.8    5.2 / 4.8    4.8 / 4.4    3.6 / 3.3    4.2 / 2.9
flop                52.3 / 52.6  63.6 / 61.6  46.0 / 45.4  49.7 / 52.3  52.9 / 52.5  52.9 / 54.7  64.6 / 65.5  45.3 / 47.5
showdown            17.4 / 18.4  22.1 / 21.7  17.1 / 16.8  15.3 / 17.0  18.2 / 18.4  17.5 / 18.6  19.9 / 20.7  13.5 / 16.6
WTSD                29.3 / 30.8  29.5 / 30.4  33.6 / 33.5  27.3 / 28.7  30.9 / 31.2  29.1 / 29.7  25.8 / 26.7  26.7 / 31.1
```

Share of these metrics within 10% of real: PS 100NL 100%, PS 25NL 100%, PS 400NL 93%, FTP 100NL 100%, ONG 200NL 5p 100%, PTY 50NL 87%, ABS 100NL 93%, IPN 100NL 79%

- PS 100NL: 30,000 sim hands vs 17,377 real, stacks real; largest gaps: min-open -10%, all-in share +8%, 3-bet -6% (reports/sim/ps_100nl_sessions)
- PS 25NL: 30,000 sim hands vs 12,394 real, stacks real; largest gaps: all-in share +10%, limp +9%, VPIP +4% (reports/sim/ps_25nl)
- PS 400NL: 30,000 sim hands vs 23,835 real, stacks real; largest gaps: min-open +14%, all-in share +8%, limp +6% (reports/sim/ps_400nl)
- FTP 100NL: 30,000 sim hands vs 14,676 real, stacks real; largest gaps: showdown -10%, min-open -8%, 3-bet -7% (reports/sim/ftp_100nl)
- ONG 200NL 5p: 30,000 sim hands vs 32,256 real, stacks real; largest gaps: all-in share +8%, postflop raise (x) -2%, AF +2% (reports/sim/ong_200nl_5max)
- PTY 50NL: 30,000 sim hands vs 23,230 real, stacks real; largest gaps: min-open -15%, all-in share +11%, fold to 3-bet +7% (reports/sim/pty_50nl)
- ABS 100NL: 30,000 sim hands vs 17,161 real, stacks real; largest gaps: all-in share +11%, postflop raise (x) -7%, fold to 3-bet -4% (reports/sim/abs_100nl)
- IPN 100NL: 30,000 sim hands vs 16,526 real, stacks fixed; largest gaps: showdown -19%, WTSD -14%, postflop raise (x) -10% (reports/sim/ipn_100nl)
