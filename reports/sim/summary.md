# Simulator vs real play by site x stakes

Each cell: sim / real (percent for rates). 6 players dealt per table unless the name says otherwise (real: hands with the same number of players dealt; PS/FTP also the same table size); real-player profiles. iPoker: no real stacks (sim 100 bb), all-ins unmarked in the real data (all-in share not compared, real postflop raise size inflated), session lengths copied from PS 100NL. Built by scripts/compare_sims.py from each run's summary.json.

```
                       PS 100NL      PS 25NL     PS 400NL    FTP 100NL ONG 200NL 5p     PTY 50NL    ABS 100NL    IPN 100NL
VPIP                26.3 / 26.4  28.2 / 28.1  25.1 / 25.1  25.6 / 26.5  30.6 / 30.9  25.6 / 26.6  30.1 / 30.4  24.5 / 25.2
PFR                 14.4 / 14.2  12.6 / 12.6  15.8 / 15.6  14.4 / 14.3  16.5 / 16.4  13.5 / 13.1  13.0 / 12.8  14.6 / 14.4
3-bet                 4.9 / 5.1    4.0 / 4.1    6.3 / 6.4    4.7 / 5.0    5.9 / 5.8    4.5 / 4.4    4.1 / 4.0    5.4 / 5.4
limp                10.1 / 10.7  16.0 / 16.0    6.8 / 7.2   9.2 / 10.7  12.0 / 13.0  11.4 / 13.1  17.2 / 18.1    8.0 / 9.6
fold to 3-bet       47.8 / 48.8  39.0 / 39.7  54.4 / 51.4  52.4 / 52.0  45.9 / 46.2  51.4 / 47.2  44.7 / 46.3  54.4 / 51.2
c-bet               66.6 / 64.8  67.1 / 66.8  67.8 / 66.0  65.4 / 65.8  64.5 / 64.5  66.8 / 67.3  64.0 / 64.0  66.3 / 67.9
AF                  2.21 / 2.19  2.07 / 2.06  2.34 / 2.34  2.34 / 2.33  2.24 / 2.17  2.22 / 2.15  2.21 / 2.18  2.32 / 2.32
open size (x)       3.36 / 3.35  3.65 / 3.64  2.88 / 2.93  3.39 / 3.41  3.41 / 3.39  3.69 / 3.66  3.58 / 3.63  3.43 / 3.42
min-open             9.3 / 10.0  10.8 / 10.6  25.2 / 22.0    7.2 / 7.8  10.2 / 10.4  10.4 / 12.6    9.4 / 9.5    7.5 / 8.3
bet (pot)           0.61 / 0.60  0.61 / 0.60  0.60 / 0.60  0.66 / 0.66  0.67 / 0.66  0.64 / 0.62  0.67 / 0.65  0.69 / 0.68
postflop raise (x)  3.10 / 3.10  3.03 / 3.20  3.14 / 3.14  3.21 / 3.25  3.16 / 3.20  3.04 / 3.20  3.33 / 3.61  3.40 / 3.72
all-in share          5.3 / 4.8    5.0 / 4.5    8.4 / 8.0    4.7 / 4.8    5.2 / 4.8    4.4 / 4.4    3.5 / 3.3    4.2 / 2.9
flop                51.6 / 52.6  61.7 / 61.6  44.7 / 45.4  49.2 / 52.3  52.5 / 52.5  50.7 / 54.7  64.7 / 65.5  44.6 / 47.5
showdown            17.4 / 18.4  21.2 / 21.7  16.5 / 16.8  15.5 / 17.0  17.8 / 18.4  16.4 / 18.6  19.9 / 20.7  13.4 / 16.6
WTSD                29.7 / 30.8  29.4 / 30.4  33.4 / 33.5  28.1 / 28.7  30.5 / 31.2  28.7 / 29.7  25.8 / 26.7  26.9 / 31.1
```

Share of these metrics within 10% of real: PS 100NL 100%, PS 25NL 93%, PS 400NL 93%, FTP 100NL 93%, ONG 200NL 5p 100%, PTY 50NL 80%, ABS 100NL 100%, IPN 100NL 79%

- PS 100NL: 30,000 sim hands vs 17,377 real, stacks real; largest gaps: all-in share +9%, min-open -7%, 3-bet -6% (reports/sim/ps_100nl_sessions)
- PS 25NL: 30,000 sim hands vs 12,394 real, stacks real; largest gaps: all-in share +11%, postflop raise (x) -5%, WTSD -3% (reports/sim/ps_25nl)
- PS 400NL: 30,000 sim hands vs 23,835 real, stacks real; largest gaps: min-open +15%, fold to 3-bet +6%, limp -5% (reports/sim/ps_400nl)
- FTP 100NL: 30,000 sim hands vs 14,676 real, stacks real; largest gaps: limp -14%, showdown -9%, min-open -8% (reports/sim/ftp_100nl)
- ONG 200NL 5p: 30,000 sim hands vs 32,256 real, stacks real; largest gaps: limp -8%, all-in share +7%, showdown -3% (reports/sim/ong_200nl_5max)
- PTY 50NL: 30,000 sim hands vs 23,230 real, stacks real; largest gaps: min-open -17%, limp -13%, showdown -12% (reports/sim/pty_50nl)
- ABS 100NL: 30,000 sim hands vs 17,161 real, stacks real; largest gaps: all-in share +9%, postflop raise (x) -8%, limp -5% (reports/sim/abs_100nl)
- IPN 100NL: 30,000 sim hands vs 16,526 real, stacks fixed; largest gaps: showdown -20%, limp -16%, WTSD -14% (reports/sim/ipn_100nl)
