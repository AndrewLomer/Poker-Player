# Simulator vs real play by site x stakes

Each cell: sim / real (percent for rates). 6 players dealt per table unless the name says otherwise (real: hands with the same number of players dealt; PS/FTP also the same table size); real-player profiles. iPoker: no real stacks (sim 100 bb), all-ins unmarked in the real data (all-in share not compared, real postflop raise size inflated), session lengths copied from PS 100NL. Built by scripts/compare_sims.py from each run's summary.json.

```
                       PS 100NL      PS 25NL     PS 400NL    FTP 100NL ONG 200NL 5p     PTY 50NL    ABS 100NL    IPN 100NL
VPIP                26.2 / 26.4  27.7 / 28.1  25.3 / 25.1  25.5 / 26.5  31.0 / 30.9  25.6 / 26.6  30.1 / 30.4  24.5 / 25.2
PFR                 14.5 / 14.2  12.8 / 12.6  15.6 / 15.6  14.3 / 14.3  16.7 / 16.4  13.5 / 13.1  13.1 / 12.8  14.6 / 14.4
3-bet                 4.8 / 5.1    4.0 / 4.1    6.3 / 6.4    4.8 / 5.0    5.7 / 5.8    4.5 / 4.4    4.2 / 4.0    5.5 / 5.4
limp                 9.7 / 10.7  15.0 / 16.0    7.2 / 7.2   9.1 / 10.7  12.0 / 13.0  11.4 / 13.1  16.8 / 18.1    8.0 / 9.6
fold to 3-bet       47.9 / 48.8  39.2 / 39.7  53.1 / 51.4  52.6 / 52.0  45.9 / 46.2  51.4 / 47.2  45.9 / 46.3  53.7 / 51.2
c-bet               64.9 / 64.8  67.7 / 66.8  66.4 / 66.0  65.7 / 65.8  62.9 / 64.5  66.8 / 67.3  64.0 / 64.0  65.7 / 67.9
AF                  2.23 / 2.19  2.09 / 2.06  2.34 / 2.34  2.36 / 2.33  2.21 / 2.17  2.22 / 2.15  2.19 / 2.18  2.35 / 2.32
open size (x)       3.36 / 3.35  3.67 / 3.64  2.92 / 2.93  3.39 / 3.41  3.38 / 3.39  3.69 / 3.66  3.57 / 3.63  3.44 / 3.42
min-open             9.1 / 10.0   9.5 / 10.6  23.2 / 22.0    7.2 / 7.8  10.2 / 10.4  10.4 / 12.6    8.7 / 9.5    7.0 / 8.3
bet (pot)           0.61 / 0.60  0.62 / 0.60  0.60 / 0.60  0.65 / 0.66  0.66 / 0.66  0.64 / 0.62  0.67 / 0.65  0.69 / 0.68
postflop raise (x)  3.09 / 3.10  3.03 / 3.20  3.10 / 3.14  3.16 / 3.25  3.16 / 3.20  3.04 / 3.20  3.37 / 3.61  3.32 / 3.72
all-in share          5.3 / 4.8    5.3 / 4.5    8.5 / 8.0    4.7 / 4.8    5.1 / 4.8    4.4 / 4.4    3.7 / 3.3    4.4 / 2.9
flop                51.1 / 52.6  59.6 / 61.6  45.8 / 45.4  48.9 / 52.3  53.0 / 52.5  50.7 / 54.7  64.0 / 65.5  44.6 / 47.5
showdown            17.4 / 18.4  20.5 / 21.7  17.0 / 16.8  15.6 / 17.0  18.2 / 18.4  16.4 / 18.6  20.1 / 20.7  13.6 / 16.6
WTSD                30.0 / 30.8  29.8 / 30.4  33.4 / 33.5  28.5 / 28.7  30.6 / 31.2  28.7 / 29.7  26.5 / 26.7  27.3 / 31.1
```

Share of these metrics within 10% of real: PS 100NL 100%, PS 25NL 87%, PS 400NL 100%, FTP 100NL 93%, ONG 200NL 5p 100%, PTY 50NL 80%, ABS 100NL 93%, IPN 100NL 64%

- PS 100NL: 100,000 sim hands vs 17,377 real, stacks real; largest gaps: limp -10%, all-in share +9%, min-open -9% (reports/sim/ps_100nl_within)
- PS 25NL: 30,000 sim hands vs 12,394 real, stacks real; largest gaps: all-in share +17%, min-open -11%, limp -6% (reports/sim/ps_25nl)
- PS 400NL: 30,000 sim hands vs 23,835 real, stacks real; largest gaps: all-in share +7%, min-open +6%, fold to 3-bet +3% (reports/sim/ps_400nl)
- FTP 100NL: 30,000 sim hands vs 14,676 real, stacks real; largest gaps: limp -15%, showdown -8%, min-open -8% (reports/sim/ftp_100nl)
- ONG 200NL 5p: 30,000 sim hands vs 32,256 real, stacks real; largest gaps: limp -7%, all-in share +6%, c-bet -3% (reports/sim/ong_200nl_5max)
- PTY 50NL: 30,000 sim hands vs 23,230 real, stacks real; largest gaps: min-open -17%, limp -13%, showdown -12% (reports/sim/pty_50nl)
- ABS 100NL: 30,000 sim hands vs 17,161 real, stacks real; largest gaps: all-in share +14%, min-open -8%, limp -7% (reports/sim/abs_100nl)
- IPN 100NL: 30,000 sim hands vs 16,526 real, stacks fixed; largest gaps: showdown -18%, limp -16%, min-open -16% (reports/sim/ipn_100nl)
