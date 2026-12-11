# Raw hand checks (scripts/check_hands.py)

36,210 files, 36,015,442 hands, 123s. Parse errors: 0.

Rake = pot from blinds, antes and actions, minus the uncalled part of the last bet, minus `winnings`. Negative rake = more paid out than went in.

```
        hands  posted blind %  dup hand ids (extra copies)  dup content, hands with a board  chips created (rake < 0)  rake 0  rake > 10% of pot  rake > $3  median rake % (raked pots)  max rake (bb)  max rake ($)
site                                                                                                                                                                                                                
ABS   1271563            3.21                            0                                0                         0    42.2             100356      77391                        5.00           7.00          3.50
FTP   4877740            2.53                            0                                0                         0    52.1                  0          0                        4.92          12.00          3.00
IPN   8007807            2.40                            0                                0                         0    57.1                  5          0                        4.97           6.00          3.00
ONG   5107341            3.96                            0                                0                         0    44.9                  0          0                        4.98           4.88          3.00
PS    9486112            2.98                            0                                0                         0    54.6                  0          0                        4.56          12.00          3.00
PTY   7264879            2.57                            0                                0                         0    53.2             502763     114687                        5.00          14.02         28.04
```

Finishing stacks recorded (ONG): 5,107,318 hands, 0 differ from start - put in + won.

Same content across sites: 0 extra copies.

Examples of each issue: reports/checks/hand_checks_examples.csv (4 rows).
