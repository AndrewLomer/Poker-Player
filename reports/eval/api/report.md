# End-to-end API evaluation (test split)

37,294 test decisions from 33 site x stakes folders (ABS, FTP, IPN, ONG, PS, PTY; iPoker with unknown stacks). Built by scripts/eval_api.py in 52 min. Test decisions the API rejected as illegal states (skipped): {"ABS": 36, "FTP": 66, "ONG": 24, "PTY": 15}.

## Public path (no hero cards), as an API user without cards gets it

```
         decisions  action loss  action acc    raises  size loss  size acc  joint loss  p=0 events
all     37294.0000       0.6378      0.7134 7425.0000     0.8977    0.6454      0.8165      4.0000
ABS      6404.0000       0.6399      0.7027 1352.0000     0.7897    0.6879      0.8066      1.0000
FTP      5917.0000       0.6206      0.7306 1100.0000     0.9162    0.6418      0.7910      0.0000
IPN      5875.0000       0.6250      0.7183 1196.0000     0.9095    0.6497      0.8101      1.0000
ONG      4439.0000       0.6650      0.6943  941.0000     1.0310    0.5824      0.8835      0.0000
PS       6835.0000       0.6505      0.7118 1431.0000     0.8792    0.6394      0.8346      1.0000
PTY      7824.0000       0.6322      0.7175 1405.0000     0.9069    0.6520      0.7950      1.0000
flop     6511.0000       0.6306      0.6908 1833.0000     0.8825    0.6367      0.8790      2.0000
preflop 25291.0000       0.6341      0.7343 4057.0000     0.8346    0.6810      0.7680      0.0000
river    2094.0000       0.6766      0.6480  587.0000     1.2276    0.4957      1.0207      2.0000
turn     3398.0000       0.6549      0.6410  948.0000     0.9929    0.6023      0.9319      0.0000
```

## API vs raw component models on the same rows

```
 API action loss  main model  API size loss  sizing_v2
          0.6378      0.6373         0.8977     0.8979
```

The API gives folding when checking is free probability 0 (a design choice). Real players did it 4 times in 8,779 free-check spots; those rows score at the 1e-6 floor. Without the 4 rows the API gave probability 0: API 0.63638 vs main model 0.63660, so the rule costs 0.00141 nats per decision and the rest of the API adds no error.

## With hero cards, on decisions whose cards appear in the hand history

These players almost all reached showdown, so the rows are selected on later actions (they never folded later): action loss here rewards predicting few folds and is NOT an unbiased accuracy. Size loss is less affected. The unbiased action comparison is scripts/diag_traj.py (traj_v9_sizes test -0.42% vs the main model over all six sites, cards marginalised; scripts/eval_traj_sites.py).

```
             rows  public path  with hero cards
action loss  5462       0.8506           0.5243
size loss    1634       0.9939           0.9747

          rows  pub action  card action   raises  pub size  card size
site                                                                 
ABS  1103.0000      0.7601       0.4838 293.0000    0.9083     0.8826
FTP   740.0000      0.9309       0.5845 253.0000    1.0006     0.9885
IPN   565.0000      0.9474       0.5864 223.0000    1.1133     1.0839
ONG   835.0000      0.8747       0.5333 254.0000    1.0628     1.0463
PS    936.0000      0.8053       0.5185 250.0000    0.9688     0.9516
PTY  1283.0000      0.8567       0.4954 361.0000    0.9538     0.9378
```
