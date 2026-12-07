# End-to-end API evaluation (test split)

30,970 test decisions from 28 site x stakes folders (ABS, FTP, ONG, PS, PTY; iPoker skipped: no stacks). Built by scripts/eval_api.py in 17 min.

## Public path (no hero cards), as an API user without cards gets it

```
         decisions  action loss  action acc    raises  size loss  size acc  joint loss  p=0 events
all     30970.0000       0.6275      0.7231 6178.0000     0.8649    0.6559      0.8000      6.0000
ABS      6278.0000       0.6387      0.7131 1306.0000     0.8030    0.6753      0.8058      2.0000
FTP      5874.0000       0.5817      0.7579 1108.0000     0.8890    0.6570      0.7493      0.0000
ONG      4527.0000       0.6490      0.7089  951.0000     0.9439    0.6414      0.8473      0.0000
PS       6615.0000       0.6361      0.7134 1336.0000     0.8084    0.6647      0.7994      0.0000
PTY      7676.0000       0.6332      0.7212 1477.0000     0.9018    0.6391      0.8068      4.0000
flop     5342.0000       0.6166      0.7035 1524.0000     0.8303    0.6430      0.8535      1.0000
preflop 21229.0000       0.6250      0.7404 3374.0000     0.8067    0.6989      0.7532      2.0000
river    1635.0000       0.6467      0.6624  478.0000     1.2125    0.4582      1.0012      0.0000
turn     2764.0000       0.6561      0.6632  802.0000     0.9684    0.6172      0.9371      3.0000
```

## API vs raw component models on the same rows

```
 API action loss  main model  API size loss  sizing_v2
          0.6275      0.6262         0.8649     0.8650
```

The API gives folding when checking is free probability 0 (a design choice). Real players did it 6 times in 7,088 free-check spots; those rows score at the 1e-6 floor. Without the 6 rows the API gave probability 0: API 0.62493 vs main model 0.62511, so the rule costs 0.00256 nats per decision and the rest of the API adds no error.

## With hero cards, on decisions whose cards appear in the hand history

These players almost all reached showdown, so the rows are selected on later actions (they never folded later): action loss here rewards predicting few folds and is NOT an unbiased accuracy. Size loss is less affected. The unbiased action comparison is scripts/diag_traj.py (traj_v8_all test -0.37% vs the main model over all six sites, cards marginalised).

```
             rows  public path  with hero cards
action loss  4568       0.8471           0.5102
size loss    1433       0.9213           0.8910

          rows  pub action  card action   raises  pub size  card size
site                                                                 
ABS  1052.0000      0.7895       0.4944 300.0000    0.9397     0.9020
FTP   725.0000      0.8579       0.5209 269.0000    0.9915     0.9678
ONG   773.0000      0.8440       0.4762 242.0000    0.9308     0.8991
PS    722.0000      0.9002       0.5198 232.0000    0.8062     0.7891
PTY  1296.0000      0.8600       0.5318 390.0000    0.9213     0.8850
```
