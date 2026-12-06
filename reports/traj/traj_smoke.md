# Latent-card whole-hand policy `/tmp/claude-1000/s/292817787504/scratchpad/traj_smoke`

Data data/processed/traj_v1 (sites ['ABS', 'ONG', 'PTY']); train 30,000 trajectories, val 5,000 (7,633). 60 steps, 1 min.

## Predictive action log loss on val (P(a_t | x_t, earlier actions of the player this hand))

```
              decisions  rows  traj model  main model  change %
                    all  7633      0.6301      0.6290    0.1726
                preflop  5230      0.6271      0.6259    0.1982
preflop, first decision  5000      0.6230      0.6221    0.1510
         preflop, later   230      0.7164      0.7086    1.0987
                   flop  1324      0.6151      0.6145    0.0933
                   turn   678      0.6656      0.6643    0.2066
                  river   401      0.6580      0.6577    0.0421
```

## Hand reading on shown val hands (posterior after all the player's actions)

```
{
  "shown trajectories": 277,
  "mean log prior(true combo)": -6.9150816697075905,
  "mean log posterior(true combo)": -6.799951331279768,
  "info gained (nats)": 0.11513033842782251
}
```

## Preflop policy by hand class, first decision (val rows)

```
                spot hand   fold   call  raise
         unopened CO   AA 0.6222 0.0849 0.2929
         unopened CO   KK 0.6521 0.0847 0.2632
         unopened CO   QQ 0.5950 0.0894 0.3156
         unopened CO  AKs 0.6912 0.0789 0.2299
         unopened CO  AKo 0.6438 0.0825 0.2737
         unopened CO  JTs 0.6583 0.0867 0.2551
         unopened CO   77 0.6615 0.0819 0.2566
         unopened CO  54s 0.6915 0.0781 0.2304
         unopened CO  K9o 0.6909 0.0773 0.2318
         unopened CO  72o 0.7021 0.0762 0.2217
        unopened BTN   AA 0.5396 0.0817 0.3787
        unopened BTN   KK 0.5720 0.0817 0.3462
        unopened BTN   QQ 0.5109 0.0862 0.4029
        unopened BTN  AKs 0.6155 0.0760 0.3086
        unopened BTN  AKo 0.5627 0.0795 0.3579
        unopened BTN  JTs 0.5790 0.0839 0.3371
        unopened BTN   77 0.5823 0.0789 0.3388
        unopened BTN  54s 0.6159 0.0752 0.3089
        unopened BTN  K9o 0.6150 0.0743 0.3107
        unopened BTN  72o 0.6278 0.0733 0.2989
facing 1 raise (any)   AA 0.7304 0.1951 0.0745
facing 1 raise (any)   KK 0.7452 0.1900 0.0648
facing 1 raise (any)   QQ 0.7067 0.2117 0.0816
facing 1 raise (any)  AKs 0.7751 0.1697 0.0552
facing 1 raise (any)  AKo 0.7457 0.1857 0.0685
facing 1 raise (any)  JTs 0.7436 0.1944 0.0620
facing 1 raise (any)   77 0.7552 0.1818 0.0629
facing 1 raise (any)  54s 0.7766 0.1680 0.0553
facing 1 raise (any)  K9o 0.7783 0.1659 0.0558
facing 1 raise (any)  72o 0.7850 0.1619 0.0531
    facing 2+ raises   AA 0.9312 0.0415 0.0273
    facing 2+ raises   KK 0.9371 0.0396 0.0233
    facing 2+ raises   QQ 0.9224 0.0468 0.0308
    facing 2+ raises  AKs 0.9472 0.0337 0.0191
    facing 2+ raises  AKo 0.9368 0.0386 0.0246
    facing 2+ raises  JTs 0.9369 0.0408 0.0223
    facing 2+ raises   77 0.9404 0.0373 0.0223
    facing 2+ raises  54s 0.9477 0.0332 0.0191
    facing 2+ raises  K9o 0.9480 0.0327 0.0193
    facing 2+ raises  72o 0.9503 0.0316 0.0182
```

## Training

```
Empty DataFrame
Columns: []
Index: []
```
