# Synthetic showdown-hiding check (test, data/processed/traj_abs_full)

Hiding rule on the training data of B and C (build_traj_data.SYN_RULE): {"0": [0.0, 0.0, 0.0], "1": [0.619, 0.0, 0.0], "2": [-0.738, -1.252, 0.374]}

## Scores (higher hand reading = better; lower losses = better)

| metric | A | B | C |
|---|---|---|---|
| predictive vs main % | -0.2476 | -0.2336 | -0.2454 |
|   pre % | -0.1782 | -0.1681 | -0.1718 |
|   flop % | -0.2851 | -0.2620 | -0.2935 |
|   turn % | -0.4621 | -0.4762 | -0.4930 |
|   river % | -0.4592 | -0.3865 | -0.4117 |
| hand reading, all shown | 1.2666 | 1.2527 | 1.2504 |
|   showdown winners | 1.4141 | 1.4209 | 1.3947 |
|   showdown losers | 1.1149 | 1.0797 | 1.1021 |
|     losers, all-in before river | 1.6523 | 1.6394 | 1.6369 |
|     losers, river, last aggressor | 0.8015 | 0.7823 | 0.7891 |
|     losers, river, called | 1.1423 | 1.0937 | 1.1298 |
|   shown without showdown | nan | nan | nan |
| card-cond. action loss, shown | 0.4910 | 0.4949 | 0.4944 |
|   winners | 0.4783 | 0.4773 | 0.4824 |
|   losers | 0.5038 | 0.5126 | 0.5065 |
|   losers, river | 0.4406 | 0.4559 | 0.4379 |

## C: learned ABS loser show rates vs the hiding rule

| situation | gap | learned | rule |
|---|---|---|---|
| all-in before river | 0 | 0.510 | 0.500 |
| all-in before river | 1 | 0.505 | 0.500 |
| all-in before river | 2 | 0.500 | 0.500 |
| all-in before river | 3 | 0.494 | 0.500 |
| all-in before river | 5 | 0.482 | 0.500 |
| river, last aggressor | 0 | 0.658 | 0.650 |
| river, last aggressor | 1 | 0.648 | 0.650 |
| river, last aggressor | 2 | 0.650 | 0.650 |
| river, last aggressor | 3 | 0.652 | 0.650 |
| river, last aggressor | 5 | 0.657 | 0.650 |
| river, called | 0 | 0.415 | 0.410 |
| river, called | 1 | 0.289 | 0.290 |
| river, called | 2 | 0.252 | 0.259 |
| river, called | 3 | 0.219 | 0.230 |
| river, called | 5 | 0.162 | 0.179 |
