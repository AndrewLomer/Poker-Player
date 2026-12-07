# Synthetic showdown-hiding check (val, data/processed/traj_abs_full)

Hiding rule on the training data of B and C (build_traj_data.SYN_RULE): {"0": [0.0, 0.0, 0.0], "1": [0.619, 0.0, 0.0], "2": [-0.738, -1.252, 0.374]}

## Scores (higher hand reading = better; lower losses = better)

| metric | A | B | C |
|---|---|---|---|
| predictive vs main % | -0.2297 | -0.2110 | -0.2351 |
|   pre % | -0.1832 | -0.1738 | -0.1795 |
|   flop % | -0.2061 | -0.2008 | -0.2398 |
|   turn % | -0.1362 | -0.0400 | -0.1358 |
|   river % | -0.9031 | -0.8822 | -0.9195 |
| hand reading, all shown | 1.1746 | 1.1598 | 1.1606 |
|   showdown winners | 1.3185 | 1.3247 | 1.3025 |
|   showdown losers | 1.0243 | 0.9876 | 1.0125 |
|     losers, all-in before river | 1.4076 | 1.3935 | 1.4088 |
|     losers, river, last aggressor | 0.7645 | 0.7494 | 0.7539 |
|     losers, river, called | 1.0684 | 1.0146 | 1.0529 |
|   shown without showdown | nan | nan | nan |
| card-cond. action loss, shown | 0.5174 | 0.5213 | 0.5203 |
|   winners | 0.5054 | 0.5042 | 0.5088 |
|   losers | 0.5298 | 0.5388 | 0.5322 |
|   losers, river | 0.4329 | 0.4457 | 0.4338 |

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
