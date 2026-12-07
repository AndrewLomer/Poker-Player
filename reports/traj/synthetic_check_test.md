# Synthetic showdown-hiding check (test, data/processed/traj_abs_full)

Hiding rule on the training data of B and C (build_traj_data.SYN_RULE): {"0": [0.0, 0.0, 0.0], "1": [0.619, 0.0, 0.0], "2": [-0.738, -1.252, 0.374]}

## Scores (higher hand reading = better; lower losses = better)

| metric | A | B | C | A2 | C2 |
|---|---|---|---|---|---|
| predictive vs main % | -0.2476 | -0.2336 | -0.2454 | -0.2726 | -0.2637 |
|   pre % | -0.1782 | -0.1681 | -0.1718 | -0.2028 | -0.1902 |
|   flop % | -0.2851 | -0.2620 | -0.2935 | -0.3139 | -0.3188 |
|   turn % | -0.4621 | -0.4762 | -0.4930 | -0.4844 | -0.4588 |
|   river % | -0.4592 | -0.3865 | -0.4117 | -0.4799 | -0.4943 |
| hand reading, all shown | 1.2666 | 1.2527 | 1.2504 | 1.2675 | 1.2526 |
|   showdown winners | 1.4141 | 1.4209 | 1.3947 | 1.4207 | 1.4004 |
|   showdown losers | 1.1149 | 1.0797 | 1.1021 | 1.1099 | 1.1006 |
|     losers, all-in before river | 1.6523 | 1.6394 | 1.6369 | 1.6412 | 1.6313 |
|     losers, river, last aggressor | 0.8015 | 0.7823 | 0.7891 | 0.7983 | 0.7945 |
|     losers, river, called | 1.1423 | 1.0937 | 1.1298 | 1.1377 | 1.1258 |
|   shown without showdown | nan | nan | nan | nan | nan |
| card-cond. action loss, shown | 0.4910 | 0.4949 | 0.4944 | 0.4910 | 0.4946 |
|   winners | 0.4783 | 0.4773 | 0.4824 | 0.4766 | 0.4816 |
|   losers | 0.5038 | 0.5126 | 0.5065 | 0.5055 | 0.5076 |
|   losers, river | 0.4406 | 0.4559 | 0.4379 | 0.4382 | 0.4357 |

## Paired differences in hand reading (same trajectories; +- 1.96 standard errors)

| hand reading minus A | B | C | A2 | C2 |
|---|---|---|---|---|
| all shown | -0.0139 +- 0.0042 | -0.0162 +- 0.0031 | +0.0008 +- 0.0046 | -0.0140 +- 0.0053 |
| winners | +0.0068 +- 0.0056 | -0.0194 +- 0.0038 | +0.0066 +- 0.0063 | -0.0137 +- 0.0070 |
| losers | -0.0352 +- 0.0061 | -0.0129 +- 0.0049 | -0.0051 +- 0.0068 | -0.0144 +- 0.0079 |
| losers, river called | -0.0486 +- 0.0082 | -0.0125 +- 0.0064 | -0.0046 +- 0.0088 | -0.0165 +- 0.0098 |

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

## C2: learned ABS loser show rates vs the hiding rule

| situation | gap | learned | rule |
|---|---|---|---|
| all-in before river | 0 | 0.507 | 0.500 |
| all-in before river | 1 | 0.500 | 0.500 |
| all-in before river | 2 | 0.495 | 0.500 |
| all-in before river | 3 | 0.491 | 0.500 |
| all-in before river | 5 | 0.482 | 0.500 |
| river, last aggressor | 0 | 0.654 | 0.650 |
| river, last aggressor | 1 | 0.647 | 0.650 |
| river, last aggressor | 2 | 0.647 | 0.650 |
| river, last aggressor | 3 | 0.648 | 0.650 |
| river, last aggressor | 5 | 0.648 | 0.650 |
| river, called | 0 | 0.413 | 0.410 |
| river, called | 1 | 0.291 | 0.290 |
| river, called | 2 | 0.255 | 0.259 |
| river, called | 3 | 0.222 | 0.230 |
| river, called | 5 | 0.166 | 0.179 |
