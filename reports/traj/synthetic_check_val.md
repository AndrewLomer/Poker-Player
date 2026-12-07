# Synthetic showdown-hiding check (val, data/processed/traj_abs_full)

Hiding rule on the training data of B and C (build_traj_data.SYN_RULE): {"0": [0.0, 0.0, 0.0], "1": [0.619, 0.0, 0.0], "2": [-0.738, -1.252, 0.374]}

## Scores (higher hand reading = better; lower losses = better)

| metric | A | B | C | A2 | C2 |
|---|---|---|---|---|---|
| predictive vs main % | -0.2297 | -0.2110 | -0.2351 | -0.2029 | -0.2081 |
|   pre % | -0.1832 | -0.1738 | -0.1795 | -0.1538 | -0.1394 |
|   flop % | -0.2061 | -0.2008 | -0.2398 | -0.2047 | -0.2396 |
|   turn % | -0.1362 | -0.0400 | -0.1358 | -0.1214 | -0.1201 |
|   river % | -0.9031 | -0.8822 | -0.9195 | -0.8055 | -0.9186 |
| hand reading, all shown | 1.1746 | 1.1598 | 1.1606 | 1.1762 | 1.1614 |
|   showdown winners | 1.3185 | 1.3247 | 1.3025 | 1.3208 | 1.3026 |
|   showdown losers | 1.0243 | 0.9876 | 1.0125 | 1.0250 | 1.0138 |
|     losers, all-in before river | 1.4076 | 1.3935 | 1.4088 | 1.4158 | 1.4107 |
|     losers, river, last aggressor | 0.7645 | 0.7494 | 0.7539 | 0.7605 | 0.7579 |
|     losers, river, called | 1.0684 | 1.0146 | 1.0529 | 1.0699 | 1.0526 |
|   shown without showdown | nan | nan | nan | nan | nan |
| card-cond. action loss, shown | 0.5174 | 0.5213 | 0.5203 | 0.5175 | 0.5208 |
|   winners | 0.5054 | 0.5042 | 0.5088 | 0.5048 | 0.5092 |
|   losers | 0.5298 | 0.5388 | 0.5322 | 0.5305 | 0.5327 |
|   losers, river | 0.4329 | 0.4457 | 0.4338 | 0.4360 | 0.4359 |

## Paired differences in hand reading (same trajectories; +- 1.96 standard errors)

| hand reading minus A | B | C | A2 | C2 |
|---|---|---|---|---|
| all shown | -0.0148 +- 0.0043 | -0.0140 +- 0.0031 | +0.0015 +- 0.0047 | -0.0132 +- 0.0052 |
| winners | +0.0061 +- 0.0059 | -0.0161 +- 0.0040 | +0.0023 +- 0.0066 | -0.0159 +- 0.0071 |
| losers | -0.0367 +- 0.0062 | -0.0118 +- 0.0047 | +0.0008 +- 0.0068 | -0.0104 +- 0.0078 |
| losers, river called | -0.0538 +- 0.0080 | -0.0156 +- 0.0059 | +0.0015 +- 0.0082 | -0.0158 +- 0.0099 |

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
