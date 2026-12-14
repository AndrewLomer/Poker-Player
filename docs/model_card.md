# Model card: Poker Player v0.1

v0.1 (drafted 2026-12-09, approved 2026-12-14). Sheet task 9.1. Models: GitHub release `models-v7`, fetched with
`python scripts/download_models.py`.

## What it is

A set of models that predict what a human No-Limit Hold'em cash-game player would do in a given spot:
- whether they fold, check/call or bet/raise, with probabilities;
- if they bet or raise, how much.

The models imitate real 2009 online players (behavioural cloning). They do not try to play well or near game-theory
optimal (GTO). See [spec.md](spec.md).

| Component | Model | Trained on |
|---|---|---|
| Action, cards unknown | `seq_B2`: MLP over 70 features + 2-layer transformer over the last 24 actions | 100M training decisions, all sites |
| Action and size, cards known | `traj_v9_sizes`: latent-card model; each hand is one unknown combo summed over (169 classes preflop, 1,326 combos postflop), with a showdown show-rate model for sites that hide losers | Absolute/Ongame/Party trajectories (about 95M seen), then fine-tuned on 24M-trajectory samples of all 6 sites (131M available) |
| Size bucket, cards unknown | `sizing_v2`: LightGBM over 15 buckets, with the player's sizing tendencies | 6M bets/raises |
| Amount within a bucket | `size_within_v1`: 100 real sizes per site × bucket × street | 1,200 training files |
| Reasons, and offset for the card models | `main`: LightGBM fold/call/raise | 30M decisions |
| Defaults for unknown players | `population_v1.json`: per site × stakes | training data |
| Player style presets | `styles.json`: pooled stats of 5 clusters of real players | profiles of 8 site × stakes folders |

## Intended use

- Studying how typical players of a site and stakes act, and how often.
- Simulating realistic opponents (`scripts/simulate.py`), including tables of chosen real-data styles (`--styles`, `scripts/style_table.py`).
- Research on imitation learning with hidden information.

## Not intended for

- **Real-time help while playing online.** Most poker sites forbid it, and the model was neither built nor tested
  for it.
- Advice on how to win. The model copies human mistakes on purpose.
- Tournaments, other variants, or a claim that it reflects today's games.

## Data

About 36.0M anonymised hands from the HandHQ subset of "A Dataset of Poker Hand Histories" (Juho Kim, Zenodo,
CC BY 4.0):
- July 2009, 6 sites, 25NL to 1000NL;
- split by player and date, so test players and test dates are unseen;
- details in [data.md](data.md).

## Results (test split)

Details are in [metrics.md](metrics.md).

| | Value |
|---|---|
| Action log loss: neural / LightGBM / lookup table | 0.6215 / 0.6228 / 0.7270 |
| Action accuracy: LightGBM / lookup table | 72.6% / 69.1% |
| Calibration error per action class | 0.1–0.3 pt |
| Size log loss: sizing_v2 / lookup table | 0.910 / 1.481; exact bucket 64.4%, within one bucket 85.9% |
| Through the API, all 6 sites (36,115 decisions) | action loss 0.636, accuracy 71.6%; size loss 0.881, size accuracy 65.7% |
| Card model, scored without cards | action loss 0.41% below the LightGBM main model, better on every site |
| Behaviour spot tests with known cards (premiums, trash folds, river strength order, ...) | 36 of 36 pass |
| Simulator, model players with real players' statistics and stacks | ≥ 80% of 15 key metrics within 10% of real on all 7 comparable site × stakes setups |

## Known limitations and biases

- **Period.** Play is from July 2009. Pools then were looser and less solver-influenced than today. This drift is not
  measured (task 7.6).
- **Players with little history look average.** The model sees a player's statistics from earlier hands only,
  shrunk toward the population. A very loose player with few hands is played close to average until their stats
  show it. Against the statistics it is given, the model is calibrated (within about 1–4% on real test decisions,
  reports/eval/loose_players.md).
- **Simulated all-ins.** In simulation, all-ins are 5–11% too common on most sites. The model is calibrated on real
  spots; the excess comes from small drifts in the spots and players that model-vs-model play produces. Min-open
  rates are within 7% of real. (An earlier limp gap was a data bug, now fixed.)
- **Hidden cards.**
  - Cards are seen only at showdown, and on PS, FTP and iPoker losers often muck.
  - The card model is designed around this. It treats each hand as one unknown combo, and models which losers show
    per site. A synthetic test on Absolute, where losers were hidden by a known rule, recovered the show rates and
    removed about 2/3 of the naive model's bias on losers.
  - Fold rates of rare strong hands are still only weakly determined by the data. They are held in place by two
    explicit rules: preflop fold rates never increase with hand strength, and the river follows the showdown order.
- **iPoker has no stack sizes.** Probabilities there ignore stacks, and the size of an all-in is unknown. Real iPoker
  all-ins are not marked in the data, which inflates its big raise sizes.
- **Posted blinds (fixed).** In 2.9% of hands a player posts a blind to join the game. Data built before 2026-12-11
  read these posts with the wrong sign (pot about 2 bb too small in 4.1% of decisions). The data and all models were
  rebuilt with the fix (release `models-v7`): action prediction is the same or slightly better; bet sizes without
  cards are about 0.1% worse and hand reading up to 0.004 nats lower on some sites, within retraining noise
  ([data.md](data.md), Validation). The simulator was rerun with the fix.
- **Players with no history.** The neural and LightGBM models disagree more on single spots, though both fit real
  history-free rows equally well. Pass real player statistics where they are known.
- **Weakest spots:**
  - preflop unopened decisions: 43% of all loss, and the least gain over the lookup table without cards;
  - heads-up button play;
  - river sizes: loss 1.23, exact bucket 50%.
- **Reasons.** They come from SHAP on the LightGBM model, so they only approximately explain the neural model's
  probabilities. `--explain` (CLI) instead shows what-ifs through the model that decides: cards, player types,
  stacks, the bet faced, stakes. On real test spots the decision depends most on the player's cards, the bet faced
  and the player's own stats, and very little on opponents' stats or the stakes (reports/eval/explain). That matches the data: real
  players at these stakes barely adjust to opponents (1-6 pts even vs extreme ones), and the model tracks those
  small effects (reports/eval/opponents).
- **Design choice.** Folding when checking is free gets probability 0. Real players did it 4 times in 8,570 such spots.
- **Blind human test.** One reviewer, 80 test spots, cards hidden: picked the real player 42.5% of the time (95% CI
  32-53%), i.e. could not tell the model from real players (reports/review/r1.md). One reviewer and 80 spots is a
  small test; spots where both options read the same were dropped first.
- **Not tested.** Per-player imitation is not scored.

- **Styles.** The maniac preset comes mostly from heads-up specialists (8% of their hands were at full 6-handed
  tables). At a 6-max table the model plays it looser than those players really did there (VPIP 41% vs 34%, PFR
  27% vs 23%). The other four styles are within 3 points of real VPIP and PFR at 6-handed tables. Limps of the
  tight-passive and loose-aggressive styles come out low (5.3% vs 8.2%, 1.2% vs 3.6%).

## Ethics and privacy

- Player ids in the data are obfuscated, and no real names are stored.
- Only the models and aggregate reports are published; the data never is.
- The sites' terms at the time of collection were not checked (see data.md).
- The model could serve as a component of a poker bot. Using one on real-money sites breaks their rules, and this
  project does not support it.

## Reproducing

The README lists every step. In order:
1. `build_decisions` → `build_features` → `build_player_stats` / `build_sizing_stats`
2. `train_main`, `train_sizing`
3. `build_traj_data` → `train_traj`
4. `build_seq_tokens` → `train_seq`
5. `build_size_within`
6. evaluate: `eval_main`, `eval_api`, `simulate`, `compare_sims`

Full rebuilds take hours to days on one machine with 8 GB of GPU memory and about 20 GB of RAM.
