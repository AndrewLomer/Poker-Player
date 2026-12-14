# Project spec

v0.1 (drafted 2026-12-09, approved 2026-12-14). Sheet tasks 1.1, 1.3 and 1.4.

## Goal

Imitate what human No-Limit Hold'em **cash-game** players actually do: given a game state, predict the action a
real player would take and how much they would bet. The model learns this from real hands (behavioural cloning).

It is **not** a solver and does not try to play well. Game-theory-optimal play (GTO) is not the target. Where human
play differs from GTO, the model should follow the humans, including their leaks: limping, min-raising, folding too
much to 3-bets, and so on.

Intended uses:
- study and analysis: what would a typical player at these stakes do here, and how often;
- simulating realistic opponents (scripts/simulate.py);
- research on imitation learning when most cards are hidden.

Not intended for real-time assistance during play on poker sites. Most sites ban such tools, and the model is
not built or tested for it.

## Whose behaviour

The model plays like **the average player of a given site and stakes, conditioned on that player's own tendencies**:

- With no player statistics it plays like a typical player of that site and stakes, using population defaults
  from `models/population_v1.json`.
- Given a player's statistics, it plays in that player's style. The statistics are VPIP, PFR, 3-bet, limp, fold to
  3-bet, c-bet, aggression factor and six sizing tendencies, measured over the player's earlier hands and shrunk
  toward the population average when there are few hands.

So one model covers tight regulars, loose recreational players and everything between, without a separate model or
learned embedding per player type. The simulator checks this. Real players' statistics were fed to the model, and
the simulated players reproduced each group's style: grouped by real VPIP, simulated VPIP ran 15/18/21/28/38/52%
against real 13/18/22/29/42/61%. The loosest groups look compressed, but that is how they were measured: grouped by
all their hands, while the model sees only earlier hands shrunk toward the average. Against those inputs the
model is calibrated. See the model card.

Considered and not chosen:
- one model of winning regulars only: too little data, and not the goal;
- a single named player: too little data;
- learned player embeddings (task 6.3): not needed, since the statistics already carry the style.

Named styles come from the data instead (`poker_player/styles.py`, `reports/styles/report.md`): real players with
300+ hands clustered on VPIP, PFR, limp, 3-bet and AF into tight-aggressive, tight-passive, loose-aggressive,
loose-passive and maniac. A style's preset is its players' pooled statistics, for the site and stakes where possible.
Styles are regions of a continuum, not separate types. Seated at a simulated 6-max table, each style plays close to
how real players of that style played at full 6-handed tables (`reports/styles/sim_ps_100nl`).

## Data

HandHQ hands from "A Dataset of Poker Hand Histories" (Zenodo): about 36M anonymised NLHE cash hands.
- July 2009, 6 sites (PokerStars, Full Tilt, iPoker, Ongame, Party, Absolute), 25NL to 1000NL.
- 292.7M decisions.
- Players' cards are known only when shown at showdown.

See [data.md](data.md).

## Decision variables (inputs)

Public inputs, all in big blinds where they are amounts:

| Group | Variables |
|---|---|
| Table | site, stakes, players dealt, table size (PokerStars / Full Tilt only), positions |
| Stacks and pot | own stack, effective stack, pot, amount to call, pot odds, stack-to-pot ratio, whether calling is all-in (stacks are unknown on iPoker) |
| Street state | street, players still in, raises this street, preflop aggressor, board texture (paired, suited, connected, ...) |
| Action history | flat features (last aggressor, raise sizes, callers, limpers, earlier streets' aggression) and the last 24 actions as a sequence |
| Player tendencies | own, average of opponents still in, and the main villain's: VPIP, PFR, 3-bet, limp, fold to 3-bet, c-bet, AF, hands seen; own sizing tendencies |

Optional private input: the acting player's hole cards. Preflop the model uses one of 169 hand classes. Postflop it
uses hand strength on the board: made hand, draws, kickers, nut flush and so on.

## Outputs

- **Action:** fold / check-or-call / bet-or-raise, with probabilities. Folding is never offered when checking is free.
- **Size**, for bets and raises: one of 15 size buckets with probabilities, then an amount. Buckets are preflop
  multiples of the bet faced, postflop fractions of the pot, postflop raise multiples, and all-in. In sample mode
  the amount is a real size drawn from the bucket; otherwise it is the bucket's median. The amount is always legal.
- **Legal ranges**, the models used, and the top reasons. Reasons are SHAP values from the gradient-boosted model,
  so they only approximate the neural model.
- **Mode:** `sample`, which draws like a human (use it for simulation), or `argmax`, the most likely action.

## Models (v0.1)

| Situation | Action | Size |
|---|---|---|
| Hole cards unknown | `models/seq_B2`: neural, features plus action sequence | `models/sizing_v2`: LightGBM with player sizing tendencies |
| Hole cards given | `models/traj_v9_sizes`: latent-card model trained on whole hands, every street | its size head, with sizing_v2 as offset |
| Amount within the chosen bucket | | `models/size_within_v1`: real sizes per site × bucket × street |

How the card model works: most players' cards are never shown. So the model treats each player's hand as one
unknown combo held over the whole hand, and sums over all combos. It also models which losing hands get shown at
showdown, where that depends on the site.

Interfaces:
- Python: `poker_player.predict.Predictor`
- Command line: `python -m poker_player.cli predict | play`
- Simulator: `scripts/simulate.py`

## Out of scope for v0.1

- Tournaments, other poker variants, and other table formats than the data has.
- Modern play. The data is from 2009, and today's games are tighter and more solver-influenced (task 7.6).
- Any claim of winning play.
