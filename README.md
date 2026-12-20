<img src="assets/icon.svg" width="56" height="56" alt="">

# Spire Bot · Watcher at Ascension 0

Can a small neural network learn to play a deck-building game by watching a slower search algorithm? This project tests that question in *Slay the Spire*. The Watcher can enter Wrath to double her attack damage, but incoming attacks double too. A good move depends on whether the rest of the hand can finish the fight or get her out of Wrath.

Two frozen policies were evaluated once on **500 held-out seeds (10001–10500)**. v2 Search comes from commit `998280c`. The pure-Imitation checkpoint is `artifacts/watcher_imitation_best.pt` (v4 features, DAgger round 1, 3× boss/elite loss weight). **Search won 95 of 500 runs (19.0%)** and averaged **39.43 floors**. **Imitation won 38 (7.6%)** and averaged **33.68 floors** without ever calling Search. It took 51% of Search’s time per matched-fight action (3.02 ms vs 5.88 ms).

The test set is unchanged since v1. Earlier evaluations used only development seeds 1–100 and extra validation seeds 2501–2800, and no tuning or checkpoint choice looked at 10001–10500. The three seed sets are reported separately below.

## Held-out full runs (seeds 10001–10500)

Each policy played the same 500 seeds through the Act 3 boss. Clear rates use all 500 starts as the denominator. The Heart is disabled.

| Policy | Act 1 | Act 2 | Act 3 win | Mean floor | Median | HP lost/fight | Survival | ms/action |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Random | 0.0% | 0.0% | 0.0% | 3.32 | 3 | 29.814 | 59.54% | 0.0081 |
| Scripted | 40.4% | 2.2% | 0.2% | 19.61 | 16 | 11.815 | 90.96% | 0.2556 |
| Search (v2) | 89.2% | 60.4% | 19.0% | 39.43 | 45 | 9.515 | 95.94% | 6.9579 |
| Imitation (v2) | 83.6% | 40.4% | 7.6% | 33.68 | 33 | 10.771 | 94.67% | 2.4641 |

Standard errors are about 1.8 points for Search’s win rate and 1.2 points for Imitation’s. Across full runs, Search lost 19.47% less HP per fight than Scripted and Imitation lost 8.84% less. Stronger policies reach harder fights, so this comparison understates combat skill.

![Act clear rates and mean floor for the four policies on held-out seeds](docs/charts/fullrun_progression.png)

**Boss fights are still the main bottleneck.** Runs that end on a boss floor (16, 33 or 50) account for 241 of Search’s 405 losses and 229 of Imitation’s 462. Search most often dies to the Act 3 boss (121 runs). Imitation most often dies to the Act 2 boss (111 runs), which is where it falls behind Search: 40.4% vs 60.4% Act 2 clears.

## Held-out matched fights (seeds 10001–10500)

Each bot also played **the same 500 combat states**. On a Scripted route, the requested encounter cycles from fight 1 through 10 by seed. If the route ends early, its final fight supplies the snapshot. Each policy gets a fresh clone with the same deck, HP, potions, enemies and RNG state.

| Policy | HP lost/fight | HP reduction vs Scripted | Survival | ms/action |
|---|---:|---:|---:|---:|
| Random | 36.954 | -182.35% | 53.4% | 0.0089 |
| Scripted | 13.088 | 0.00% | 84.8% | 0.2072 |
| Search (v2) | 6.972 | 46.73% | 97.2% | 5.8785 |
| Imitation (v2) | 8.706 | 33.48% | 95.6% | 3.0218 |

In these fights the network made 8,396 decisions. Another 601 moves were forced, and a fixed handler resolved 955 selection prompts.

![HP loss and survival for matched fights on held-out seeds](docs/charts/combat_hp_and_survival.png)

HP loss is the positive part of starting HP minus post-fight HP, before rewards and act healing. It includes deaths and allows healing within a fight. Survival counts fights ending above zero HP. Latency measures policy calls on CPU, including planning and cached moves, excluding simulator steps and fixture setup. Full runs also include noncombat actions. Five processes ran concurrently, so timings vary with system load.

## v1 vs v2 on the same held-out seeds

v1 is the earlier benchmark from commit `3ce81d7`. All three policies share the [macro policy](spire_bot/macro/watcher_macro.py), and Stage 2 changed it. That change moved Scripted too: its Act 1 clear rate fell from 49.0% to 40.4%. Matched-fight snapshots follow Scripted routes, so v1 and v2 matched fights do not use identical states.

| Held-out 10001–10500 | v1 Search | v2 Search | v1 Imitation | v2 Imitation |
|---|---:|---:|---:|---:|
| Win rate | 1.0% | 19.0% | 0.2% | 7.6% |
| Act 1 clear | 78.4% | 89.2% | 56.0% | 83.6% |
| Act 2 clear | 22.0% | 60.4% | 7.2% | 40.4% |
| Mean floor | 27.89 | 39.43 | 21.33 | 33.68 |
| Matched HP lost/fight | 9.474 | 6.972 | 12.612 | 8.706 |
| Matched survival | 94.0% | 97.2% | 89.8% | 95.6% |
| Matched ms/action | 1.230 | 5.879 | 0.717 | 3.022 |

v2 Search spends more time per action: a 384-node budget, 768 in elite and boss fights, and depth up to 16. v2 Imitation uses a larger attention model and richer features, so it is also slower than v1 per action.

## Development and validation seeds

These numbers guided development. They are not held-out results.

**Development seeds 1–100** were used for every Search, macro and Imitation change. v2 Search reached 22% wins, 94% Act 1, 64% Act 2 and 41.49 mean floor ([Stage 2](results/watcher_a0_stage2_dev.json)). Pure-Imitation rounds on these seeds ([Stage 3](results/watcher_a0_stage3_dev.json)):

| Dev 1–100, zero search fallback | Win | Act 2 | Mean floor |
|---|---:|---:|---:|
| v3 features, base | 10% | 46% | 34.83 |
| v3 features, + DAgger round 1 | 1% | 42% | 35.07 |
| v4 features, base | 9% | 41% | 34.29 |
| v4 features, + DAgger round 1 + 3× hard-room weight (final) | 4% | 34% | 33.62 |

With 100 seeds the standard error on win rate is about 3 points, so checkpoints were picked on **300 extra validation seeds (2501–2800)** that were never collected, labelled or trained on:

| Extra validation 2501–2800 | Win | Act 1 | Act 2 | Mean floor |
|---|---:|---:|---:|---:|
| v2 Search (teacher) | 21.33% | 91.67% | 56.00% | 39.61 |
| v3 base | 6.67% | 82.67% | 35.00% | 32.70 |
| v3 + DAgger 1 | 7.33% | 85.00% | 37.33% | 33.75 |
| v4 base | 6.00% | 81.33% | 34.67% | 32.30 |
| v4 base + 3× hard-room weight | 6.67% | 83.33% | 37.00% | 32.84 |
| **v4 + DAgger 1 + 3× hard-room weight (frozen)** | **7.67%** | 83.67% | 36.67% | 33.68 |

Neither v3 checkpoint was kept after the v4 feature change. Among the v4 checkpoints, the frozen one had the best win rate and mean floor on these seeds.

## What did not work

- **Higher teacher agreement did not buy wins.** Moving from v3 to v4 features raised validation agreement from 79.21% to 80.36% on base data (local training logs, not committed). The final checkpoint reached 79.90% on its own validation split. Win rates on 2501–2800 stayed between 6.0% and 7.7% for every checkpoint, within about 1.5 points of standard error.
- **DAgger round 1 and 3× boss/elite loss weighting were flat on gameplay.** On 2501–2800 they changed win rate by at most 1.7 points and mean floor by at most 1.4. On the 100-seed dev slice, DAgger regressed: v3 fell from 10% to 1% wins, and the final v4 checkpoint scored 4% against 9% for v4 base.
- **Boss fights remain the bottleneck** for both Search and pure Imitation, as the held-out death floors above show.

## How the policies work

- **Random** samples legal actions with a resettable random stream. It also makes random map and reward choices.
- **Scripted** ranks immediate damage, defense and stance changes. It shares the [macro policy](spire_bot/macro/watcher_macro.py) with Search and Imitation. This policy scores visible paths, shop offers, deck changes, rest sites and events.
- **Search** uses [best-first search](spire_bot/search/combat_search.py) over simulator clones: up to 384 nodes per plan, 768 in elite and boss fights, at depth up to 16. It values lethal damage, incoming attacks, block, stance, scaling powers and known boss cycles. It scores End Turn without stepping into the next turn. Draws and choices stop a branch, and the bot replans from the live observation.
- **Imitation** uses a [PyTorch policy](spire_bot/ml/model.py) with about 507k parameters. A state token and one token per legal candidate pass through two layers of self-attention with padding masks, and each candidate gets a score. Features come from public observations only: statuses, hand, pile counts, relics, potions, enemy intents and boss-cycle flags, plus per-candidate projections of damage, block, stance and energy. The network picks the highest score and never calls Search.

## Learning from Search

The teacher labelled **496k non-forced decisions** on seeds 101–1300. DAgger round 1 then rolled out the base student on seeds 1301–1900 and had Search label the states it visited (202k labels). The final model was retrained from scratch on both sets for 20 epochs with AdamW on the local NVIDIA GPU. Boss and elite decisions counted 3× in the loss. The lowest validation cross-entropy selected the [checkpoint](artifacts/watcher_imitation_best.pt). The training guards refuse dev seeds 1–100 and held-out seeds 10001–10500.

At epoch 20 the final model matched the teacher on 79.90% of validation decisions (82.12% on training decisions). The plot compares policy latency in held-out matched fights with these learning curves.

![Matched combat latency versus HP loss, and teacher agreement by epoch](docs/charts/ml_speed_vs_quality.png)

## Limits

- The benchmark covers one character, A0 and one simulator version. It gives no evidence about A20, the Heart or performance in the retail game.
- Search estimates forced turn endings and cannot plan around the next hand. Hidden intents, relic triggers and long-term scaling can defeat the evaluator. It uses public observations and legal masks, but simulator effects on clones can depend on randomness.
- The matched sample emphasizes early fights and follows Scripted routes. Its results need not transfer to late bosses. Death caps net HP loss at the HP available, so survival matters too.
- Teacher agreement measures action prediction on teacher trajectories. A student mistake changes the states it sees. Small differences in rare wins are uncertain.

## Reproduce

From the repository root on Linux with Docker and NVIDIA Container Toolkit, build the pinned simulator and run the tests. The repository includes the trained checkpoint. For CPU-only evaluation, set `SPIRE_GPU=0` after setup.

```bash
scripts/setup_sim.sh
scripts/dev.sh python -m unittest discover -s tests
python3 -m venv .cache/figures
.cache/figures/bin/pip install matplotlib nbformat
.cache/figures/bin/python -c 'import nbformat; nbformat.validate(nbformat.read("notebooks/train_watcher_imitation.ipynb", 4))'
```

To retrain locally, run these commands with the GPU enabled. The [Colab notebook](notebooks/train_watcher_imitation.ipynb) also accepts the generated dataset.

```bash
scripts/dev.sh python scripts/collect.py --first 101 --last 1300 --output runs/base.npz
scripts/dev.sh python -m spire_bot.ml.train runs/base.npz --checkpoint artifacts/watcher_imitation_base.pt --epochs 20
scripts/dev.sh python scripts/collect.py --first 1301 --last 1900 --output runs/dagger1.npz \
    --student artifacts/watcher_imitation_base.pt --source 1
scripts/dev.sh python -m spire_bot.ml.train runs/base.npz runs/dagger1.npz --checkpoint artifacts/watcher_imitation_best.pt \
    --epochs 20 --hard-weight 3 --history results/imitation_training_history.json
scripts/dev.sh python scripts/stage3_dev.py --checkpoint artifacts/watcher_imitation_best.pt --label "my run"
```

Use development seeds for changes. The second command reproduces both final benchmarks with frozen policies and overwrites the saved results. The chart script can run independently on the committed JSON files.

```bash
scripts/dev.sh python scripts/benchmark.py
scripts/dev.sh python scripts/benchmark.py --held-out
.cache/figures/bin/python scripts/generate_charts.py
```

[Full-run records](results/heldout_500_fullrun.json) · [Matched fights](results/heldout_500_combat.json) · [Training history](results/imitation_training_history.json)

## Credits

The C++ simulator and Python environment come from [bpblakely/sts_lightspeed](https://github.com/bpblakely/sts_lightspeed/tree/482b3ef), built on gamerpuppy's work (MIT). *Slay the Spire* is by Mega Crit.
