<img src="assets/icon.svg" width="56" height="56" alt="">

# Spire Bot · Watcher at Ascension 0

Can a small neural network learn to play a deck-building game by watching a slower search algorithm? This project tests that question in *Slay the Spire*. The Watcher can enter Wrath to double her attack damage, but incoming attacks double too. A good move depends on whether the rest of the hand can finish the fight or get her out of Wrath.

**Search won 5 of 500 runs** and lost **34.8% less HP** than Scripted in matched fights. The Imitation hybrid averaged **24.90 floors** and took **65% of Search’s time** per combat action.

## Full runs

Each policy played the same **500 previously unseen seeds** (10001–10500) through the Act 3 boss. Clear rates use all 500 starts as the denominator. The Heart is disabled.

| Policy | Act 1 | Act 2 | Act 3 win | Mean floor | Median | HP lost/fight | Survival | ms/action |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Random | 0.0% | 0.0% | 0.0% | 3.32 | 3 | 29.814 | 59.54% | 0.0083 |
| Scripted | 49.0% | 3.0% | 0.0% | 20.16 | 16 | 12.104 | 91.00% | 0.1836 |
| Search | 78.4% | 22.0% | 1.0% | 27.89 | 29 | 11.088 | 93.39% | 0.9729 |
| Imitation | 70.4% | 13.8% | 0.2% | 24.90 | 24 | 11.551 | 92.58% | 0.6408 |

![Act clear rates and mean floor for the four policies](docs/charts/fullrun_progression.png)

## Matched fights

Across full runs, Search reduced mean HP loss by 8.39%, below the 20% target. Stronger policies reach harder fights. To separate that effect from combat skill, each bot also played **the same 500 combat states**. On a Scripted route, the requested encounter cycles from fight 1 through 10 by seed. If the route ends early, its final fight supplies the snapshot. Each policy gets a fresh clone with the same deck, HP, potions, enemies and RNG state.

| Policy | HP lost/fight | HP reduction vs Scripted | Survival | ms/action |
|---|---:|---:|---:|---:|
| Random | 36.022 | -147.98% | 56.6% | 0.0092 |
| Scripted | 14.526 | 0.00% | 84.0% | 0.2124 |
| Search | 9.474 | 34.78% | 94.0% | 1.2262 |
| Imitation | 10.764 | 25.90% | 92.0% | 0.7952 |

![HP loss and survival for matched fights](docs/charts/combat_hp_and_survival.png)

HP loss is the positive part of starting HP minus post-fight HP, before rewards and act healing. It includes deaths and allows healing within a fight. Survival counts fights ending above zero HP. Latency measures policy calls on CPU, including planning and cached moves, excluding simulator steps and fixture setup. Full runs also include noncombat actions. Five processes ran concurrently, so timings vary with system load.

## How the policies work

- **Random** samples legal actions with a resettable random stream. It also makes random map and reward choices.
- **Scripted** ranks immediate damage, defense and stance changes. It shares the [macro policy](spire_bot/macro/watcher_macro.py) with Search and Imitation. This policy scores visible paths, shop offers, deck changes, rest sites and events.
- **Search** uses [best-first search](spire_bot/search/combat_search.py) over simulator clones, evaluating up to 128 candidate moves at depth up to 10 per plan. It values lethal damage, incoming attacks, block, stance and scaling powers. It scores End Turn without stepping into the next turn. Draws and choices stop a branch, and the bot replans from the live observation. Cached moves require an exact observation match.
- **Imitation** uses a [PyTorch scorer](spire_bot/ml/model.py) for each state–action pair. A shared state projection combines with each legal candidate projection. Two SiLU stages produce a scalar score. Padding is masked during training. The benchmark uses a **hybrid**. When the largest softmax probability falls below 0.62, a 40-node search supplies a plan. Otherwise the network picks the highest score. A fixed handler completes selection prompts. In the matched fights, the network selected 2,862 actions and search supplied 5,029, including cached moves. Forced moves and selection prompts account for the remaining 1,091.

On development seeds 1–100, disabling the fallback produced a mean floor of 20.99, below Scripted’s 21.88. The hybrid reached 25.24. The held-out results measure the hybrid, so they cannot establish that the network alone beats Scripted.

## Learning from Search

The teacher generated **156,167 non-forced combat decisions** on development seeds 1–600. A seeded split assigned 480 whole runs to training and 120 to validation. AdamW trained for 40 epochs on the local NVIDIA GPU with cosine learning-rate decay. The lowest validation cross-entropy selected the [checkpoint](artifacts/watcher_imitation_best.pt).

At epoch 37, the model matched the teacher on 72.85% of validation decisions. The plot compares policy latency in matched fights with the learning curves.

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
scripts/dev.sh python scripts/collect.py
scripts/dev.sh python -m spire_bot.ml.train runs/watcher.npz artifacts/watcher_imitation_best.pt --device cuda --epochs 40 --hidden-dim 192 --batch-size 1024 --lr .002
mv artifacts/watcher_imitation_best.json results/imitation_training_history.json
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
