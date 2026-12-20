<img src="assets/icon.svg" width="56" height="56" alt="">

# Spire Bot · Watcher at Ascension 0

Can a small neural network learn to play a deck-building game by watching a slower search algorithm? This project tests that question in *Slay the Spire*. The Watcher can enter Wrath to double her attack damage, but incoming attacks double too. A good move depends on whether the rest of the hand can finish the fight or get her out of Wrath.

**Search won 5 of 500 runs** and lost **34.8% less HP** than Scripted in matched fights. Imitation averaged **21.33 floors** and took **58% of Search’s time** per combat action.

Without a search fallback, Imitation won once and Scripted never won. Imitation reached 1.17 more floors on average and lost 13.18% less HP in matched fights. Across full runs, it lost 1.38% more HP per fight than Scripted. One win is too little evidence to claim a reliable win-rate advantage.

## Full runs

Each policy played the same **500 held-out seeds** (10001–10500) through the Act 3 boss. Clear rates use all 500 starts as the denominator. The Heart is disabled. These seeds were excluded from training and tuning. This rerun uses the same test set as the earlier hybrid benchmark.

| Policy | Act 1 | Act 2 | Act 3 win | Mean floor | Median | HP lost/fight | Survival | ms/action |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Random | 0.0% | 0.0% | 0.0% | 3.32 | 3 | 29.814 | 59.54% | 0.0083 |
| Scripted | 49.0% | 3.0% | 0.0% | 20.16 | 16 | 12.104 | 91.00% | 0.1828 |
| Search | 78.4% | 22.0% | 1.0% | 27.89 | 29 | 11.088 | 93.39% | 0.9796 |
| Imitation | 56.0% | 7.2% | 0.2% | 21.33 | 21 | 12.271 | 91.50% | 0.5731 |

![Act clear rates and mean floor for the four policies](docs/charts/fullrun_progression.png)

## Matched fights

Across full runs, Search reduced mean HP loss by 8.39%, below the 20% target. Stronger policies reach harder fights. To separate that effect from combat skill, each bot also played **the same 500 combat states**. On a Scripted route, the requested encounter cycles from fight 1 through 10 by seed. If the route ends early, its final fight supplies the snapshot. Each policy gets a fresh clone with the same deck, HP, potions, enemies and RNG state.

| Policy | HP lost/fight | HP reduction vs Scripted | Survival | ms/action |
|---|---:|---:|---:|---:|
| Random | 36.022 | -147.98% | 56.6% | 0.0092 |
| Scripted | 14.526 | 0.00% | 84.0% | 0.2058 |
| Search | 9.474 | 34.78% | 94.0% | 1.2300 |
| Imitation | 12.612 | 13.18% | 89.8% | 0.7168 |

![HP loss and survival for matched fights](docs/charts/combat_hp_and_survival.png)

HP loss is the positive part of starting HP minus post-fight HP, before rewards and act healing. It includes deaths and allows healing within a fight. Survival counts fights ending above zero HP. Latency measures policy calls on CPU, including planning and cached moves, excluding simulator steps and fixture setup. Full runs also include noncombat actions. Five processes ran concurrently, so timings vary with system load.

## How the policies work

- **Random** samples legal actions with a resettable random stream. It also makes random map and reward choices.
- **Scripted** ranks immediate damage, defense and stance changes. It shares the [macro policy](spire_bot/macro/watcher_macro.py) with Search and Imitation. This policy scores visible paths, shop offers, deck changes, rest sites and events.
- **Search** uses [best-first search](spire_bot/search/combat_search.py) over simulator clones, evaluating up to 128 candidate moves at depth up to 10 per plan. It values lethal damage, incoming attacks, block, stance and scaling powers. It scores End Turn without stepping into the next turn. Draws and choices stop a branch, and the bot replans from the live observation. Cached moves require an exact observation match.
- **Imitation** uses a [PyTorch scorer](spire_bot/ml/model.py) for each state–action pair. A shared state projection combines with each legal candidate projection. Two SiLU stages produce a scalar score. Padding is masked during training. The network picks the highest score even when scores are close. It never calls Search. In matched fights the network made 7,727 decisions, 859 moves were forced and a fixed handler resolved 280 selection prompts.

The earlier hybrid used a search fallback for uncertain predictions. With that fallback disabled, the original network averaged 20.99 floors on development seeds 1–100, below Scripted’s 21.88. The retrained network averaged 22.43 floors on those same development seeds. It adds 12 features computed from the visible hand and board, including estimated damage, useful block and energy after a play. The follow-up damage estimate counts attacks affordable individually, so it can overstate what fits in a turn.

## Learning from Search

The teacher generated **156,167 non-forced combat decisions** on development seeds 1–600. A seeded split assigned 480 whole runs to training and 120 to validation. AdamW trained for 40 epochs on the local NVIDIA GPU with cosine learning-rate decay. The lowest validation cross-entropy selected the [checkpoint](artifacts/watcher_imitation_best.pt).

At epoch 40, the model matched the teacher on 76.18% of validation decisions. The plot compares policy latency in matched fights with the learning curves.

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
