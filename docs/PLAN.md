# Plan: a Watcher A20 bot

Goal: a Watcher that **sometimes beats the Act 3 boss at Ascension 20** (5-20% of runs), trained on this server
plus **200 Colab compute units**. Not a goal: beating Apotheosis's Ironclad (93.6% Heart kills at A20).

## Prior work this builds on

| Project | What we take |
|---|---|
| [bpblakely/sts_lightspeed](https://github.com/bpblakely/sts_lightspeed) | Simulator: all characters, A0-A20, `sts_env` with masks, player-visible obs, clone, run logs and reports |
| [Apotheosis](https://github.com/StS-Apotheosis/Apotheosis) ([report](https://sts-apotheosis.github.io/report-001.html)) | Method; MIT network + search code in `python/sts_train/`; Ironclad weights to start from. Training code is not public. Author says other characters are in progress. |
| [sts-lightspeed-toolkit](https://github.com/bpblakely/sts-lightspeed-toolkit) | Playing simulator runs back in the real game, example model |
| Bottled AI, AscensionAI, AlphaStS | Baselines and ideas (scripted Watcher, behaviour cloning then PPO, AlphaZero fights) |

## Stages

1. **Environment** (done: builds on Linux, checks pass, see HARDWARE.md). Next: a Watcher-aware tokenizer over the
   `sts_env` observation, matching Apotheosis's token scheme so its weights load.
2. **Transfer**: load Apotheosis's Ironclad network; new embeddings for Watcher cards, stance, mantra, retain.
3. **Search labels**: exhaustive search over a turn's plays with a hand-written score (damage, block, kills,
   *never end a turn in Wrath into a big hit*), on millions of Watcher combat states. CPU only, runs here 24/7.
4. **Supervised pre-training** on those labels.
5. **Search-improved self-play on single fights** (Apotheosis stage 1): reward `dHP/80 + 3*win`, K re-rolled worlds
   per decision (`Env.clone()` + re-seeded hidden state).
6. **Full runs, A0 -> A10 -> A20**: reward per floor + win; learned card-pick value; map, shop, events by rules.
7. **Real game**: replay runs in the game with the toolkit, check for simulator differences.

Evaluation throughout: the same 500 seeds, greedy play, win rate and death floor (`RunStats`).

## Compute budget (200 Colab units)

| Phase | Where | Units |
|---|---|---|
| Development, debugging, search-label generation, evaluation | this server | 0 |
| Throughput test on Colab runtimes | Colab | ~5 |
| Supervised pre-training (if too slow here) | L4 | ~25 |
| Self-play on fights | L4 + CPU runtimes | ~60 |
| Full runs and the Ascension climb | L4 + CPU runtimes | ~65 |
| Reserve (a failed run will happen) | | ~45 |

Approximate unit rates (user-measured, Google publishes none): CPU high-RAM ~0.14/h, T4 ~1.1/h, L4 ~1.5-1.9/h,
TPU v5e-1 ~2.9/h, A100 ~5-7/h. Check them in Colab's resources panel before committing.

## Expected results (estimates, wide uncertainty)

| After | A0 wins | A20 wins (Act 3 boss) |
|---|---|---|
| Search-label pre-training | ~20-40% | ~0-3% |
| Self-play on fights | ~40-65% | ~3-10% |
| Full runs + Ascension climb | ~55-80% | ~8-25% |

Biggest levers: how much the Ironclad network transfers, the quality of the search score (Wrath safety above all),
and learned card picks.
