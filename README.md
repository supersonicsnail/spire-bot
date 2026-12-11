<img src="assets/icon.svg" width="64" height="64" alt="">

# Spire Bot

A machine-learning bot for **Slay the Spire 1**, aiming for a **Watcher** that wins some **Ascension 20** runs.

- Simulator: [bpblakely/sts_lightspeed](https://github.com/bpblakely/sts_lightspeed) (C++, all four characters,
  A0-A20, Python RL env with action masks and player-visible observations).
- Method: the recipe from [Apotheosis](https://github.com/StS-Apotheosis/Apotheosis) (superhuman Ironclad, MIT),
  scaled down: start from its Ironclad network, pre-train on search labels, then search-improved self-play.
- Compute: this server (Ryzen 7 3750H, GTX 1660 Ti 6 GB) plus 200 Google Colab compute units.

See [docs/PLAN.md](docs/PLAN.md) for the plan and budget and [docs/HARDWARE.md](docs/HARDWARE.md) for measured speeds.

## Quick start

Everything builds and runs in Docker (`spire-bot-dev` image: Python 3.12, gcc, CMake, CUDA PyTorch).

```bash
scripts/setup_sim.sh                                   # clone + build the simulator, run its checks
scripts/dev.sh python scripts/sim_bench.py             # simulator speed (Watcher A20, random policy)
scripts/dev.sh python scripts/gpu_check.py             # PyTorch on the GPU, policy-net speed
scripts/dev.sh python                                  # a shell with `import sts_env` working
```

`scripts/dev.sh` mounts the project at `/work`, enables the GPU (`SPIRE_GPU=0` turns it off) and caps CPU use at
6 of 8 threads (`SPIRE_THREADS`), so the other services on this server keep running.

## Layout

| Path | What |
|---|---|
| `docker/Dockerfile` | build + training image |
| `scripts/` | setup, the container wrapper, benchmarks |
| `docs/` | plan, research notes, hardware measurements |
| `third_party/sts_lightspeed` | the simulator (cloned by `setup_sim.sh`, not committed) |
