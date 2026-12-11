# Hardware and measured speed

Measured 2026-12-11 on this server.

## Machine

| Part | Spec | Notes |
|---|---|---|
| CPU | AMD Ryzen 7 3750H, 4 cores / 8 threads, AVX2 | laptop chip; ~67 °C at light load |
| GPU | GTX 1660 Ti Max-Q, 6 GB, driver 580 | **`gemini-stt` holds 4.1 GB of it**: ~1.5 GB free for training |
| RAM | 15 GB, ~8 GB free, swap 90% used | keep datasets on disk |
| Disk | `/DATA`: 170 GB free; `/`: full | everything lives under `/DATA` |
| Other load | Home Assistant, Ollama, Firecrawl, Navidrome, Tailscale, TV kiosk | training is capped at 6 threads |

## Simulator (bpblakely/sts_lightspeed @ 482b3ef)

| Test | Result |
|---|---|
| `sts_env_check check 200 20` (determinism, clones, thread parity, hidden-state leaks) | OK |
| `sts_env_check control 20` (planted leaks must be caught) | caught |
| C++ bench, 1 thread, A0 | 276k steps/s |
| C++ bench, 6 / 8 threads, A0 | 1.20M / 1.29M steps/s |
| Python `VecEnv`, Watcher A20, 256 envs, 6 threads, random policy | **195k steps/s** (5.7k runs/s) |
| Python `VecEnv`, Watcher A0, same | 220k steps/s |

Linux build fixes (the fork is tested on Windows/MSVC only), all applied by `scripts/setup_sim.sh` / `dev.sh sim`
without editing the fork's sources:

- `-include algorithm -include numeric -include cstring`: MSVC pulls these in transitively, GCC does not.
- `-DCMAKE_POSITION_INDEPENDENT_CODE=ON`: the static core is linked into the Python module.
- pybind11 submodule moved from 2.7.1 to v2.13.6 (2.7.1 fails on Python 3.11+); `setuptools` in the image.

## Policy network on the GPU (`scripts/gpu_check.py`)

Stand-in network: 4-layer transformer, 48 tokens, d=192, 1.8M parameters.

| | Speed |
|---|---|
| Inference fp32, batch 1024 | **~9.8k states/s** |
| Inference fp16 (autocast) | ~2.8k states/s: **3x slower, use fp32 on this card** |
| Inference on CPU, 6 threads | ~0.4k states/s |
| Training fp32, batch 256 | ~3.0k samples/s |
| Peak GPU memory | 0.6 GB |

## What this means

- The **network**, not the simulator, is the bottleneck: ~10k decisions/s against ~200k simulator steps/s.
  Plain PPO here runs at roughly 5-9k decisions/s.
- Search-improved targets (Apotheosis style) cost ~50-300 network passes per decision, so they belong on the
  cheaper, label-once stages or on Colab GPUs.
- Hand-written search labels (no network) run at simulator speed: generate them here, 24/7.
- Freeing the GPU memory held by `gemini-stt` during training runs would allow larger batches and models.
