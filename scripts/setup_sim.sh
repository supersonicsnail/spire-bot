#!/usr/bin/env bash
# Fetch and build the simulator: bpblakely/sts_lightspeed (all characters, A0-A20, RL env).
# Idempotent: re-running rebuilds without re-cloning.
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
SIM="$ROOT/third_party/sts_lightspeed"
SIM_COMMIT=482b3ef     # fork's master on 2026-11-04, the version tested here
PYBIND11_TAG=v2.13.6   # the fork pins pybind11 2.7.1, which does not build against Python 3.11+

if [[ ! -d "$SIM/.git" ]]; then
  git clone --recurse-submodules https://github.com/bpblakely/sts_lightspeed.git "$SIM"
fi
git -C "$SIM" checkout -q "$SIM_COMMIT"
git -C "$SIM" submodule update --init --recursive
git -C "$SIM/pybind11" fetch -q --depth 1 origin tag "$PYBIND11_TAG"
git -C "$SIM/pybind11" checkout -q "$PYBIND11_TAG"

"$ROOT/scripts/dev.sh" build
SPIRE_GPU=0 "$ROOT/scripts/dev.sh" sim

# Correctness checks shipped with the fork: determinism, clones, hidden-state leaks.
SPIRE_GPU=0 "$ROOT/scripts/dev.sh" third_party/sts_lightspeed/build/sts_env_check check 200 20
