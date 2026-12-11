#!/usr/bin/env bash
# Run a command in the spire-bot-dev container with the project mounted at /work.
#   scripts/dev.sh python scripts/gpu_check.py
#   scripts/dev.sh build        # (re)build the image
#   scripts/dev.sh sim          # configure + compile the simulator and the sts_env module
# GPU: on by default; SPIRE_GPU=0 runs CPU-only. SPIRE_THREADS caps CPU use (default 6 of 8).
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
IMAGE=spire-bot-dev:latest
THREADS="${SPIRE_THREADS:-6}"
# The default ~/.docker config is unreadable on this host; use a project-local one.
export DOCKER_CONFIG="$ROOT/.docker-config"
mkdir -p "$DOCKER_CONFIG" "$ROOT/.cache"

if [[ "${1:-}" == "build" ]]; then
  exec docker build -t "$IMAGE" "$ROOT/docker"
fi

if [[ "${1:-}" == "sim" ]]; then
  set -- bash -c "cd third_party/sts_lightspeed && \
    cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release -DSTS_PYTHON=ON \
      -DCMAKE_POSITION_INDEPENDENT_CODE=ON -DPYTHON_EXECUTABLE=\$(which python) \
      '-DCMAKE_CXX_FLAGS=-include algorithm -include numeric -include cstring' && \
    cmake --build build -j$THREADS"
fi

gpu_args=()
if [[ "${SPIRE_GPU:-1}" != "0" ]]; then
  gpu_args=(--runtime nvidia -e NVIDIA_VISIBLE_DEVICES=all -e NVIDIA_DRIVER_CAPABILITIES=compute,utility)
fi

tty_args=()
[[ -t 0 && -t 1 ]] && tty_args=(-it)

exec docker run --rm "${tty_args[@]}" "${gpu_args[@]}" \
  --cpus "$THREADS" \
  --user "$(id -u):$(id -g)" \
  -e HOME=/work/.cache -e USER=spire -e LOGNAME=spire \
  -e TORCHINDUCTOR_CACHE_DIR=/work/.cache/torchinductor \
  -e OMP_NUM_THREADS="$THREADS" \
  -e PYTHONPATH=/work/third_party/sts_lightspeed/build:/work \
  -v "$ROOT:/work" -w /work \
  "$IMAGE" "$@"
