"""Throughput of the sts_env Python VecEnv with a random (masked) policy.

    scripts/dev.sh python scripts/sim_bench.py --character watcher --ascension 20
"""

import argparse
import time

import numpy as np
import sts_env


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--character", default="watcher")
    ap.add_argument("--ascension", type=int, default=20)
    ap.add_argument("--envs", type=int, default=256)
    ap.add_argument("--threads", type=int, default=6)
    ap.add_argument("--seconds", type=float, default=10)
    args = ap.parse_args()

    env = sts_env.VecEnv(args.envs, args.ascension, threads=args.threads, characters=args.character)
    env.reset(np.arange(args.envs, dtype=np.uint64))
    rng = np.random.default_rng(0)

    steps, t0 = 0, time.time()
    while time.time() - t0 < args.seconds:
        actions = (rng.random(env.mask.shape) * env.mask).argmax(1).astype(np.int32)
        env.step(actions)
        steps += args.envs
    runs = env.pop_episodes()
    elapsed = time.time() - t0

    floors = [r["floor"] for r in runs]
    print(f"{args.character} A{args.ascension}, {args.envs} envs, {args.threads} threads, random policy")
    print(f"  {steps / elapsed:,.0f} steps/s, {len(runs) / elapsed:,.0f} runs/s, mean death floor {np.mean(floors):.1f}")


if __name__ == "__main__":
    main()
