"""Collect Search-teacher combat labels on training seeds, in parallel shards.

Behaviour cloning (the teacher plays):
    scripts/dev.sh python scripts/collect.py --first 101 --last 1300 --output runs/base.npz
DAgger (a student checkpoint plays, the teacher labels its states):
    scripts/dev.sh python scripts/collect.py --first 1301 --last 1900 --output runs/dagger1.npz \
        --student artifacts/watcher_imitation_base.pt --source 1

Seeds must lie in 101..9999: dev seeds 1..100 stay a clean validation gauge
and held-out seeds 10001..10500 are never touched.
"""
import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from time import perf_counter

from spire_bot.ml.dataset import DEV, _check_seeds, merge_datasets

ARGS = None


def shard(job):
    import torch

    from spire_bot.agents.full_run import SearchFullRunAgent

    torch.set_num_threads(1)
    i, seeds = job
    teacher = SearchFullRunAgent()
    student = None
    if ARGS.student:
        from spire_bot.ml.imitation_agent import ImitationWatcherCombatAgent
        student = ImitationWatcherCombatAgent(ARGS.student)
    from spire_bot.ml.dataset import collect_imitation_dataset
    path = Path(ARGS.shards) / f"{Path(ARGS.output).stem}_{i:04d}.npz"
    start = perf_counter()
    count = collect_imitation_dataset(teacher.combat_agent, teacher.macro_agent, seeds, path,
                                      max_steps=10000, require_complete=True, student_agent=student,
                                      beta=ARGS.beta, source=ARGS.source, rng_seed=seeds[0])
    print(path, count, f"{perf_counter() - start:.0f}s", flush=True)
    return path


def init(args):
    global ARGS
    ARGS = args


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--first", type=int, default=101)
    parser.add_argument("--last", type=int, default=1300)
    parser.add_argument("--output", default="runs/base.npz")
    parser.add_argument("--shards", default="runs/shards")
    parser.add_argument("--student", help="DAgger: checkpoint whose moves are executed")
    parser.add_argument("--beta", type=float, default=0.0, help="DAgger: chance to execute the teacher move")
    parser.add_argument("--source", type=int, default=0, help="Tag: 0 teacher rollouts, k DAgger round k")
    parser.add_argument("--per-shard", type=int, default=10)
    parser.add_argument("--workers", type=int, default=6)
    args = parser.parse_args()
    seeds = list(range(args.first, args.last + 1))
    _check_seeds(seeds, allow_dev=False)
    assert not set(seeds) & set(DEV)
    Path(args.shards).mkdir(parents=True, exist_ok=True)
    jobs = [(i, seeds[j:j + args.per_shard]) for i, j in enumerate(range(0, len(seeds), args.per_shard))]
    start = perf_counter()
    with ProcessPoolExecutor(args.workers, initializer=init, initargs=(args,)) as pool:
        paths = list(pool.map(shard, jobs))
    count = merge_datasets(paths, args.output)
    print(args.output, count, "decisions", f"{perf_counter() - start:.0f}s")


if __name__ == "__main__":
    main()
