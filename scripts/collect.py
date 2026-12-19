"""Collect non-forced decisions on tuning seeds in independent processes."""
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np

from spire_bot.agents.full_run import SearchFullRunAgent
from spire_bot.ml.dataset import collect_imitation_dataset


def shard(i):
    agent = SearchFullRunAgent()
    path = Path(f"runs/part{i}.npz")
    count = collect_imitation_dataset(agent.combat_agent, agent.macro_agent,
                                      range(1 + i*20, 21 + i*20), path, require_complete=True)
    print(path, count, flush=True)
    return path


if __name__ == "__main__":
    with ProcessPoolExecutor(5) as pool:
        paths = list(pool.map(shard, range(30)))
    combined = {}
    offsets = [0]
    for path in paths:
        with np.load(path) as part:
            for key in ("states", "actions", "labels", "seeds"):
                combined.setdefault(key, []).append(part[key])
            offsets.extend(part["offsets"][1:] + offsets[-1])
            version = part["version"]
    np.savez_compressed("runs/watcher.npz", version=version, offsets=offsets,
                        **{k: np.concatenate(v) for k, v in combined.items()})
    print(len(offsets)-1, "decisions")
