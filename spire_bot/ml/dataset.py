"""Ragged legal-action datasets with one seed and local label per decision."""

from pathlib import Path

import numpy as np
import torch
from torch.nn.utils.rnn import pad_sequence
from torch.utils.data import Dataset

from . import FEATURE_VERSION


def _check_seeds(seeds):
    if any(10001 <= s <= 10500 for s in seeds):
        raise ValueError("Held-out seeds 10001..10500 are reserved for evaluation")


def collect_imitation_dataset(teacher_agent, macro_agent, seeds, output_path, *, max_steps=5000, require_complete=False):
    """Run A0 through Act 3. max_steps caps each run. Return decision count."""
    import sts_env

    from .features import encode_decision

    seeds = [int(s) for s in seeds]
    _check_seeds(seeds)
    states, candidates, labels, run_ids, offsets = [], [], [], [], [0]
    env = sts_env.Env()
    for seed in seeds:
        env.reset(seed, 0, final_act=False, character="WATCHER")
        for agent in (teacher_agent, macro_agent):
            if hasattr(agent, "reset"):
                agent.reset()
        while not env.done and env.steps < max_steps:
            obs = env.observe()
            combat = bool(obs[7])
            legal = np.flatnonzero(env.mask())
            action = (teacher_agent if combat else macro_agent).select_action(env)
            index = np.searchsorted(legal, action)
            if index == len(legal) or legal[index] != action:
                raise ValueError(f"Illegal action {action} at seed {seed}, step {env.steps}")
            if combat and len(legal) > 1:
                state, rows, _ = encode_decision(env, obs, legal)
                states.append(state)
                candidates.append(rows)
                offsets.append(offsets[-1] + len(rows))
                labels.append(index)
                run_ids.append(seed)
            env.step(int(action))
        if require_complete and not env.done:
            raise RuntimeError(f"Unfinished trajectory at seed {seed}")
    if not states:
        raise ValueError("No combat decisions collected")
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("wb") as stream:
        np.savez_compressed(
            stream,
            version=FEATURE_VERSION,
            states=np.stack(states),
            actions=np.concatenate(candidates),
            offsets=offsets,
            labels=np.asarray(labels, dtype=np.uint8),
            seeds=np.asarray(run_ids, dtype=np.uint64),
        )
    return len(labels)


class ImitationDataset(Dataset):
    def __init__(self, path):
        with np.load(path, allow_pickle=False) as data:
            if int(data["version"]) != FEATURE_VERSION:
                raise ValueError("Incompatible feature version")
            self.seeds = data["seeds"]
            _check_seeds(np.unique(self.seeds))
            self.states = torch.from_numpy(data["states"])
            self.actions = torch.from_numpy(data["actions"])
            self.offsets = data["offsets"]
            self.labels = data["labels"]

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, i):
        start, stop = self.offsets[i], self.offsets[i + 1]
        return self.states[i], self.actions[start:stop], int(self.labels[i])


def collate_fn(batch):
    states, actions, labels = zip(*batch)
    padded = pad_sequence(actions, batch_first=True)
    mask = torch.arange(padded.size(1)) < torch.tensor(list(map(len, actions)))[:, None]
    return torch.stack(states), padded, mask, torch.tensor(labels)
