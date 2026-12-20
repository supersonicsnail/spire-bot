"""Ragged legal-action datasets with one seed and local label per decision.

Only decisions where End Turn is legal are recorded: that is where the policy
network acts (selection screens use the fixed `_choice` handler). Seeds
10001..10500 are the frozen held-out benchmark and are refused everywhere;
training seeds must stay below 10000, and development seeds 1..100 are
refused unless explicitly allowed so they remain a clean validation gauge.
"""

from pathlib import Path

import numpy as np
import torch
from torch.nn.utils.rnn import pad_sequence
from torch.utils.data import Dataset

from . import FEATURE_VERSION

HELD_OUT = range(10001, 10501)
DEV = range(1, 101)


def _check_seeds(seeds, *, allow_dev=True):
    seeds = [int(s) for s in seeds]
    if any(s in HELD_OUT for s in seeds):
        raise ValueError("Held-out seeds 10001..10500 are reserved for evaluation")
    if any(s >= 10000 or s < 1 for s in seeds):
        raise ValueError("Training seeds must lie in 1..9999")
    if not allow_dev and any(s in DEV for s in seeds):
        raise ValueError("Dev seeds 1..100 are reserved for validation; pass allow_dev=True")
    return seeds


def collect_imitation_dataset(teacher_agent, macro_agent, seeds, output_path, *, max_steps=5000,
                              require_complete=False, student_agent=None, beta=0.0, source=0,
                              allow_dev=False, rng_seed=0):
    """Play A0 runs through Act 3 and record the teacher's combat labels.

    Without `student_agent` the teacher plays (behaviour cloning). With it, the
    student's moves are executed and the teacher only labels the visited states
    (DAgger); `beta` is the chance of executing the teacher's move instead.
    max_steps caps each run. Return the decision count.
    """
    import sts_env

    from .features import encode_decision

    seeds = _check_seeds(seeds, allow_dev=allow_dev)
    rng = np.random.default_rng(rng_seed)
    states, candidates, labels, run_ids, offsets, agree = [], [], [], [], [0], []
    env = sts_env.Env()
    for seed in seeds:
        env.reset(seed, 0, final_act=False, character="WATCHER")
        for agent in (teacher_agent, macro_agent, student_agent):
            if agent is not None and hasattr(agent, "reset"):
                agent.reset()
        while not env.done and env.steps < max_steps:
            obs = env.observe()
            combat = bool(obs[7])
            legal = np.flatnonzero(env.mask())
            if not combat:
                action = macro_agent.select_action(env)
            elif len(legal) > 1 and sts_env.ACT_END_TURN in legal:
                label_action = teacher_agent.select_action(env)
                index = np.searchsorted(legal, label_action)
                if index == len(legal) or legal[index] != label_action:
                    raise ValueError(f"Illegal action {label_action} at seed {seed}, step {env.steps}")
                state, rows, _ = encode_decision(env, obs, legal)
                states.append(state.astype(np.float16))
                candidates.append(rows.astype(np.float16))
                offsets.append(offsets[-1] + len(rows))
                labels.append(index)
                run_ids.append(seed)
                action = label_action
                if student_agent is not None and rng.random() >= beta:
                    action = student_agent.select_action(env)
                agree.append(action == label_action)
            else:
                action = (student_agent or teacher_agent).select_action(env)
            if not env.step(int(action)):
                raise ValueError(f"Illegal action {action} at seed {seed}, step {env.steps}")
        if require_complete and not env.done:
            raise RuntimeError(f"Unfinished trajectory at seed {seed}")
    if not states:
        raise ValueError("No combat decisions collected")
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("wb") as stream:
        np.savez(
            stream,
            version=FEATURE_VERSION,
            states=np.stack(states),
            actions=np.concatenate(candidates),
            offsets=np.asarray(offsets, dtype=np.int64),
            labels=np.asarray(labels, dtype=np.uint8),
            seeds=np.asarray(run_ids, dtype=np.int32),
            source=np.full(len(labels), source, dtype=np.uint8),
            agree=np.asarray(agree, dtype=bool),
        )
    return len(labels)


def merge_datasets(paths, output_path):
    """Concatenate NPZ shards (offsets are re-based)."""
    parts = {k: [] for k in ("states", "actions", "labels", "seeds", "source", "agree")}
    offsets = [np.zeros(1, np.int64)]
    for path in paths:
        with np.load(path, allow_pickle=False) as part:
            if int(part["version"]) != FEATURE_VERSION:
                raise ValueError(f"Incompatible feature version in {path}")
            for key in parts:
                parts[key].append(part[key])
            offsets.append(part["offsets"][1:] + offsets[-1][-1])
    with Path(output_path).open("wb") as stream:
        np.savez(stream, version=FEATURE_VERSION, offsets=np.concatenate(offsets),
                 **{k: np.concatenate(v) for k, v in parts.items()})
    return sum(len(v) for v in parts["labels"])


class ImitationDataset(Dataset):
    """One or more NPZ files, concatenated. Float16 storage, float32 items."""

    def __init__(self, paths, *, allow_dev=False):
        paths = [paths] if isinstance(paths, (str, Path)) else list(paths)
        states, actions, labels, seeds, source, offsets = [], [], [], [], [], [np.zeros(1, np.int64)]
        for path in paths:
            with np.load(path, allow_pickle=False) as data:
                if int(data["version"]) != FEATURE_VERSION:
                    raise ValueError("Incompatible feature version")
                states.append(data["states"])
                actions.append(data["actions"])
                labels.append(data["labels"])
                seeds.append(data["seeds"].astype(np.int64))
                source.append(data["source"] if "source" in data else np.zeros(len(data["labels"]), np.uint8))
                offsets.append(data["offsets"][1:].astype(np.int64) + offsets[-1][-1])
        self.seeds = np.concatenate(seeds)
        _check_seeds(np.unique(self.seeds), allow_dev=allow_dev)
        self.states = torch.from_numpy(np.concatenate(states))
        self.actions = torch.from_numpy(np.concatenate(actions))
        self.offsets = np.concatenate(offsets)
        self.labels = np.concatenate(labels)
        self.source = np.concatenate(source)

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, i):
        start, stop = self.offsets[i], self.offsets[i + 1]
        return self.states[i].float(), self.actions[start:stop].float(), int(self.labels[i])


def collate_fn(batch):
    states, actions, labels = zip(*batch)
    padded = pad_sequence(actions, batch_first=True)
    mask = torch.arange(padded.size(1)) < torch.tensor(list(map(len, actions)))[:, None]
    return torch.stack(states), padded, mask, torch.tensor(labels)
