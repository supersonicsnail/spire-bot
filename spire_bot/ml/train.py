"""Train the cross-candidate policy on teacher (and DAgger) decisions.

    python -m spire_bot.ml.train runs/base.npz [runs/dagger1.npz ...] \
        --checkpoint artifacts/watcher_imitation_best.pt --device cuda

The ragged dataset lives on the training device in float16. Batches group
decisions of similar candidate count to limit padding. Identical candidate
rows (two copies of one card) are one choice: the loss is the cross-entropy
of the label's equivalence class. Validation holds out whole seeds.
"""

import argparse
import json
import math
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
import torch.nn.functional as F

from .dataset import ImitationDataset
from .layout import END_TURN_COL, STATE_ROOM_COLS
from .model import WatcherCombatPolicyNet, save_checkpoint


class _Device:
    """Ragged decisions on one device: gather a padded batch by index."""

    def __init__(self, data, device, max_gpu_bytes=2.4e9):
        self.device = device
        self.states = data.states.to(device)
        size = data.actions.numel() * data.actions.element_size()
        # Very large datasets keep candidate rows in host memory and gather each batch there.
        self.host_actions = device.type == "cuda" and size > max_gpu_bytes
        self.actions = data.actions if self.host_actions else data.actions.to(device)
        self.offsets = torch.from_numpy(data.offsets).to(device)
        self.counts = torch.from_numpy(np.diff(data.offsets)).to(device)
        self.labels = torch.from_numpy(data.labels.astype(np.int64)).to(device)
        self.source = torch.from_numpy(data.source.astype(np.int64)).to(device)
        self.np_counts = np.diff(data.offsets)

    def batches(self, index, batch_size, shuffle, rng):
        idx = np.array(index)
        if shuffle:
            rng.shuffle(idx)
        # Sort within chunks of 32 batches by candidate count, then shuffle batch order.
        chunk = batch_size * 32
        out = []
        for start in range(0, len(idx), chunk):
            part = idx[start:start + chunk]
            part = part[np.argsort(self.np_counts[part], kind="stable")]
            out.extend(part[i:i + batch_size] for i in range(0, len(part), batch_size))
        if shuffle:
            rng.shuffle(out)
        return out

    def gather(self, ids):
        ids = torch.from_numpy(ids).to(self.device)
        counts = self.counts[ids]
        k = int(counts.max())
        ar = torch.arange(k, device=self.device)
        mask = ar[None] < counts[:, None]
        rows = torch.where(mask, self.offsets[ids][:, None] + ar[None], self.offsets[ids][:, None])
        if self.host_actions:
            actions = self.actions[rows.cpu()].to(self.device, non_blocking=True)
        else:
            actions = self.actions[rows]
        labels = self.labels[ids]
        chosen = actions[torch.arange(len(ids), device=self.device), labels]
        positive = (actions == chosen[:, None]).all(-1) & mask
        return self.states[ids], actions, mask, labels, positive, self.source[ids]


def _loss(logits, mask, positive, weight=None):
    log_all = torch.logsumexp(logits, -1)
    log_pos = torch.logsumexp(logits.masked_fill(~positive, -torch.inf), -1)
    nll = log_all - log_pos
    loss = nll.mean() if weight is None else (nll * weight).sum() / weight.sum()
    pred = logits.argmax(-1)
    correct = positive.gather(1, pred[:, None]).squeeze(1)
    return loss, correct


def _epoch(model, store, batches, optimizer=None, scaler=None, schedule=None, end_turn_col=None,
           hard_weight=1.0):
    training = optimizer is not None
    model.train(training)
    device = store.device
    total = torch.zeros(5, device=device)  # loss, correct, n, end-turn correct, end-turn n
    extra = torch.zeros(2, device=device)  # DAgger correct, DAgger n
    amp = scaler is not None
    with torch.set_grad_enabled(training):
        for ids in batches:
            state, actions, mask, labels, positive, source = store.gather(ids)
            with torch.autocast("cuda", dtype=torch.float16, enabled=amp):
                logits = model(state, actions, mask)
            weight = None
            if training and hard_weight != 1.0:
                hard = state[:, STATE_ROOM_COLS[1]].float() + state[:, STATE_ROOM_COLS[2]].float()
                weight = 1 + (hard_weight - 1) * hard
            loss, correct = _loss(logits.float(), mask, positive, weight)
            if training:
                optimizer.zero_grad(set_to_none=True)
                if amp:
                    scaler.scale(loss).backward()
                    scaler.unscale_(optimizer)
                    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                    scaler.step(optimizer)
                    scaler.update()
                else:
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                    optimizer.step()
                schedule.step()
            n = len(ids)
            end = actions[torch.arange(n, device=device), labels, end_turn_col] > 0
            total[0] += loss.detach() * n
            total[1] += correct.sum()
            total[2] += n
            total[3] += (correct & end).sum()
            total[4] += end.sum()
            dag = source > 0
            extra[0] += (correct & dag).sum()
            extra[1] += dag.sum()
    t = total.tolist()
    e = extra.tolist()
    return dict(loss=t[0] / t[2], accuracy=t[1] / t[2], end_turn_recall=t[3] / max(1, t[4]),
                dagger_accuracy=e[0] / e[1] if e[1] else None)


def train_imitation_model(
    dataset_path,
    checkpoint_path,
    *,
    epochs=20,
    batch_size=512,
    hidden_dim=112,
    layers=2,
    heads=4,
    dropout=0.1,
    lr=1e-3,
    weight_decay=0.01,
    val_fraction=0.1,
    seed=42,
    device=None,
    history_path=None,
    allow_dev=False,
    amp=None,
    warmup=0.03,
    hard_weight=1.0,
):
    """Save the lowest validation loss model and the per-epoch learning curves."""
    data = ImitationDataset(dataset_path, allow_dev=allow_dev)
    seeds = np.random.default_rng(seed).permutation(np.unique(data.seeds))
    if len(seeds) < 2 or not 0 < val_fraction < 1 or epochs < 1:
        raise ValueError("Need two distinct seeds, 0 < val_fraction < 1 and positive epochs")
    size = min(len(seeds) - 1, max(1, round(len(seeds) * val_fraction)))
    val = np.isin(data.seeds, seeds[:size])
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
    amp = (device.type == "cuda") if amp is None else amp
    store = _Device(data, device)
    train_index, val_index = np.flatnonzero(~val), np.flatnonzero(val)
    end_col = END_TURN_COL
    model = WatcherCombatPolicyNet(data.states.size(1), data.actions.size(1), hidden_dim, heads=heads,
                                   layers=layers, dropout=dropout).to(device)
    decay = [p for p in model.parameters() if p.dim() > 1]
    no_decay = [p for p in model.parameters() if p.dim() <= 1]
    optimizer = torch.optim.AdamW([{"params": decay, "weight_decay": weight_decay},
                                   {"params": no_decay, "weight_decay": 0.}], lr=lr)
    steps = epochs * math.ceil(len(train_index) / batch_size) + 32
    warm = max(1, int(warmup * steps))
    schedule = torch.optim.lr_scheduler.LambdaLR(
        optimizer, lambda s: min(1., (s + 1) / warm) * .5 * (1 + math.cos(math.pi * min(1., s / steps))))
    scaler = torch.amp.GradScaler("cuda") if amp else None
    metadata = {
        "train_seeds": sorted(int(s) for s in seeds[size:]),
        "val_seeds": sorted(int(s) for s in seeds[:size]),
        "seed": seed,
        "device": str(device.type),
        "epochs": epochs,
        "lr": lr,
        "batch_size": batch_size,
        "hard_weight": hard_weight,
        "decisions": len(data),
        "dagger_decisions": int((data.source > 0).sum()),
        "params": sum(p.numel() for p in model.parameters()),
        "datasets": [str(p) for p in ([dataset_path] if isinstance(dataset_path, (str, Path))
                                      else dataset_path)],
    }
    print(json.dumps({k: v for k, v in metadata.items() if not k.endswith("seeds")}), flush=True)
    best = float("inf")
    history = []
    for epoch in range(1, epochs + 1):
        start = perf_counter()
        tr = _epoch(model, store, store.batches(train_index, batch_size, True, rng), optimizer,
                    scaler, schedule, end_col, hard_weight)
        with torch.no_grad():
            va = _epoch(model, store, store.batches(val_index, 2048, False, rng), end_turn_col=end_col)
        row = {
            "epoch": epoch,
            "train_loss": tr["loss"],
            "train_accuracy": tr["accuracy"],
            "val_loss": va["loss"],
            "val_accuracy": va["accuracy"],
            "val_end_turn_recall": va["end_turn_recall"],
            "val_dagger_accuracy": va["dagger_accuracy"],
            "lr": schedule.get_last_lr()[0],
            "seconds": perf_counter() - start,
        }
        print(json.dumps(row, allow_nan=False), flush=True)
        history.append(row)
        if va["loss"] < best:
            best = va["loss"]
            save_checkpoint(model, checkpoint_path, dict(metadata, best_epoch=epoch, metrics=row))
    text = json.dumps(history, indent=2)
    Path(checkpoint_path).with_suffix(".json").write_text(text)
    if history_path:
        Path(history_path).parent.mkdir(parents=True, exist_ok=True)
        Path(history_path).write_text(text + "\n")
    return history


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("dataset_path", nargs="+")
    parser.add_argument("--checkpoint", dest="checkpoint_path", required=True)
    parser.add_argument("--history", dest="history_path")
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--batch-size", type=int, default=512)
    parser.add_argument("--hidden-dim", type=int, default=112)
    parser.add_argument("--layers", type=int, default=2)
    parser.add_argument("--heads", type=int, default=4)
    parser.add_argument("--dropout", type=float, default=0.1)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--weight-decay", type=float, default=0.01)
    parser.add_argument("--val-fraction", type=float, default=0.1)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device")
    parser.add_argument("--no-amp", dest="amp", action="store_false", default=None)
    parser.add_argument("--hard-weight", type=float, default=1.0,
                        help="Loss weight of elite and boss decisions relative to hallway ones")
    train_imitation_model(**vars(parser.parse_args()))
