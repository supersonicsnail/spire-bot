"""Run python -m spire_bot.ml.train data.npz runs/watcher.pt."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, Subset

from .dataset import ImitationDataset, collate_fn
from .model import WatcherCombatPolicyNet, save_checkpoint


def _epoch(model, loader, device, optimizer=None):
    training = optimizer is not None
    model.train(training)
    totals = torch.zeros(2, device=device)
    with torch.set_grad_enabled(training):
        for batch in loader:
            state, actions, mask, labels = (x.to(device) for x in batch)
            logits = model(state, actions, mask)
            loss = torch.nn.functional.cross_entropy(logits, labels)
            if training:
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                optimizer.step()
            totals[0] += loss.detach() * len(labels)
            totals[1] += (logits.argmax(-1) == labels).sum()
    return (totals / len(loader.dataset)).tolist()


def train_imitation_model(
    dataset_path,
    checkpoint_path,
    *,
    epochs=20,
    batch_size=256,
    hidden_dim=96,
    lr=0.003,
    val_fraction=0.2,
    seed=42,
    device=None,
):
    """Save the lowest validation loss model and adjacent JSON learning curves."""
    data = ImitationDataset(dataset_path)
    seeds = np.random.default_rng(seed).permutation(np.unique(data.seeds))
    if len(seeds) < 2 or not 0 < val_fraction < 1 or epochs < 1:
        raise ValueError("Need two distinct seeds, 0 < val_fraction < 1 and positive epochs")
    size = min(len(seeds) - 1, max(1, round(len(seeds) * val_fraction)))
    val = np.isin(data.seeds, seeds[:size])

    def loader(indices, shuffle):
        return DataLoader(
            Subset(data, np.flatnonzero(indices)),
            batch_size=batch_size,
            shuffle=shuffle,
            collate_fn=collate_fn,
        )

    train_loader, val_loader = loader(~val, True), loader(val, False)
    torch.manual_seed(seed)
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    model = WatcherCombatPolicyNet(data.states.size(1), data.actions.size(1), hidden_dim).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, epochs)
    metadata = {
        "train_seeds": seeds[size:].tolist(),
        "val_seeds": seeds[:size].tolist(),
        "seed": seed,
        "device": str(device),
        "epochs": epochs,
        "lr": lr,
        "batch_size": batch_size,
    }
    best = float("inf")
    history = []
    for epoch in range(1, epochs + 1):
        loss, acc = _epoch(model, train_loader, device, optimizer)
        val_loss, val_acc = _epoch(model, val_loader, device)
        row = {
            "epoch": epoch,
            "train_loss": loss,
            "train_accuracy": acc,
            "val_loss": val_loss,
            "val_accuracy": val_acc,
            "lr": schedule.get_last_lr()[0],
        }
        print(json.dumps(row, allow_nan=False), flush=True)
        history.append(row)
        if val_loss < best:
            best = val_loss
            save_checkpoint(model, checkpoint_path, dict(metadata, best_epoch=epoch, metrics=row))
        schedule.step()
    Path(checkpoint_path).with_suffix(".json").write_text(json.dumps(history, indent=2))
    return history


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset_path")
    parser.add_argument("checkpoint_path")
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--hidden-dim", type=int, default=96)
    parser.add_argument("--lr", type=float, default=0.003)
    parser.add_argument("--val-fraction", type=float, default=0.2)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device")
    train_imitation_model(**vars(parser.parse_args()))
