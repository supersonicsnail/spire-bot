"""Shared candidate scorer with a broadcast state projection."""

from pathlib import Path

import torch
from torch import nn

from . import FEATURE_VERSION


class WatcherCombatPolicyNet(nn.Module):
    def __init__(self, state_dim, action_dim, hidden_dim=96):
        super().__init__()
        self.config = {"state_dim": state_dim, "action_dim": action_dim, "hidden_dim": hidden_dim}
        self.state = nn.Linear(state_dim, hidden_dim)
        self.action = nn.Linear(action_dim, hidden_dim, bias=False)
        self.score = nn.Sequential(
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.SiLU(),
            nn.Linear(hidden_dim // 2, 1),
        )

    def forward(self, state_vec, action_vecs, action_mask=None):
        paired = self.state(state_vec).unsqueeze(-2) + self.action(action_vecs)
        logits = self.score(paired).squeeze(-1)
        return logits if action_mask is None else logits.masked_fill(~action_mask, -torch.inf)


def save_checkpoint(model, path, metadata):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "version": FEATURE_VERSION,
            "config": model.config,
            "weights": model.state_dict(),
            "metadata": metadata,
        },
        path,
    )


def load_checkpoint(path, device="cpu"):
    data = torch.load(path, map_location="cpu", weights_only=True)
    if data["version"] != FEATURE_VERSION:
        raise ValueError("Incompatible feature version")
    model = WatcherCombatPolicyNet(**data["config"])
    model.load_state_dict(data["weights"])
    return model.to(device).eval(), data["metadata"]
