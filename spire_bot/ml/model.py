"""Cross-candidate attention policy: legal moves compare against each other.

state  -> embed monster ids, MLP encoder           -> s (one context token)
action -> embed card / potion ids, MLP encoder     -> a_i
fuse   -> a_i + proj(s), residual MLP              -> h_i
mix    -> self-attention over [s, h_1..h_K] with a padding mask
head   -> per-candidate logit (padding is -inf)
"""

from pathlib import Path

import torch
from torch import nn

from . import FEATURE_VERSION
from .layout import N_ACTION_IDS, N_CARD_IDS, N_MONSTER_IDS, N_POTION_IDS, N_STATE_IDS


def _mlp(inp, hidden, out, dropout):
    return nn.Sequential(nn.Linear(inp, hidden), nn.LayerNorm(hidden), nn.SiLU(),
                         nn.Dropout(dropout), nn.Linear(hidden, out))


class WatcherCombatPolicyNet(nn.Module):
    def __init__(self, state_dim, action_dim, hidden_dim=112, heads=4, layers=2, dropout=0.1,
                 card_dim=32, potion_dim=16, monster_dim=16, ffn=2, fuse=False):
        super().__init__()
        self.config = dict(state_dim=state_dim, action_dim=action_dim, hidden_dim=hidden_dim,
                           heads=heads, layers=layers, dropout=dropout, card_dim=card_dim,
                           potion_dim=potion_dim, monster_dim=monster_dim, ffn=ffn, fuse=fuse)
        h = hidden_dim
        self.monster = nn.Embedding(N_MONSTER_IDS, monster_dim, padding_idx=0)
        self.card = nn.Embedding(N_CARD_IDS, card_dim, padding_idx=0)
        self.potion = nn.Embedding(N_POTION_IDS, potion_dim, padding_idx=0)
        state_in = state_dim - N_STATE_IDS + N_STATE_IDS * monster_dim
        action_in = action_dim - N_ACTION_IDS + card_dim + potion_dim
        self.state_enc = nn.Sequential(_mlp(state_in, 2 * h, h, dropout), nn.LayerNorm(h))
        self.action_enc = _mlp(action_in, ffn * h, h, dropout)
        self.state_to_action = nn.Linear(h, h)
        self.fuse = nn.Sequential(nn.LayerNorm(h), _mlp(h, ffn * h, h, dropout)) if fuse else None
        layer = nn.TransformerEncoderLayer(h, heads, ffn * h, dropout, activation="gelu",
                                           batch_first=True, norm_first=True)
        self.mixer = nn.TransformerEncoder(layer, layers, enable_nested_tensor=False)
        self.head = nn.Sequential(nn.LayerNorm(h), nn.Linear(h, h), nn.SiLU(), nn.Linear(h, 1))

    def forward(self, state_vec, action_vecs, action_mask=None):
        """state [B, S] or [S]; actions [B, K, A] or [K, A]; mask [B, K] (True = legal)."""
        single = state_vec.dim() == 1
        if single:
            state_vec, action_vecs = state_vec[None], action_vecs[None]
            if action_mask is not None:
                action_mask = action_mask[None]
        state_vec, action_vecs = state_vec.float(), action_vecs.float()
        ids = state_vec[:, :N_STATE_IDS].long()
        s = torch.cat((self.monster(ids).flatten(1), state_vec[:, N_STATE_IDS:]), -1)
        s = self.state_enc(s)
        card = self.card(action_vecs[..., 0].long())
        potion = self.potion(action_vecs[..., 1].long())
        a = self.action_enc(torch.cat((card, potion, action_vecs[..., N_ACTION_IDS:]), -1))
        x = a + self.state_to_action(s)[:, None]
        if self.fuse is not None:
            x = x + self.fuse(x)
        tokens = torch.cat((s[:, None], x), 1)
        pad = None
        if action_mask is not None:
            keep = torch.cat((torch.ones_like(action_mask[:, :1]), action_mask), 1)
            pad = ~keep
        x = self.mixer(tokens, src_key_padding_mask=pad)[:, 1:]
        logits = self.head(x).squeeze(-1)
        if action_mask is not None:
            logits = logits.masked_fill(~action_mask, -torch.inf)
        return logits[0] if single else logits


def save_checkpoint(model, path, metadata):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "version": FEATURE_VERSION,
            "config": model.config,
            "weights": {k: v.detach().cpu() for k, v in model.state_dict().items()},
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
