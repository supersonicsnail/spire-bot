"""Greedy by default. Positive temperature samples legal moves."""

import torch

from .features import encode_decision
from .model import load_checkpoint


class ImitationWatcherCombatAgent:
    name = "watcher-imitation"

    def __init__(self, checkpoint_path, *, device="cpu", temperature=0.0):
        if temperature < 0:
            raise ValueError("Temperature must be nonnegative")
        self.model, self.metadata = load_checkpoint(checkpoint_path, device)
        self.temperature = temperature
        self.device = device

    def reset(self):
        """The feed-forward policy has no episode state."""

    @torch.inference_mode()
    def select_action(self, env) -> int:
        state, actions, legal = encode_decision(env)
        if len(legal) == 1:
            return int(legal[0])
        logits = self.model(
            torch.from_numpy(state).to(self.device, non_blocking=True),
            torch.from_numpy(actions).to(self.device, non_blocking=True),
        )
        if self.temperature:
            index = torch.multinomial((logits / self.temperature).softmax(-1), 1)
        else:
            index = logits.argmax()
        return int(legal[index.item()])
