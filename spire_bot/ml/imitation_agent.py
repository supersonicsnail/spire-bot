"""Greedy by default. Positive temperature samples legal moves."""

import torch
import sts_env as sts

from spire_bot.search.combat_search import _choice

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
        self.reset()

    def reset(self):
        self.model_actions = self.forced_actions = self.choice_actions = 0

    @torch.inference_mode()
    def select_action(self, env) -> int:
        legal = env.mask().nonzero()[0]
        if len(legal) == 1:
            self.forced_actions += 1
            return int(legal[0])
        # Never undo a multi-selection or loop on an optional scry.
        if sts.ACT_END_TURN not in legal:
            self.choice_actions += 1
            return int(_choice(env.observe(), legal.tolist()))
        state, actions, legal = encode_decision(env, legal=legal)
        logits = self.model(
            torch.from_numpy(state).to(self.device, non_blocking=True),
            torch.from_numpy(actions).to(self.device, non_blocking=True),
        )
        if self.temperature:
            index = torch.multinomial((logits / self.temperature).softmax(-1), 1)
        else:
            index = logits.argmax()
        self.model_actions += 1
        return int(legal[index.item()])
