"""Greedy by default. Positive temperature samples legal moves."""

import torch
import sts_env as sts

from spire_bot.search.combat_search import WatcherCombatSearchAgent, _choice

from .features import encode_decision
from .model import load_checkpoint


class ImitationWatcherCombatAgent:
    name = "watcher-imitation"

    def __init__(self, checkpoint_path, *, device="cpu", temperature=0.0, confidence=0.0):
        if temperature < 0:
            raise ValueError("Temperature must be nonnegative")
        self.model, self.metadata = load_checkpoint(checkpoint_path, device)
        self.temperature = temperature
        self.device = device
        self.confidence = confidence
        self.fallback = WatcherCombatSearchAgent(node_budget=40)
        self.reset()

    def reset(self):
        self.fallback.reset()
        self.model_actions = self.search_actions = 0

    @torch.inference_mode()
    def select_action(self, env) -> int:
        if self.fallback.has_plan:
            self.search_actions += 1
            return self.fallback.select_action(env)
        legal = env.mask().nonzero()[0]
        if len(legal) == 1:
            return int(legal[0])
        # Never undo a multi-selection or loop on an optional scry.
        if sts.ACT_END_TURN not in legal:
            return int(_choice(env.observe(), legal.tolist()))
        state, actions, legal = encode_decision(env, legal=legal)
        logits = self.model(
            torch.from_numpy(state).to(self.device, non_blocking=True),
            torch.from_numpy(actions).to(self.device, non_blocking=True),
        )
        if self.temperature:
            index = torch.multinomial((logits / self.temperature).softmax(-1), 1)
        else:
            if self.confidence and logits.softmax(-1).max().item() < self.confidence:
                self.search_actions += 1
                return self.fallback.select_action(env)
            index = logits.argmax()
        self.model_actions += 1
        return int(legal[index.item()])
