"""Pure imitation: the network picks every non-forced End-Turn-legal combat move.

No search fallback: this agent never builds a search, never clones or steps
the simulator and reads only `env.observe()` and `env.mask()`. Selection
screens (End Turn not legal) use the fixed public `_choice` handler.
Greedy by default; a positive temperature samples legal moves.
"""

from pathlib import Path
from time import perf_counter

import numpy as np
import sts_env as sts
import torch

from spire_bot.search.combat_search import _choice

from .features import ACTION_DIM, STATE_DIM, encode_obs
from .model import load_checkpoint

_FROZEN = {}  # (checkpoint path, mtime) -> frozen TorchScript module, shared per process


class ImitationWatcherCombatAgent:
    name = "watcher-imitation"

    def __init__(self, checkpoint_path, *, device="cpu", temperature=0.0, script=True):
        if temperature < 0:
            raise ValueError("Temperature must be nonnegative")
        self.model, self.metadata = load_checkpoint(checkpoint_path, device)
        self.temperature = temperature
        self.device = device
        self.script = script and device == "cpu"
        key = (str(Path(checkpoint_path).resolve()), Path(checkpoint_path).stat().st_mtime_ns)
        if self.script and key not in _FROZEN:
            _FROZEN[key] = self._compile()
        self._forward = _FROZEN[key] if self.script else self.model
        self.reset()

    def reset(self):
        self.model_actions = self.forced_actions = self.choice_actions = 0
        self.model_seconds = 0.

    def _compile(self):
        """Freeze a traced copy for fast single-decision CPU inference."""
        example = (torch.zeros(STATE_DIM), torch.zeros(3, ACTION_DIM))
        with torch.inference_mode():
            traced = torch.jit.trace(self.model, example, check_trace=False)
            return torch.jit.optimize_for_inference(torch.jit.freeze(traced))

    def refresh(self):
        """Re-trace after editing `self.model` weights in place."""
        self._forward = self._compile() if self.script else self.model

    @torch.inference_mode()
    def scores(self, obs, legal):
        state, actions, legal = encode_obs(obs, np.asarray(legal))
        state = torch.from_numpy(state).to(self.device)
        actions = torch.from_numpy(actions).to(self.device)
        return self._forward(state, actions), legal

    def select_action(self, env) -> int:
        legal = env.mask().nonzero()[0]
        if len(legal) == 1:
            self.forced_actions += 1
            return int(legal[0])
        obs = env.observe()
        # Never undo a multi-selection or loop on an optional scry.
        if sts.ACT_END_TURN not in legal:
            self.choice_actions += 1
            return int(_choice(obs, legal.tolist()))
        start = perf_counter()
        logits, legal = self.scores(obs, legal)
        if self.temperature:
            index = int(torch.multinomial((logits / self.temperature).softmax(-1), 1))
        else:
            index = int(logits.argmax())
        self.model_seconds += perf_counter() - start
        self.model_actions += 1
        return int(legal[index])
