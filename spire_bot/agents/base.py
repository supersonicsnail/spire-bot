"""One decision at a time on an active sts_env.Env."""
from typing import Protocol

import sts_env as sts


class BaseAgent(Protocol):
    name: str

    def reset(self) -> None: ...
    def select_action(self, env: sts.Env) -> int: ...


def block(obs, name):
    start, rows, width = sts.OBS_LAYOUT[name]
    return obs[start:start + rows * width].reshape(rows, width)


def in_combat(env):
    return bool(block(env.observe(), "global")[0, 7])


class CompositeAgent:
    def __init__(self, combat_agent: BaseAgent, macro_agent: BaseAgent):
        self.combat_agent = combat_agent
        self.macro_agent = macro_agent
        self.name = f"{combat_agent.name}+{macro_agent.name}"

    def reset(self):
        self.combat_agent.reset()
        self.macro_agent.reset()

    def select_action(self, env):
        agent = self.combat_agent if in_combat(env) else self.macro_agent
        return agent.select_action(env)
