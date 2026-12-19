"""Budgeted best-first search over one turn, using only public observations.

End Turn is scored in place. Cards that force End Turn and the twelfth
Time Warp play are estimated without stepping. A draw, scry or choice ends
the plan: score the public board effects only, never the revealed cards.
Replan once the real player has seen the result. Only deterministic combat
potions are considered. The search is a heuristic, not a lethal proof.
"""
from heapq import heappop, heappush
from time import perf_counter

import sts_env as sts

from .evaluator import PLAYER, SLOTS, WIN, evaluate, incoming_damage

HAND, _, CARD_WIDTH = sts.OBS_LAYOUT["hand"]
DRAW = sts.OBS_LAYOUT["draw"][0]
DISCARD = sts.OBS_LAYOUT["discard"][0]
CHOICE, _, CHOICE_WIDTH = sts.OBS_LAYOUT["choices"]
WARP = sts.MONSTER_BASE + sts.MONSTER_STATUS_NAMES.index("TIME_WARP")
END = sts.ACT_END_TURN
POTIONS = {"Block Potion", "Energy Potion", "Fire Potion", "Explosive Potion",
           "Weak Potion", "Fear Potion", "Ghost In A Jar", "Strength Potion",
           "Dexterity Potion", "Ambrosia", "Essence Of Steel", "Flex Potion",
           "Speed Potion", "Bottled Miracle", "Blood Potion"}
FORCED = {"Conclude", "Meditate", "Vault"}
DRAW_CARDS = {"Wheel Kick", "Cut Through Fate", "Empty Mind", "Sanctity",
              "Scrawl", "Insight", "Inner Peace", "Finesse", "Flash of Steel"}


def _choice(obs, legal):
    # Confirm immediately when possible (including an empty scry selection).
    if sts.ACT_CONFIRM in legal:
        return sts.ACT_CONFIRM
    first = sts.ACT_CHOOSE
    option = sts.CHOICE_KINDS.index("EVENT_OPTION")
    if (first in legal and first + 1 in legal and obs[CHOICE] == option
            and obs[CHOICE + 1] == 3 and obs[CHOICE + CHOICE_WIDTH + 1] == 2):
        return first + 1 if any(obs[i + 8] for i in SLOTS) else first
    for action in legal:
        if first <= action < sts.ACT_CONFIRM and not obs[CHOICE + (action-first)*CHOICE_WIDTH + 3]:
            return action
    return legal[0]


def _plays(obs, legal):
    seen = set()
    for action in legal:
        if action < sts.ACT_POTION:
            h = HAND + CARD_WIDTH * (action // 5)
            key = (obs[h], obs[h + 1], obs[h + 2], action % 5)
            if key in seen:
                continue
            seen.add(key)
            yield action, sts.CARD_NAMES[int(obs[h]) - 1], 0
        elif action < sts.ACT_DISCARD:
            potion = int(obs[17 + (action - sts.ACT_POTION) // 5])
            if potion and sts.POTION_NAMES[potion - 1] in POTIONS:
                yield action, "", 16  # save consumables for meaningful HP savings


class WatcherCombatSearchAgent:
    name = "WatcherCombatSearch"

    def __init__(self, node_budget=128, max_depth=10):
        if node_budget < 1 or max_depth < 1:
            raise ValueError("Search limits must be positive")
        self.node_budget = node_budget
        self.max_depth = max_depth
        self.reset()

    def reset(self):
        self._plan = []
        self.search_stats = {"nodes_expanded": 0, "search_time_ms": 0.0}

    @property
    def has_plan(self):
        return bool(self._plan)

    def select_action(self, env):
        start = perf_counter()
        self.search_stats = {"nodes_expanded": 0, "search_time_ms": 0.0}
        obs = memoryview(env.observe())
        if self._plan:
            expected, action = self._plan.pop()
            if obs.tobytes() == expected and env.is_valid(action):
                return action
            self._plan.clear()
        legal = env.mask().nonzero()[0].tolist()
        if END not in legal:
            return _choice(obs, legal)
        # Use random effects only on the live board, never on a clone.
        for action in legal:
            if sts.ACT_POTION <= action < sts.ACT_DISCARD:
                slot = (action - sts.ACT_POTION) // 5
                potion = sts.POTION_NAMES[int(obs[17 + slot]) - 1]
                if potion == "Fruit Juice" or (obs[PLAYER + 4] == 0 and potion in {
                    "Regen Potion", "Cultist Potion", "Liquid Bronze", "Ancient Potion",
                    "Power Potion", "Attack Potion", "Skill Potion", "Colorless Potion",
                    "Blessing Of The Forge", "Entropic Brew", "Distilled Chaos",
                    "Duplication Potion", "Swift Potion", "Dexterity Potion", "Strength Potion",
                }):
                    return action
        plan = self._search(env, obs, legal)
        self._plan = list(reversed(plan[1:]))
        self.search_stats["search_time_ms"] = (perf_counter() - start) * 1000
        return plan[0][1]

    def _search(self, env, root, legal):
        best = evaluate(root)
        plan = [(None, END)]
        nodes = 0
        # Unique insertion index breaks ties without comparing environments.
        queue = [(0, 0, env, root, legal, (), 0, best)]
        while queue and nodes < self.node_budget:
            _, _, state, obs, actions, path, spent, value = heappop(queue)
            expected = obs.tobytes()
            warp = any(obs[i + WARP] >= 11 for i in SLOTS)
            for action, name, cost in _plays(obs, actions):
                if nodes >= self.node_budget:
                    break
                nodes += 1
                line = path + ((expected, action),)
                if name in FORCED or (warp and name):
                    # Only rough public estimates, never simulate a new turn.
                    bonus = {"Vault": 10 + 4 * incoming_damage(obs),
                             "Meditate": 7, "Conclude": 17}.get(name, 1)
                    if value + bonus > best:
                        best, plan = value + bonus, line
                    continue

                child = state.clone()
                child.record = False
                child.step(action)
                after = memoryview(child.observe())
                if after[7] and after[PLAYER + 4] != root[PLAYER + 4]:
                    continue  # defensive boundary for unknown forced turns
                penalty = spent + cost
                boundary = False
                if after[7]:
                    choices = not child.is_valid(END)
                    # Compare the public sorted pile, including relic draws
                    # and reshuffles. Do not inspect the new hand or grid.
                    boundary = (choices or name in DRAW_CARDS or
                                obs[DRAW:DISCARD] !=
                                after[DRAW:DISCARD])
                score = evaluate(after, lost=child.lost, count_retain=not boundary) - penalty
                if boundary:
                    score += 8 + 8 * after[PLAYER + 3]  # small option value, independent of card identity
                elif after[7] and len(line) < self.max_depth and best < WIN:
                    priority = score + 5 * after[PLAYER + 3]
                    heappush(queue, (-priority, nodes, child, after,
                                     child.mask().nonzero()[0].tolist(),
                                     line, penalty, score))
                if score > best:
                    best, plan = score, line
        self.search_stats["nodes_expanded"] = nodes
        return plan
