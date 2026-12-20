"""Public choice and evaluation fixtures on the development split."""
from collections import Counter

import numpy as np
import sts_env as sts

from spire_bot.agents.base import block
from spire_bot.macro.watcher_macro import WatcherMacroAgent, card_score
from spire_bot.search.combat_search import (
    MEDITATE, SCRY, WatcherCombatSearchAgent, _choice, _forced_score,
)
from spire_bot.search.evaluator import BLOCK_RETURN, SLOTS, WEAK, evaluate


def board():
    obs = np.zeros(sts.OBS_SIZE, dtype=np.float32)
    obs[:2] = 72, 72
    obs[7] = 1
    obs[8] = sts.ROOM_NAMES.index("MONSTER") + 1
    block(obs, "monsters")[0, :10] = 1, 30, 30, 0, 0, 0, 1, 1, 10, 1
    return obs


def cards(obs, names):
    for row, name in zip(block(obs, "choices"), names):
        row[:2] = sts.CHOICE_KINDS.index("CARD"), sts.CARD_NAMES.index(name) + 1


def test_scry_and_meditate_multi_select():
    obs = board()
    first = sts.ACT_CHOOSE
    choices = block(obs, "choices")
    cards(obs, ["Burn", "Strike", "Tantrum", "Wallop"])
    legal = list(range(first, first+4)) + [sts.ACT_CONFIRM]
    for task, order in ((SCRY, [0, 1]), (MEDITATE, [2, 3])):
        obs[26] = task
        choices[:, 3] = 0
        for idx in order:
            assert _choice(obs, legal) == first + idx
            choices[idx, 3] = 1
        assert _choice(obs, legal if task == SCRY else legal[-3:]) == sts.ACT_CONFIRM


def test_status_value_and_lethal():
    obs = board()
    base = evaluate(obs)
    for status in (BLOCK_RETURN, WEAK):
        obs[SLOTS[0]+status] = 2
        assert evaluate(obs) > base
        obs[SLOTS[0]+status] = 0
    obs[0] = 10
    assert evaluate(obs) < -100000
    obs[SLOTS[0]+1] = 12
    assert _forced_score(obs, "Conclude", 0) > 0
    obs[SLOTS[0]+3] = 1
    assert _forced_score(obs, "Conclude", 0) < -100000


def test_weak_hallway_conserves_potions():
    class Hallway:
        def observe(self):
            return obs

        def mask(self):
            mask = np.zeros(sts.N_ACTIONS)
            mask[[sts.ACT_POTION, sts.ACT_END_TURN]] = 1
            return mask

        def clone(self):
            # A deterministic potion with no immediate benefit.
            return Hallway()

        def step(self, action):
            assert action == sts.ACT_POTION

        def is_valid(self, action):
            return action == sts.ACT_END_TURN

        lost = False

    obs = board()
    obs[SLOTS[0]+8] = 0
    for name in ("Strength Potion", "Dexterity Potion", "Power Potion",
                 "Blessing Of The Forge", "Swift Potion", "Duplication Potion"):
        obs[17] = sts.POTION_NAMES.index(name) + 1
        assert WatcherCombatSearchAgent().select_action(Hallway()) == sts.ACT_END_TURN


def test_macro_priorities():
    deck = Counter({"Strike": 4, "Defend": 4, "Eruption": 1, "Vigilance": 1})
    assert card_score("Tantrum", 0, deck) > card_score("Devotion", 0, deck)
    deck.update({"Mental Fortress": 1, "Tantrum": 1, "Vault": 1, "Rushdown": 1})
    assert card_score("Mental Fortress", 0, deck) > 0
    deck["Defend"] += 4
    # Big decks still take staples (no threshold cliff) but reject filler.
    for staple in ("Ragnarok", "Empty Fist", "Cut Through Fate", "Foresight", "Halt",
                   "Empty Mind", "Lesson Learned"):
        assert card_score(staple, 0, deck + Counter({"Strike": 4})) > 0, staple
    for filler in ("Pray", "Worship", "Alpha", "Pressure Points", "Conjure Blade"):
        assert card_score(filler, 0, deck) < 0, filler
    obs = board()
    obs[7] = 0
    obs[6] = sts.SCREEN_NAMES.index("CARD_SELECT")
    first = sts.ACT_CHOOSE
    mask = np.zeros(sts.N_ACTIONS)
    mask[first:first+4] = 1

    class Screen:
        floor = 3

        def observe(self):
            return obs

        def mask(self):
            return mask

    for task in (1, 2, 4, 8):
        obs[26] = task
        cards(obs, ["Defend", "Strike", "Doubt", "Rushdown"])
        assert WatcherMacroAgent().select_action(Screen()) == first+2
        cards(obs, ["Defend", "Strike", "Vault", "Rushdown"])
        assert WatcherMacroAgent().select_action(Screen()) == first+1
    obs[26] = 3
    assert WatcherMacroAgent().select_action(Screen()) == first+2


def test_time_warp_never_steps_twelfth_play():
    from spire_bot.search.combat_search import WARP

    obs = board()
    obs[SLOTS[0]+WARP] = 11
    block(obs, "hand")[0, 0] = sts.CARD_NAMES.index("Strike")+1
    plan = WatcherCombatSearchAgent()._search(object(), memoryview(obs), [0, sts.ACT_END_TURN])
    assert plan[0][1] == 0


def test_draw_boundary_does_not_reward_suicide():
    obs = board()
    obs[0] = 10
    block(obs, "hand")[0, 0] = sts.CARD_NAMES.index("Scrawl")+1
    obs[sts.OBS_LAYOUT["player"][0]+3] = 3

    class Draw:
        lost = False

        def clone(self):
            return self

        def step(self, action):
            assert action == 0

        def observe(self):
            return obs

        def is_valid(self, action):
            return action == sts.ACT_END_TURN

    plan = WatcherCombatSearchAgent()._search(Draw(), memoryview(obs), [0, sts.ACT_END_TURN])
    assert plan[0][1] == sts.ACT_END_TURN


def test_blasphemy_requires_confirmed_kill():
    from spire_bot.search.evaluator import BLASPHEMER

    obs = board()
    block(obs, "hand")[0, 0] = sts.CARD_NAMES.index("Blasphemy")+1

    class Play:
        lost = False

        def __init__(self, result):
            self.result = result

        def clone(self):
            return Play(self.result.copy())

        def step(self, action):
            assert action == 0
            self.result[BLASPHEMER] = 1

        def observe(self):
            return self.result

        def is_valid(self, action):
            return action == sts.ACT_END_TURN

    agent = WatcherCombatSearchAgent(max_depth=1)
    for combat, expected in ((1, sts.ACT_END_TURN), (0, 0)):
        result = obs.copy()
        result[7] = combat
        plan = agent._search(Play(result), memoryview(obs), [0, sts.ACT_END_TURN])
        assert plan[0][1] == expected


def test_shop_removes_curse_without_starters():
    obs = board()
    obs[7] = 0
    obs[6] = sts.SCREEN_NAMES.index("SHOP")
    block(obs, "deck")[0, 0] = sts.CARD_NAMES.index("Pain")+1
    choices = block(obs, "choices")
    choices[0, 0] = sts.CHOICE_KINDS.index("SKIP")
    choices[1, 0] = sts.CHOICE_KINDS.index("CARD_REMOVE")

    class Shop:
        floor = 12

        def observe(self):
            return obs

        def mask(self):
            mask = np.zeros(sts.N_ACTIONS)
            mask[sts.ACT_CHOOSE:sts.ACT_CHOOSE+2] = 1
            return mask

    assert WatcherMacroAgent().select_action(Shop()) == sts.ACT_CHOOSE+1
