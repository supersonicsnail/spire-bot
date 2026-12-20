"""Stage 2b boss levers on public fixtures (development split only)."""
from collections import Counter

import numpy as np
import sts_env as sts

from spire_bot.agents.base import block
from spire_bot.macro.watcher_macro import RELICS, WatcherMacroAgent, card_score
from spire_bot.search.combat_search import (
    WARP, WatcherCombatSearchAgent, _boundary_score, _curiosity_cost, _forced_score,
)
from spire_bot.search.evaluator import (
    CLASS, CURIOSITY, PLAYER, SLOTS, TIME_WARP, WRATH, evaluate, wrath_risk,
)

DRAW, DISCARD, HAND = (sts.OBS_LAYOUT[k][0] for k in ("draw", "discard", "hand"))
BOSS = sts.ROOM_NAMES.index("BOSS") + 1


def monster(name):
    return sts.MONSTER_NAMES.index(name) + 1


def card(name):
    return sts.CARD_NAMES.index(name) + 1


def boss_board(*monsters):
    """A boss fight board: (name, hp, max hp, intent damage, hits) per slot."""
    obs = np.zeros(sts.OBS_SIZE, dtype=np.float32)
    obs[:2] = 70, 80
    obs[7] = 1
    obs[8] = BOSS
    obs[PLAYER + 3] = 3
    for slot, (name, hp, top, damage, hits) in zip(SLOTS, monsters):
        obs[slot:slot + 10] = monster(name), hp, top, 0, 0, 0, 1, 1 if damage else 5, damage, hits
    return obs


def pile(obs, start, names):
    for j, name in enumerate(names):
        obs[start + 2 * j] = card(name)


def hand(obs, names):
    for h, name in enumerate(names):
        obs[HAND + 6 * h:HAND + 6 * h + 3] = card(name), 0, sts.CARD_FACTS[0, card(name) - 1, 1]
    obs[PLAYER + 5] = len(names)


def test_donu_damage_beats_deca_damage():
    obs = boss_board(("DECA", 250, 250, 10, 2), ("DONU", 250, 250, 0, 0))
    deca, donu = obs.copy(), obs.copy()
    deca[SLOTS[0] + 1] -= 20
    donu[SLOTS[1] + 1] -= 20
    assert evaluate(donu) > evaluate(deca) > evaluate(obs)


def test_curiosity_charges_extra_powers_in_phase_one_only():
    obs = boss_board(("AWAKENED_ONE", 300, 300, 20, 1))
    obs[SLOTS[0] + CURIOSITY] = 1
    hand(obs, ["Foresight", "Mental Fortress", "Rushdown", "Eruption"])
    assert _curiosity_cost(obs, 0, "Foresight") > 0
    assert _curiosity_cost(obs, 5, "Mental Fortress") == 0  # first copy
    assert _curiosity_cost(obs, 10, "Rushdown") == 0
    assert _curiosity_cost(obs, 15, "Eruption") == 0  # not a power
    obs[CLASS + 62] = 4  # Mental Fortress already in play
    assert _curiosity_cost(obs, 5, "Mental Fortress") > 0
    obs[SLOTS[0] + CURIOSITY] = 0  # reborn: powers are free again
    assert _curiosity_cost(obs, 0, "Foresight") == 0
    # Curiosity Strength survives the rebirth and costs more than plain Strength.
    weak = boss_board(("AWAKENED_ONE", 300, 300, 20, 1))
    strong = weak.copy()
    strong[SLOTS[0] + CURIOSITY] = 1
    for obs in (weak, strong):
        obs[SLOTS[0] + sts.MONSTER_BASE + sts.MONSTER_STATUS_NAMES.index("STRENGTH")] = 2
    assert evaluate(strong) < evaluate(weak)


def test_time_warp_clock():
    obs = boss_board(("TIME_EATER", 456, 456, 26, 1))
    costs = []
    for w in (6, 8, 9, 10, 11):
        obs[SLOTS[0] + TIME_WARP] = w
        costs.append(evaluate(obs))
    assert costs == sorted(costs, reverse=True) and costs[0] > costs[-1] + 40
    # The twelfth card in Wrath ends the turn in Wrath: never.
    obs[SLOTS[0] + WARP] = 11
    hand(obs, ["Strike", "Vigilance"])
    calm = _forced_score(obs, "Strike", 0)
    obs[CLASS + 1] = WRATH
    assert _forced_score(obs, "Strike", 0) < calm - 100
    assert _forced_score(obs, "Vigilance", 5) > _forced_score(obs, "Strike", 0) + 100


def test_flurry_and_duplicate_filler_past_act_one():
    deck = Counter({"Strike": 4, "Defend": 4, "Flurry of Blows": 1, "Consecrate": 1})
    for name in ("Flurry of Blows", "Consecrate"):
        assert card_score(name, 0, deck, act=2) < 0
    assert card_score("Flurry of Blows", 0, Counter({"Strike": 4}), act=1) > \
        card_score("Flurry of Blows", 0, Counter({"Strike": 4}), act=2)


def test_boss_relic_order():
    assert RELICS["Runic Pyramid"] > max(RELICS["Sozu"], RELICS["Fusion Hammer"])
    assert RELICS["Coffee Dripper"] > RELICS["Sozu"] and RELICS["Pandoras Box"] > RELICS["Sozu"]


def test_hyper_beam_turn_before_is_never_a_wrath_end():
    obs = boss_board(("BRONZE_AUTOMATON", 200, 300, 0, 0))
    obs[CLASS + 1] = WRATH
    pile(obs, DRAW, ["Vigilance", "Strike", "Strike", "Defend", "Defend", "Strike"])
    obs[PLAYER + 4] = 3
    safe = evaluate(obs)
    obs[PLAYER + 4] = 4  # Hyper Beam lands on turn 5
    assert evaluate(obs) < safe - 60


def test_champ_split_costs_unless_it_dies():
    obs = boss_board(("THE_CHAMP", 220, 420, 18, 1))
    below = obs.copy()
    below[SLOTS[0] + 1] = 205
    assert evaluate(obs) - evaluate(below) > 10  # 15 damage is not worth Anger
    dead = obs.copy()
    dead[SLOTS[0] + 1], dead[SLOTS[0] + 4] = 0, 1
    assert evaluate(dead) > evaluate(obs)


def test_fear_no_evil_is_no_exit_against_the_collector_alone():
    obs = boss_board(("THE_COLLECTOR", 200, 282, 0, 0))
    obs[CLASS + 1] = WRATH
    pile(obs, DRAW, ["Fear No Evil", "Strike", "Strike", "Defend", "Defend", "Strike"])
    assert wrath_risk(obs) == 1
    obs[SLOTS[1]:SLOTS[1] + 10] = monster("TORCH_HEAD"), 38, 38, 0, 0, 0, 1, 1, 7, 1
    assert wrath_risk(obs) < 1


def test_shop_removal_comes_first_with_many_starters():
    obs = boss_board()
    obs[7] = 0
    obs[2] = 120
    obs[6] = sts.SCREEN_NAMES.index("SHOP")
    deck = block(obs, "deck")
    for j, name in enumerate(["Strike"] * 4 + ["Defend"] * 4):
        deck[j, 0] = card(name)
    choices = block(obs, "choices")
    choices[0, :4] = sts.CHOICE_KINDS.index("CARD"), card("Wallop"), 0, 75
    choices[1, :4] = sts.CHOICE_KINDS.index("POTION"), sts.POTION_NAMES.index("Fire Potion") + 1, 0, 50
    choices[2, :4] = sts.CHOICE_KINDS.index("CARD_REMOVE"), 0, 0, 75

    class Shop:
        floor = 20

        def observe(self):
            return obs

        def mask(self):
            mask = np.zeros(sts.N_ACTIONS)
            mask[sts.ACT_CHOOSE:sts.ACT_CHOOSE + 3] = 1
            return mask

    assert WatcherMacroAgent().select_action(Shop()) == sts.ACT_CHOOSE + 2


def test_boundary_reads_only_public_pre_draw_facts():
    """Scores after a draw must not depend on the drawn cards or new pile order."""
    obs = boss_board(("DONU", 250, 250, 12, 2))
    obs[PLAYER + 3] = 4
    obs[CLASS + 1] = 1  # Calm
    obs[CLASS + 63] = 2  # Rushdown
    hand(obs, ["Eruption", "Tantrum", "Talk to the Hand"])
    pile(obs, DRAW, ["Vigilance", "Strike", "Defend", "Inner Peace", "Strike", "Defend"])
    obs[PLAYER + 6] = 6
    after = obs.copy()
    after[CLASS + 1] = WRATH
    after[SLOTS[0] + 8] *= 2
    after[PLAYER + 6] = 4
    scores = set()
    for drawn in (["Vigilance", "Inner Peace"], ["Strike", "Defend"]):
        seen = after.copy()
        hand(seen, ["Tantrum", "Talk to the Hand"] + drawn)
        pile(seen, DRAW, [c for c in ["Vigilance", "Strike", "Defend", "Inner Peace", "Strike", "Defend"]
                          if c not in drawn][:4])
        scores.add(_boundary_score(obs, seen, "Eruption", 0, 2, False, 0))
    assert len(scores) == 1
    # Public pile odds: a draw pile full of exits beats one with none.
    none = obs.copy()
    pile(none, DRAW, ["Strike", "Defend", "Strike", "Defend", "Strike", "Defend"])
    assert _boundary_score(obs, after, "Eruption", 0, 2, False, 0) > \
        _boundary_score(none, after, "Eruption", 0, 2, False, 0)


def test_tantrum_without_draw_keeps_searching():
    """Tantrum shuffles itself into the draw pile; with no draw the plan continues."""
    env = sts.Env()
    env.reset(3, 0, False, "watcher", [card("Tantrum") - 1] * 10)
    for _ in range(40):
        if env.observe()[7]:
            break
        assert env.step(int(env.mask().nonzero()[0][0]))
    paths = []

    class Guard:
        def __init__(self, env, path=()):
            self.env = env
            self.path = path

        def __getattr__(self, attr):
            return getattr(self.env, attr)

        def clone(self):
            return Guard(self.env.clone(), self.path)

        def step(self, action):
            obs = self.env.observe()
            name = sts.CARD_NAMES[int(obs[HAND + 6 * (action // 5)]) - 1] if action < 50 else "potion"
            self.path = self.path + (name,)
            paths.append(self.path)
            return self.env.step(action)

    obs = env.observe()
    assert any(obs[HAND + 6 * h] == card("Tantrum") for h in range(int(obs[PLAYER + 5])))
    assert not obs[CLASS + 63]  # no Rushdown: Tantrum draws nothing
    assert env.is_valid(WatcherCombatSearchAgent().select_action(Guard(env)))
    assert any(len(p) >= 2 and p[0] == "Tantrum" for p in paths)
