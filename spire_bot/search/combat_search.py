"""Budgeted best-first search over one turn, using only public observations.

End Turn is scored in place. Cards that force End Turn and the twelfth
Time Warp play are estimated without stepping. A draw, scry or choice ends
the plan: score the public board effects only, never the revealed cards.
Replan once the real player has seen the result. Random potions use public
estimates only.
"""
from heapq import heappop, heappush
import json
import os
from time import perf_counter

import sts_env as sts

from spire_bot.macro.watcher_macro import CARDS
from .evaluator import (BLASPHEMER, BLOCK_RETURN, CLASS, EXITS, HEAVY, MONSTER_STRENGTH,
                        PLAYER, PRIORITY, SLOTS, TIME_EATER, VULNERABLE, WIN, evaluate, fear_exits,
                        incoming_damage, intent, phase_one, status, _exits, _miss, _shown)

HAND, _, CARD_WIDTH = sts.OBS_LAYOUT["hand"]
RELICS = sts.OBS_LAYOUT["relics"][0]
MAP = sts.OBS_LAYOUT["map"][0]
EXHAUST = sts.OBS_LAYOUT["exhaust"][0]
DISCARD = sts.OBS_LAYOUT["discard"][0]
DRAW = sts.OBS_LAYOUT["draw"][0]
CHOICE, _, CHOICE_WIDTH = sts.OBS_LAYOUT["choices"]
WRITHING_MASS = sts.MONSTER_NAMES.index("WRITHING_MASS") + 1
WARP = sts.MONSTER_BASE + sts.MONSTER_STATUS_NAMES.index("TIME_WARP")
END = sts.ACT_END_TURN
# Every potion in the game, by how the planner may treat it. STEP potions are
# deterministic on the visible board and are stepped on clones. LIVE potions
# draw, randomize or open a selection: only the live player resolves them, the
# planner scores a public estimate. INERT potions do nothing for the Watcher
# (no orb slots); Fairy Potion triggers by itself on death.
STEP = {"Block Potion", "Energy Potion", "Fire Potion", "Explosive Potion",
        "Weak Potion", "Fear Potion", "Ghost In A Jar", "Strength Potion",
        "Dexterity Potion", "Ambrosia", "Essence Of Steel", "Flex Potion",
        "Speed Potion", "Bottled Miracle", "Blood Potion", "Duplication Potion",
        "Blessing Of The Forge", "Ancient Potion", "Liquid Bronze", "Regen Potion",
        "Cultist Potion", "Fruit Juice", "Heart Of Iron", "Poison Potion",
        "Cunning Potion", "Smoke Bomb"}
LIVE = {"Power Potion", "Attack Potion", "Skill Potion", "Colorless Potion",
        "Entropic Brew", "Swift Potion", "Liquid Memories", "Stance Potion",
        "Distilled Chaos", "Gamblers Brew", "Snecko Oil", "Elixir Potion"}
INERT = {"Essence Of Darkness", "Focus Potion", "Potion Of Capacity", "Fairy Potion"}
POTIONS = STEP  # Backwards-compatible name.
# Defensive potions only matter on a turn with an attack to answer.
ANSWERS = {"Weak Potion", "Dexterity Potion", "Stance Potion", "Block Potion",
           "Ghost In A Jar", "Essence Of Steel"}
RARE = {"Ambrosia", "Ghost In A Jar", "Duplication Potion", "Cultist Potion",
        "Essence Of Steel", "Heart Of Iron", "Snecko Oil", "Distilled Chaos"}
HARD = {sts.ROOM_NAMES.index(room) + 1 for room in ("ELITE", "BOSS")}
BOSS = sts.ROOM_NAMES.index("BOSS") + 1
STRENGTH, WEAK, VIGOR = map(status, ("STRENGTH", "WEAK", "VIGOR"))
DUPLICATION = status("DUPLICATION")
SCRY, MEDITATE, OMNISCIENCE, WISH, STANCE_CHOICE = 23, 13, 24, 25, 26
FORCED = {"Conclude", "Meditate", "Vault"}
INSERTS = {"Tantrum", "Evaluate", "Pray", "Reach Heaven", "Alpha", "Beta"}
DRAW_CARDS = {"Wheel Kick", "Cut Through Fate", "Empty Mind", "Sanctity",
              "Scrawl", "Insight", "Inner Peace", "Finesse", "Flash of Steel"}
DRAWN = {"Wheel Kick": 2, "Cut Through Fate": 1, "Empty Mind": 2, "Sanctity": 2,
         "Scrawl": 6, "Insight": 2, "Inner Peace": 3, "Finesse": 1, "Flash of Steel": 1}
CALM_STANCE, WRATH_STANCE, DIVINITY = 1, 2, 3
ATTACK_INTENT = sts.INTENT_NAMES.index("ATTACK") + 1
REACTIVE_AVERAGE = 20  # Writhing Mass A0 attacks: 32, 7x3, 15, 10
EXIT_CARDS = {sts.CARD_NAMES[i]: True for i in range(len(sts.CARD_NAMES)) if EXITS[i]}
CALM_EXITS = {n for n in EXIT_CARDS if n not in ("Empty Body", "Empty Fist", "Empty Mind")}
_FACT = {n: i for i, n in enumerate(sts.CARD_FACT_NAMES)}
_WRATH_FACT, _BLOCK_FACT, _POWER_FACT, _MAGIC_FACT = (_FACT[n] for n in ("wrath", "block", "power", "magic"))
WARP_WRATH = 150
VIOLET_LOTUS = sts.RELIC_NAMES.index("Violet Lotus") + 1
# Awakened One gains Strength for every Power in its first phase. Only the
# first Rushdown and Mental Fortress pay for that; the rest wait for phase 2.
CURIOSITY_COST = 28
_ESSENTIAL = {"Rushdown": 63, "Mental Fortress": 62}


def _curiosity_cost(obs, action, name):
    if action >= sts.ACT_POTION or not phase_one(obs):
        return 0
    h = HAND + CARD_WIDTH * (action // 5)
    if not sts.CARD_FACTS[0, int(obs[h]) - 1, _POWER_FACT]:
        return 0
    slot = _ESSENTIAL.get(name)
    return 0 if slot is not None and not obs[CLASS + slot] else CURIOSITY_COST


def _attack_total(obs):
    """Visible attack damage before block, as intents show it."""
    return sum(d * n for d, n in (intent(obs, i) for i in SLOTS
                                  if obs[i] and not obs[i + 4] and not obs[i + 5]))


def _stance_board(obs, stance):
    """Project a stance change on the visible board: intents and exit energy."""
    board = list(obs)
    old = int(obs[CLASS + 1])
    board[CLASS + 1] = stance
    for i in SLOTS:
        if board[i + 8]:
            if old == WRATH_STANCE and stance != WRATH_STANCE:
                board[i + 8] = obs[i + 8] // 2
            elif stance == WRATH_STANCE and old != WRATH_STANCE:
                board[i + 8] = obs[i + 8] * 2
    energy = 2 if old == CALM_STANCE and stance != CALM_STANCE else 0
    return board, energy


def _stance_value(obs, stance):
    if int(obs[CLASS + 1]) == stance:
        return None
    board, energy = _stance_board(obs, stance)
    return evaluate(board) + 7 * min(energy, _hand_count(obs))


def _hand_count(obs):
    return int(obs[PLAYER + 5])


def _choice(obs, legal):
    task = int(obs[26])
    first = sts.ACT_CHOOSE
    if task == STANCE_CHOICE and first in legal and first + 1 in legal:
        # Never re-enter the current stance; otherwise take the better projection.
        wrath, calm = _stance_value(obs, WRATH_STANCE), _stance_value(obs, CALM_STANCE)
        if wrath is None or (calm is not None and calm >= wrath):
            return first + 1
        return first
    ranked = []
    for action in legal:
        if not first <= action < sts.ACT_CONFIRM:
            continue
        row = CHOICE + (action-first)*CHOICE_WIDTH
        if obs[row + 3] or not obs[row + 1]:
            continue
        idx = int(obs[row + 1]) - 1
        name = sts.CARD_NAMES[idx]
        bad = any(sts.CARD_FACTS[0, idx, 6:8])
        rating = -100 if bad else CARDS.get(name, 55) + 6 * obs[row + 2]
        if name in ("Strike", "Defend"):
            rating = 25 if name == "Strike" or not incoming_damage(obs) else 54
        if task == WISH:
            rating = {0: 95, 1: 100 if obs[8] not in HARD and not incoming_damage(obs) else 20,
                      2: 102 if incoming_damage(obs) else 85}[action-first]
        elif task == OMNISCIENCE:
            rating = {"Ragnarok": 130, "Wish": 115, "Blasphemy": -100,
                      "Conclude": -50, "Vault": 20, "Meditate": 10}.get(name, rating)
        elif task == MEDITATE:
            rating = {"Eruption": 108, "Tantrum": 115, "Wallop": 110}.get(name, rating)
        elif task in (5, 6, 9, 21, SCRY):
            if task == SCRY and rating >= 50:
                continue
            rating = -rating
        ranked.append((rating, action))
    if ranked:
        return max(ranked)[1]
    return sts.ACT_CONFIRM if sts.ACT_CONFIRM in legal else legal[0]


def _pile(obs, start, stop):
    return [(int(obs[j]) - 1, int(obs[j + 1])) for j in range(start, stop, 2) if obs[j]]


def _best_draw_attack(obs):
    """The hardest visible hit in the draw pile (contents are public, order is not)."""
    best = 0
    for idx, up in _pile(obs, DRAW, DISCARD):
        facts = sts.CARD_FACTS[min(up, 1), idx]
        if facts[3]:
            best = max(best, facts[0] * max(1, facts[17]))
    return best


def _forced_score(obs, name, action):
    # Project only the visible board. Never press the simulator's end-turn button.
    board = list(obs)
    stance = int(obs[CLASS + 1])
    if name == "Vault":
        # An extra turn: block resets, the same intents still land after it,
        # a fresh hand and energy answer part of them. Stance carries over.
        # Energy and cards left in this hand are forfeited.
        h = HAND + CARD_WIDTH * (action // 5)
        left = max(0, obs[PLAYER + 3] - max(0, obs[h + 2]))
        board[PLAYER + 2] = 10
        return evaluate(board) + 32 - 6.5 * min(left, _hand_count(obs) - 1)
    if name == "Meditate":
        board, _ = _stance_board(obs, CALM_STANCE)
        board[CLASS + 1] = CALM_STANCE
        # Retrieving discards is worth a little, never a turn of unblocked hits.
        best = max((CARDS.get(sts.CARD_NAMES[idx], 40) for idx, _ in _pile(obs, DISCARD, EXHAUST)),
                   default=0)
        bonus = 4 + .12 * best
        return evaluate(board) + max(0, bonus - .6 * incoming_damage(board))
    if name != "Conclude":
        # The twelfth card under Time Warp: it resolves, then Time Eater gains
        # 2 Strength, the counter resets and the turn ends at once.
        if name == "Blasphemy":
            return -WIN
        h = HAND + CARD_WIDTH * (action // 5)
        facts = sts.CARD_FACTS[int(obs[h+1] > 0), int(obs[h])-1]
        for i in SLOTS:
            if board[i] == TIME_EATER and not board[i + 4]:
                board[i + MONSTER_STRENGTH] += 2
                board[i + WARP] = 0
        target = None
        if name in CALM_EXITS and name != "Inner Peace" or name == "Inner Peace" and stance != CALM_STANCE:
            if name != "Fear No Evil" or _attack_total(obs):
                target = CALM_STANCE
        elif name in ("Empty Body", "Empty Fist", "Empty Mind"):
            target = 0
        elif facts[_WRATH_FACT]:
            target = WRATH_STANCE
        if target is not None and target != stance:
            board, _ = _stance_board(board, target)
            board[PLAYER + 2] += obs[CLASS + 62]  # Mental Fortress
        board[PLAYER + 2] += facts[_BLOCK_FACT]
        score = evaluate(board) + 3 + facts[0] * max(1, facts[17])
        if board[CLASS + 1] == WRATH_STANCE:
            score -= WARP_WRATH  # never let Time Warp end a turn in Wrath
        return score
    upgraded = obs[HAND + CARD_WIDTH * (action // 5) + 1]
    for i in SLOTS:
        if board[i] == WRITHING_MASS and not board[i + 4]:
            # Reactive: the hit rerolls its intent, assume the public average blow.
            board[i + 7], board[i + 9] = ATTACK_INTENT, 1
            board[i + 8] = max(intent(obs, i)[0] * intent(obs, i)[1], _shown(obs, i, REACTIVE_AVERAGE))
    hit = max(0, (16 if upgraded else 12) + obs[STRENGTH] + obs[VIGOR])
    hit *= (1, 1, 2, 3)[int(obs[CLASS + 1])] * (.75 if obs[WEAK] else 1)
    for i in SLOTS:
        if obs[i + 6]:
            damage = int(hit * (1.5 if obs[i + VULNERABLE] else 1))
            board[i + 1] -= max(0, damage - obs[i + 3])
            board[i + 3] = max(0, obs[i + 3] - damage)
            board[i + 4] = board[i + 1] <= 0
    return evaluate(board)


PC = dict(elite=12, hallway=35)
PC.update(json.loads(os.environ.get("POTION_PARAMS") or "{}"))


def _potion_cost(obs, potion):
    """Potions are for hard fights: nearly free in a boss, cheap in an elite."""
    if potion == "Fruit Juice":
        return 1
    tier = 1.6 if potion in RARE else 1
    if obs[8] == BOSS:
        return 2 * tier
    low = obs[0] < .4 * obs[1]
    if obs[8] in HARD:
        return (6 if low else PC["elite"]) * tier
    return (12 if low else PC["hallway"]) * tier


def _live_bonus(obs, name):
    """Public estimate of a potion whose outcome only the live player may see."""
    hard = obs[8] in HARD
    early = hard and obs[PLAYER + 4] <= 2
    urgent = incoming_damage(obs) >= min(14, obs[0])
    energy = obs[PLAYER + 3]
    if name == "Stance Potion":
        options = [v for v in (_stance_value(obs, WRATH_STANCE), _stance_value(obs, CALM_STANCE))
                   if v is not None]
        return max(options) - evaluate(obs) if options and (hard or urgent) else None
    if not (hard or urgent):
        return None
    return {
        "Power Potion": 30 if early else 14,
        "Attack Potion": 14, "Colorless Potion": 12, "Distilled Chaos": 24, "Snecko Oil": 22,
        "Skill Potion": 16 if incoming_damage(obs) else 4,
        "Swift Potion": 6 * min(3, energy + 1),
        "Liquid Memories": 10 if energy and _pile(obs, DISCARD, EXHAUST) else None,
        "Entropic Brew": 10 * sum(not obs[17 + s] for s in range(int(obs[16]))) or None,
        "Gamblers Brew": 4, "Elixir Potion": 3,
    }.get(name)


def _step_bonus(obs, name):
    """Value the board effects that the evaluator cannot see on its own."""
    if name == "Fruit Juice":
        return 20
    if obs[8] not in HARD:
        return 0
    if name == "Ancient Potion":
        return 10
    if name == "Blessing Of The Forge":
        return 3 * sum(1 for h in range(_hand_count(obs)) if not obs[HAND + CARD_WIDTH * h + 1])
    if name == "Regen Potion":
        return 6
    return 0


def _plays(obs, legal):
    seen = set()
    attack = None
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
            if not potion:
                continue
            name = sts.POTION_NAMES[potion - 1]
            if name in INERT or name not in STEP | LIVE:
                continue
            if name in ANSWERS:
                if attack is None:
                    attack = _attack_total(obs)
                if not attack:
                    continue  # never on a 0x0 turn
            key = (name, action % 5)
            if key in seen:
                continue
            seen.add(key)
            yield action, name, _potion_cost(obs, name)


def _known_hand(obs, skip):
    """Cards in hand before the play, minus the one played: public and certain."""
    cards = []
    for h in range(_hand_count(obs)):
        if h == skip:
            continue
        q = HAND + CARD_WIDTH * h
        idx, up = int(obs[q]) - 1, int(obs[q + 1] > 0)
        cards.append((sts.CARD_NAMES[idx], sts.CARD_FACTS[up, idx], max(0, obs[q + 2])))
    return cards


def _target(board):
    """The living enemy a projected attack hits: the closest kill, Donu first."""
    alive = [i for i in SLOTS if board[i] and not board[i + 4] and not board[i + 5] and board[i + 6]]
    if not alive:
        return None
    return min(alive, key=lambda j: board[j + 1] / PRIORITY.get(int(board[j]), 1))


def _hit(board, damage, hits=1):
    """Apply a known attack (per-hit damage) on a projected board.

    Returns the block it grants through Talk to the Hand's Block Return.
    """
    i = _target(board)
    if i is None or damage <= 0:
        return 0, 0
    damage = int(damage * (1.5 if board[i + VULNERABLE] else 1))
    gained = dealt = 0
    for _ in range(max(1, int(hits))):
        if board[i + 4]:
            break
        through = max(0, damage - board[i + 3])
        board[i + 3] = max(0, board[i + 3] - damage)
        board[i + 1] -= through
        dealt += through
        gained += board[i + BLOCK_RETURN]
        if board[i + 1] <= 0:
            board[i + 4] = 1
    return gained, dealt


def _play_known(board, known, energy, mult, skip=None, reserve=0):
    """Spend energy on known attacks and block cards, greedily by value per energy.

    Attacks are multiplied by the stance; Talk to the Hand marks its target
    and Wallop blocks its unblocked damage. Only the pre-play hand is used.
    Returns the energy and the number of known cards left.
    """
    left = list(known)
    if skip is not None:
        del left[next(j for j, k in enumerate(left) if k[0] == skip)]
    while True:
        best = None
        need = max(0, incoming_damage(board))
        for j, (n, f, c) in enumerate(left):
            if c > energy - reserve:
                continue
            if f[3] and f[0]:
                value = 1.1 * mult * (f[0] + board[STRENGTH]) * max(1, f[17])
            elif f[_BLOCK_FACT] and not f[3]:
                value = 1.7 * min(need, f[_BLOCK_FACT])
            else:
                continue
            ratio = value / max(.5, c)
            if value > 0 and (best is None or ratio > best[0]):
                best = (ratio, j)
        if best is None:
            return energy, len(left)
        n, f, c = left.pop(best[1])
        energy -= c
        if f[3]:
            if n == "Talk to the Hand":
                i = _target(board)
                if i is not None:
                    board[i + BLOCK_RETURN] += f[_MAGIC_FACT]
            gained, dealt = _hit(board, mult * (f[0] + board[STRENGTH]), f[17])
            board[PLAYER + 2] += gained + (dealt if n == "Wallop" else 0)
        else:
            board[PLAYER + 2] += f[_BLOCK_FACT]


def _draw_exit_chance(obs, drawn, energy, attacked):
    """Chance that `drawn` cards from the pre-play draw pile hold an exit we can pay for.

    Pile contents are public, their order is not; the count drawn is known.
    """
    if drawn <= 0 or energy < 1:
        return 0.
    exits, total = _exits(obs, DRAW, DISCARD, attacked and fear_exits(obs))
    if total >= drawn:
        return 1 - _miss(exits, total, drawn)
    if exits:
        return 1.
    exits, rest = _exits(obs, DISCARD, EXHAUST, attacked and fear_exits(obs))
    return 1 - _miss(exits, rest, drawn - total)


def _boundary_score(obs, after, name, action, cost_for_turn, lost, penalty):
    """Score a draw, scry or selection as a turn still in progress.

    Only public facts: the pre-play hand minus the card played, its shown
    costs, the pre-play piles and the count of cards drawn. The new hand,
    grid and post-draw piles are never read. Known cards may still exit
    Wrath, attack or block; a drawn card may be an exit with the public
    pile odds; energy left values the rest of the turn.
    """
    energy = obs[PLAYER + 3] - cost_for_turn
    old, new = int(obs[CLASS + 1]), int(after[CLASS + 1])
    if old == CALM_STANCE and new != CALM_STANCE:
        energy += 2 + _has_relic(obs, VIOLET_LOTUS)
    if new == DIVINITY and old != DIVINITY:
        energy += 3
    energy = max(0, energy)
    drawn = max(0, obs[PLAYER + 6] - after[PLAYER + 6]) if after[PLAYER + 6] <= obs[PLAYER + 6] \
        else DRAWN.get(name, 1)
    known = _known_hand(obs, action // 5 if action < sts.ACT_POTION else -1)
    board = list(after)
    # Hand and retain slots now hold unseen cards: clear them from the projection.
    for h in range(10):
        board[CLASS + sts.CLASS_RETAIN + h] = 0
    credit = 0.
    playable = len(known) + drawn
    value = None
    if new == WRATH_STANCE:
        attacked = _attack_total(after) > 0
        exits = sorted((c, n) for n, f, c in known if c <= energy and EXIT_CARDS.get(n, False)
                       and (n != "Fear No Evil" or attacked))
        fortress = obs[CLASS + 62]
        if exits:
            cost, exit_name = exits[0]
            energy -= cost
            # Known attacks land doubled before the exit, blocks still count.
            energy, rest = _play_known(board, known, energy, 2, skip=exit_name)
            facts = next(f for n, f, c in known if n == exit_name)
            if facts[3] and facts[0]:
                _hit(board, 2 * (facts[0] + board[STRENGTH]))  # Fear No Evil, Empty Fist
            board[PLAYER + 2] += facts[_BLOCK_FACT]
            calm = exit_name in CALM_EXITS
            board, _ = _stance_board(board, CALM_STANCE if calm else 0)
            board[PLAYER + 2] += fortress
            playable = rest + drawn
        else:
            chance = _draw_exit_chance(obs, drawn, energy, attacked)
            energy, rest = _play_known(board, known, energy, 2, reserve=1 if chance else 0)
            playable = rest + drawn
            if chance:
                # A drawn exit (one energy) takes the board out of Wrath.
                out, _ = _stance_board(board, CALM_STANCE)
                out[PLAYER + 2] += fortress
                stay = evaluate(board, lost=lost, count_retain=False, piles=obs)
                value = chance * evaluate(out, lost=lost, count_retain=False) + (1 - chance) * stay
                value -= penalty
                credit -= 6.5 * chance  # the exit's energy
    credit += 6.5 * min(energy, playable) + 2.5 * drawn
    if name == "Omniscience":
        mult = (1, 1, 2, 3)[new]
        credit += max(24, 2 * _best_draw_attack(obs) * mult)
    elif name in ("Wish", "Foreign Influence"):
        credit += 22 if name == "Wish" else 10
    if value is None:
        value = evaluate(board, lost=lost, count_retain=False, piles=obs) - penalty
    if incoming_damage(board) >= board[0] and not energy:
        return value
    return value + credit


def _has_relic(obs, relic):
    return any(obs[j] == relic for j in range(RELICS, MAP, 2))


class WatcherCombatSearchAgent:
    name = "WatcherCombatSearch"

    def __init__(self, node_budget=384, max_depth=16, hard_budget=None):
        if node_budget < 1 or max_depth < 1:
            raise ValueError("Search limits must be positive")
        self.node_budget = node_budget
        # Bosses and elites decide runs: search them deeper.
        self.hard_budget = hard_budget or min(1024, 2 * node_budget)
        self.max_depth = max_depth
        self.last_budget = node_budget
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
        plan = self._search(env, obs, legal)
        self._plan = list(reversed(plan[1:]))
        self.search_stats["search_time_ms"] = (perf_counter() - start) * 1000
        return plan[0][1]

    def _search(self, env, root, legal):
        budget = self.hard_budget if root[8] in HARD else self.node_budget
        self.last_budget = budget
        best = evaluate(root)
        plan = [(None, END)]
        nodes = 0
        # Unique insertion index breaks ties without comparing environments.
        queue = [(0, 0, env, root, legal, (), 0, best)]
        relics = {sts.RELIC_NAMES[int(root[j])-1] for j in range(RELICS, MAP, 2) if root[j]}
        hand_proc = "Mummified Hand" in relics
        exhaust_proc = bool({"Strange Spoon", "Dead Branch"} & relics)
        reactive = any(root[i] == WRITHING_MASS for i in SLOTS)
        seen = {}
        while queue and nodes < budget:
            _, _, state, obs, actions, path, spent, value = heappop(queue)
            expected = obs.tobytes()
            # Discard order does not distinguish equivalent plays here.
            # Keep relic counters and hand slots, omit static map and deck.
            key = (expected[:MAP * 4] + expected[PLAYER * 4:DISCARD * 4]
                   + expected[EXHAUST * 4:],
                   tuple(sorted((obs[j], obs[j + 1]) for j in range(DISCARD, EXHAUST, 2) if obs[j])))
            if seen.get(key, float("inf")) <= spent:
                continue
            seen[key] = spent
            warp = any(obs[i + WARP] >= 11 - int(bool(obs[DUPLICATION])) for i in SLOTS)
            for action, name, cost in _plays(obs, actions):
                if nodes >= budget:
                    break
                nodes += 1
                line = path + ((expected, action),)
                if name in FORCED or (warp and not cost):
                    score = _forced_score(obs, name, action) - spent
                    if not obs[BLASPHEMER] and score > best:
                        best, plan = score, line
                    continue
                hits_reactive = False
                if reactive and not cost:
                    h = HAND + CARD_WIDTH * (action // 5)
                    hits_reactive = bool(sts.CARD_FACTS[0, int(obs[h])-1, 3])
                if name in LIVE or name in {"Ragnarok", "Sword Boomerang", "Rip and Tear", "Bouncing Flask"}:
                    # Unknown outcomes can only be resolved by the live player.
                    if not cost:
                        score = value + 28 * (1, 1, 2, 3)[int(obs[CLASS + 1])]
                    else:
                        bonus = _live_bonus(obs, name)
                        if bonus is None or bonus <= 0:
                            continue
                        score = value + bonus - spent - cost
                    if not obs[BLASPHEMER] and score > best:
                        best, plan = score, line
                    continue

                child = state.clone()
                child.record = False
                child.step(action)
                after = memoryview(child.observe())
                if after[7] and after[PLAYER + 4] != root[PLAYER + 4]:
                    continue  # defensive boundary for unknown forced turns
                penalty = spent + cost + _curiosity_cost(obs, action, name)
                if name == "Smoke Bomb":
                    # Escaping forfeits rewards: only better than a visible death.
                    if not child.lost and not after[7] and best < -WIN / 4:
                        best, plan = -WIN / 4, line
                    continue
                boundary = False
                if after[7] and hits_reactive:
                    # Hitting Writhing Mass rerolls its intent at random. Never
                    # read the reroll: replace it by the public average and stop.
                    board = list(after)
                    for i in SLOTS:
                        if board[i] == WRITHING_MASS and not board[i + 4]:
                            board[i + 7], board[i + 9] = ATTACK_INTENT, 1
                            board[i + 8] = 0
                            board[i + 8] = _shown(board, i, REACTIVE_AVERAGE)
                    shown = obs[HAND + CARD_WIDTH * (action // 5) + 2]
                    score = _boundary_score(obs, board, name, action, max(0, shown),
                                            child.lost, penalty)
                    if not obs[BLASPHEMER] and score > best:
                        best, plan = score, line
                    continue
                if after[7]:
                    if not cost and (hand_proc or exhaust_proc):
                        h = HAND + CARD_WIDTH * (action // 5)
                        facts = sts.CARD_FACTS[int(obs[h+1] > 0), int(obs[h])-1]
                        boundary = (hand_proc and facts[5]) or (exhaust_proc and facts[13])
                    choices = not child.is_valid(END)
                    # Compare counts only, including insertions that could mask a draw.
                    # Never inspect a simulated new hand or selection grid. A card
                    # shuffled into the draw pile is a draw only if the counts say
                    # so: one card left the hand, one joined the pile, none drawn.
                    if name in INSERTS:
                        boundary = boundary or not (
                            after[PLAYER + 5] == obs[PLAYER + 5] - 1
                            and after[PLAYER + 6] == obs[PLAYER + 6] + 1)
                    boundary = (boundary or choices or name in DRAW_CARDS
                                or name not in INSERTS and obs[PLAYER + 6] != after[PLAYER + 6])
                score = evaluate(after, lost=child.lost, count_retain=not boundary) - penalty
                if cost:
                    score += _step_bonus(obs, name)
                if boundary:
                    shown = 0 if cost else obs[HAND + CARD_WIDTH * (action // 5) + 2]
                    score = _boundary_score(obs, after, name, action, max(0, shown),
                                            child.lost, penalty)
                elif not after[7] and penalty and root[8] not in HARD and not child.lost:
                    # A trivial hallway kill alone should not spend a potion.
                    score = evaluate(root) + 4 * incoming_damage(root) + 12 - penalty
                elif after[7] and len(line) < self.max_depth and best < WIN:
                    priority = score + 9 * after[PLAYER + 3] + (WIN / 2 if after[BLASPHEMER] else 0)
                    heappush(queue, (-priority, nodes, child, after,
                                     child.mask().nonzero()[0].tolist(),
                                     line, penalty, score))
                if after[7] and after[BLASPHEMER]:
                    continue  # expand deterministic continuations, accept only a proven kill
                if score > best:
                    best, plan = score, line
        self.search_stats["nodes_expanded"] = nodes
        return plan
