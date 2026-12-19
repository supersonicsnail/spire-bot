"""Encode only visible sts_env v3 fields. Rows follow ascending legal action IDs."""

import numpy as np
import sts_env as sim

if sim.OBS_VERSION != 3:
    raise RuntimeError("Expected sts_env observation layout v3")

_POWERS = [
    "STRENGTH",
    "DEXTERITY",
    "WEAK",
    "FRAIL",
    "VULNERABLE",
    "MANTRA",
    "ARTIFACT",
    "INTANGIBLE",
    "NO_DRAW",
    "NO_BLOCK",
    "DEVOTION",
    "LIKE_WATER",
    "VIGOR",
    "PEN_NIB",
]
_STATUS = [sim.N_PLAYER_BASE + sim.PLAYER_STATUS_NAMES.index(k) for k in _POWERS]
_FACTS = [
    "attack",
    "skill",
    "power",
    "curse",
    "status",
    "x_cost",
    "damage",
    "block",
    "draw",
    "hits",
    "energy",
    "calm",
    "wrath",
    "divinity",
    "exit_stance",
    "aoe",
    "exhaust",
    "retain",
    "scry",
    "self_Mantra",
    "enemy_Vulnerable",
    "enemy_Weak",
]
_SCALE = np.array([1, 1, 1, 1, 1, 1, 10, 10, 3, 3, 3, 1, 1, 1, 1, 1, 1, 1, 3, 5, 3, 3], np.float32)
# Binary categorical IDs keep the per-candidate archive small. ID zero means absent.
_BITS = ((np.arange(1024)[:, None] >> np.arange(10)) & 1).astype(np.float32)
_CARD = np.zeros((2, len(sim.CARD_NAMES) + 1, 10 + len(_FACTS)), np.float32)
_CARD[:, 1:, :10] = _BITS[1 : len(sim.CARD_NAMES) + 1]
_CARD[:, 1:, 10:] = sim.CARD_FACTS[:, :, [sim.CARD_FACT_NAMES.index(k) for k in _FACTS]] / _SCALE
_COST = sim.CARD_FACTS[:, :, sim.CARD_FACT_NAMES.index("cost")]
_TARGETED = sim.POTION_FACT_NAMES.index("targeted")
_INTENTS = np.eye(len(sim.INTENT_NAMES) + 1, dtype=np.float32)[:, 1:]
_STANCES = np.eye(4, dtype=np.float32)
_PLAYER_SCALE = np.array([80, 80, 30, 3, 10, 10, 20, 10], np.float32)
_CARD_WIDTH = _CARD.shape[-1]
# Player, stance, discard/exhaust, Watcher powers, selection, enemy summary,
# statuses and pooled hand card features (including unplayable cards).
STATE_DIM = 8 + 4 + 2 + 2 + 3 + 4 + len(_STATUS) + _CARD_WIDTH + 3
# Six action types, card/potion, upgraded/cost/selected, target and intent.
ACTION_DIM = 6 + _CARD_WIDTH + 3 + 6 + len(sim.INTENT_NAMES) + 12
_VULN = sim.MONSTER_BASE + sim.MONSTER_STATUS_NAMES.index("VULNERABLE")
_FACT = {name: i for i, name in enumerate(sim.CARD_FACT_NAMES)}


def _block(obs, name):
    start, rows, width = sim.OBS_LAYOUT[name]
    return obs[start : start + rows * width].reshape(rows, width)


def encode_decision(env, obs=None, legal=None):
    """Return (state, candidate rows, simulator action IDs) for a combat."""
    obs = env.observe() if obs is None else obs
    legal = np.flatnonzero(env.mask()) if legal is None else legal
    if not obs[7] or not len(legal):
        raise ValueError("Expected a live combat decision")
    player = _block(obs, "player")[0]
    watcher = _block(obs, "class")[0]
    hand = _block(obs, "hand")
    choices = _block(obs, "choices")
    enemies = _block(obs, "monsters")
    incoming = enemies[:, 8] * enemies[:, 9]
    cards = _CARD[hand[:, 1].astype(int), hand[:, 0].astype(int)]
    state = np.concatenate(
        (
            player[:8] / _PLAYER_SCALE,
            _STANCES[int(watcher[1])],
            [np.count_nonzero(_block(obs, pile)[:, 0]) / 20 for pile in ("discard", "exhaust")],
            watcher[62:64] / 5,
            obs[26:29] / [40, 10, 10],
            [
                enemies[:, 6].sum() / 5,
                enemies[:, 1].sum() / 150,
                incoming.sum() / 30,
                max(0, incoming.sum() - player[2]) / 30,
            ],
            player[_STATUS] / 5,
            cards.sum(0) / 5,
            hand[:, 1:4].sum(0) / 10,
        ),
        dtype=np.float32,
    )

    # Approximate tactical quantities from visible stats only. No clone or step.
    stance = int(watcher[1])
    multiplier = (1, 1, 2, 3)[stance]
    strength, dexterity, weak, frail = player[_STATUS[:4]]
    need = max(0, incoming.sum() - player[2])
    facts = sim.CARD_FACTS[hand[:, 1].astype(int), hand[:, 0].astype(int) - 1]
    attacks = []
    for i in range(int(player[5])):
        base = facts[i, _FACT["damage"]]
        if base > 0 and hand[i, 2] >= 0:
            hits = max(1, facts[i, _FACT["hits"]])
            attacks.append((i, hand[i, 2], max(0, base + strength) * hits))
    rows = np.zeros((len(legal), ACTION_DIM), np.float32)
    end = 6 + _CARD_WIDTH
    for action, row in zip(legal.tolist(), rows):
        target = None
        if action < sim.ACT_POTION:
            row[0] = 1
            h, t = divmod(action, 5)
            row[6:end] = cards[h]
            row[end : end + 2] = hand[h, 1], hand[h, 2] / 3
            fact = facts[h]
            budget = player[3] - max(0, hand[h, 2])
            if stance == 1 and (fact[_FACT["wrath"]] or fact[_FACT["exit_stance"]]):
                budget += 2
            block = fact[_FACT["block"]]
            if block:
                block = max(0, int((block + dexterity) * (.75 if frail else 1)))
            follow = sum(d for i, cost, d in attacks if i != h and cost <= budget)
            row[-12:-6] = (budget / 3, follow / 20, min(need, block) / 10,
                           max(0, need - block) / 20, need > 0, need >= player[0])
            if hand[h, 4]:
                enemy = enemies[t]
                hp = enemy[1] + enemy[3]
                scale = (.75 if weak else 1) * (1.5 if enemy[_VULN] else 1)
                raw = next((d for i, _, d in attacks if i == h), 0)
                damage = int(raw * multiplier * scale)
                next_mult = 2 if fact[_FACT["wrath"]] else multiplier
                potential = damage + follow * next_mult * scale
                row[-6:] = (damage / 20, min(hp, damage) / 20, damage >= hp,
                            potential >= hp, max(0, hp - damage) / 40,
                            incoming[t] / 20 if damage >= hp else 0)
                target = t
        elif action < sim.ACT_END_TURN:
            drink = action < sim.ACT_DISCARD
            row[1 if drink else 2] = 1
            slot, t = divmod(action - sim.ACT_POTION, 5) if drink else (action - sim.ACT_DISCARD, 0)
            potion = int(obs[17 + slot])
            row[6:16] = _BITS[potion]
            if drink and potion and sim.POTION_FACTS[potion - 1, _TARGETED]:
                target = t
        elif action == sim.ACT_END_TURN:
            row[3] = 1
        elif action < sim.ACT_CONFIRM:
            row[4] = 1
            kind, card, upgraded, selected = choices[action - sim.ACT_CHOOSE, :4].astype(int)
            if kind == 1 and card:
                row[6:end] = _CARD[upgraded, card]
                row[end : end + 3] = upgraded, _COST[upgraded, card - 1] / 3, selected
        else:
            row[5] = 1
        if target is not None:
            m = enemies[target]
            row[end + 3 : end + 9] = (
                m[1] / 80,
                m[2] / 80,
                m[3] / 30,
                m[8] / 30,
                m[9] / 5,
                incoming[target] / 30,
            )
            row[end + 9 : -12] = _INTENTS[int(m[7])]
    return state, rows, legal
