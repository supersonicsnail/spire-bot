"""Greedy Watcher policy using only visible information."""
import sts_env as sts

from .base import CompositeAgent, block
from spire_bot.macro import WatcherMacroAgent

STRENGTH = sts.N_PLAYER_BASE + sts.PLAYER_STATUS_NAMES.index("STRENGTH")
WEAK = sts.N_PLAYER_BASE + sts.PLAYER_STATUS_NAMES.index("WEAK")
VULNERABLE = sts.MONSTER_BASE + sts.MONSTER_STATUS_NAMES.index("VULNERABLE")
FACT = {name: i for i, name in enumerate(sts.CARD_FACT_NAMES)}
SETUP = {"Mental Fortress", "Rushdown", "Talk to the Hand", "Apotheosis", "Like Water"}


class ScriptedWatcherCombatAgent:
    name = "ScriptedWatcherCombat"

    def reset(self):
        pass

    def select_action(self, env) -> int:
        obs = env.observe()
        legal = env.mask().nonzero()[0].tolist()
        if sts.ACT_CONFIRM in legal:
            return sts.ACT_CONFIRM
        if sts.ACT_END_TURN not in legal:
            choices = block(obs, "choices")
            for a in legal:
                if a >= sts.ACT_CHOOSE and not choices[a - sts.ACT_CHOOSE, 3]:
                    return a
            return legal[0]

        g = block(obs, "global")[0].astype(int)
        player = block(obs, "player")[0].astype(int)
        monsters = block(obs, "monsters").astype(int)
        hand = block(obs, "hand").astype(int)[:player[5]]
        stance = sts.STANCE_NAMES[int(block(obs, "class")[0, 1])]
        energy = int(player[3])
        incoming = int(monsters[:, 8] @ monsters[:, 9])
        need = max(0, incoming - player[2])
        enemies = int(monsters[:, 6].sum())
        names = [sts.CARD_NAMES[c - 1] for c in hand[:, 0]]
        facts = sts.CARD_FACTS[hand[:, 1], hand[:, 0] - 1]
        multiplier = {"WRATH": 2, "DIVINITY": 3}.get(stance, 1)
        strength = int(player[STRENGTH])

        enraged = any(monsters[:, sts.MONSTER_BASE + sts.MONSTER_STATUS_NAMES.index("ENRAGE")])
        exits = [max(0, int(c[2])) for j, c in enumerate(hand)
                 if c[3] and (facts[j, FACT["calm"]] or facts[j, FACT["exit_stance"]])]

        def damage(h, target, mult):
            row = facts[h]
            base = int(row[FACT["damage"]])
            if not base:
                return 0
            hits = enemies if names[h] == "Bowling Bash" else max(1, int(row[FACT["hits"]]))
            scale = mult * (.75 if player[WEAK] else 1) * (1.5 if target[VULNERABLE] else 1)
            return max(0, int((base + strength) * scale)) * hits

        def follow_up(h, target, budget, mult):
            # Approximate affordable attacks in efficiency order, without drawing.
            attacks = []
            for j, card in enumerate(hand):
                if j == h or card[2] < 0 or not facts[j, FACT["attack"]]:
                    continue
                dmg = damage(j, target, mult)
                attacks.append((dmg / max(.1, card[2]), dmg, card[2]))
            total = 0
            for _, dmg, cost in sorted(attacks, reverse=True):
                if budget >= cost:
                    total += dmg
                    budget -= cost
            return total

        def score(a):
            if a == sts.ACT_END_TURN:
                return 0
            if a >= sts.ACT_DISCARD:
                return -100
            if a >= sts.ACT_POTION:
                slot, t = divmod(a - sts.ACT_POTION, 5)
                potion = sts.POTION_NAMES[g[17 + slot] - 1]
                if potion == "Fruit Juice" or (potion == "Blood Potion" and g[0] < .7 * g[1]):
                    return 90
                if potion == "Fire Potion" and 0 < sum(monsters[t, [1, 3]]) <= 20 and need:
                    return 75
                if potion in ("Block Potion", "Ghost In A Jar", "Weak Potion"):
                    return 65 if need >= 10 else -1
                if potion in ("Smoke Bomb", "Snecko Oil", "Gamblers Brew", "Blood Potion"):
                    return -1
                return 40 if need >= 14 or (player[4] == 0 and g[8] in (4, 7)) else -1

            h, t = divmod(a, 5)
            card, row, target = names[h], facts[h], monsters[t]
            cost = max(0, int(hand[h, 2]))
            remaining = energy - cost
            dmg = damage(h, target, multiplier)
            health = target[1] + target[3]
            if row[FACT["aoe"]]:
                if any(m[6] and damage(h, m, multiplier) >= m[1] + m[3] for m in monsters):
                    return 200
                dmg *= enemies
            elif dmg and dmg >= health:
                return 210 + target[8] * target[9] - cost
            enter = row[FACT["wrath"]] and stance != "WRATH"
            calm = row[FACT["calm"]] or (card == "Fear No Evil" and target[8])
            exit_wrath = stance == "WRATH" and (calm or row[FACT["exit_stance"]])
            if enter and stance == "CALM":
                remaining += 2
            if enemies == 1 and dmg and target[6] and not exit_wrath:
                if dmg + follow_up(h, target, remaining, 2 if enter else multiplier) >= health:
                    return 150 if enter else 140
            if enter:
                safe_exit = any(j != h and c[2] <= remaining and
                                (facts[j, FACT["calm"]] or facts[j, FACT["exit_stance"]])
                                for j, c in enumerate(hand))
                if incoming * 2 > player[2] + 4 and not safe_exit:
                    return -5
                return 35 if remaining else 12
            if stance == "WRATH" and need and exits and dmg and not exit_wrath and remaining >= min(exits):
                return 70 + dmg
            if exit_wrath and need:
                return 55 + dmg if remaining == 0 or energy <= 2 else 19 + dmg
            if enraged and row[FACT["skill"]] and card != "Miracle" and need < player[0]:
                return -1
            if card == "Miracle":
                return 45 if sum(max(0, c[2]) for c in hand) > energy else -1
            if card in SETUP:
                return 28
            guard = int(row[FACT["block"]])
            if card == "Wallop":
                guard = max(0, dmg - target[3])
            if card == "Halt":
                guard = 12 if stance == "WRATH" else 3
            value = dmg + min(need, guard) * 2.1 + 3 * row[FACT["draw"]]
            if calm and stance != "CALM":
                value += 8
            if dmg:
                value += 4 * (1 - target[1] / max(1, target[2]))
            if card in ("Scrawl", "Vault"):
                value += 2 if energy <= 1 else 0
            return value / max(.45, cost ** .65) if value else -1

        return max(legal, key=score)


class ScriptedFullRunAgent(CompositeAgent):
    def __init__(self):
        super().__init__(ScriptedWatcherCombatAgent(), WatcherMacroAgent())
        self.name = "ScriptedWatcher"
