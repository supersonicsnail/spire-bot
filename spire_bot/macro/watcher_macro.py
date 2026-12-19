"""Visible choices only. Higher scores win, zero means leave or skip."""
from collections import Counter

import sts_env as sts

from spire_bot.agents.base import block

CARDS = {
    "Rushdown": 86, "Mental Fortress": 98, "Tantrum": 97,
    "Fear No Evil": 96, "Inner Peace": 79, "Talk to the Hand": 95,
    "Vault": 97, "Scrawl": 94, "Empty Fist": 83, "Empty Mind": 76,
    "Flurry of Blows": 75, "Wallop": 99, "Cut Through Fate": 79,
    "Lesson Learned": 76, "Bowling Bash": 78, "Consecrate": 63,
    "Crescendo": 62, "Tranquility": 61, "Empty Body": 65,
    "Third Eye": 55, "Halt": 60, "Protect": 55, "Evaluate": 50,
    "Carve Reality": 81, "Reach Heaven": 50, "Wheel Kick": 90,
    "Sands of Time": 62, "Foresight": 63, "Like Water": 58,
    "Spirit Shield": 52, "Battle Hymn": 100, "Ragnarok": 86, "Brilliance": 99,
    "Crush Joints": 76, "Follow-Up": 75, "Devotion": 100, "Conclude": 61,
    "Worship": 90, "Prostrate": 97, "Pray": 83, "Apotheosis": 98, "Apparition": 90,
}
RELICS = {
    "Violet Lotus": 105, "Runic Pyramid": 100, "Holy Water": 85,
    "Cursed Key": 82, "Slavers Collar": 78, "Fusion Hammer": 72,
    "Empty Cage": 70, "Astrolabe": 67, "Sozu": 65, "Black Star": 62,
    "Snecko Eye": -1, "Runic Dome": -1, "Velvet Choker": -1,
    "Coffee Dripper": -1, "Busted Crown": -1, "Ectoplasm": -1,
    "Teardrop Locket": 101, "Kunai": 97, "Shuriken": 95,
    "Incense Burner": 95, "Fossilized Helix": 94, "Torii": 90,
    "Tungsten Rod": 89, "Bag Of Preparation": 85, "Lantern": 80,
    "Membership Card": 88, "Oddly Smooth Stone": 75, "Vajra": 76,
    "Anchor": 78, "Ornamental Fan": 84, "Meat On The Bone": 90,
}
EVENTS = {
    "Knowing Skull": 3, "Scrap Ooze": 1, "Dead Adventurer": 1,
    "The Ssssserpent": 1, "Vampires(?)": 1, "The Mausoleum": 1,
    "Cursed Tome": 1, "Council of Ghosts": 1, "Golden Idol": 1, "Face Trader": 2, "Living Wall": 0,
    "Ancient Writing": 1, "Golden Shrine": 0, "Mindbloom": 0,
}


class WatcherMacroAgent:
    name = "WatcherMacro"

    def __init__(self):
        self.reset()

    def reset(self):
        self.floor = None
        self.visits = Counter()

    def select_action(self, env) -> int:
        obs = env.observe()
        g = block(obs, "global")[0].astype(int)
        hp = g[0] / max(1, g[1])
        screen = sts.SCREEN_NAMES[g[6]]
        choices = block(obs, "choices").astype(int)
        deck = Counter(sts.CARD_NAMES[int(c) - 1] for c in block(obs, "deck")[:, 0] if c)
        legal = env.mask().nonzero()[0].tolist()
        options = [a for a in legal if sts.ACT_CHOOSE <= a < sts.ACT_CONFIRM]
        if not options:
            return legal[0]

        def score(action):
            i = action - sts.ACT_CHOOSE
            kind, value, extra, _, _, _ = choices[i]
            kind = sts.CHOICE_KINDS[kind]
            if kind == "CARD":
                card = sts.CARD_NAMES[value - 1]
                quality = CARDS.get(card, 0)
                if screen == "CARD_SELECT":
                    # CardSelectScreenType in GameContext.h
                    if g[26] in (1, 2, 4, 8):
                        if sts.CARD_FACTS[0, value - 1, 6]:
                            return 150
                        return {"Defend": 95, "Strike": 99}.get(card, -quality) - extra * 10
                    if g[26] == 3 and card == "Eruption":
                        return 150
                    return quality + extra * 5
                threshold = 74 if screen == "SHOP" else min(75, 57 + 4 * max(0, g[22] - 11))
                rating = quality + 6 * extra - deck[card] * 24
                return rating if rating >= threshold else -1
            if kind == "RELIC":
                rating = RELICS.get(sts.RELIC_NAMES[value - 1], 40)
                if screen == "SHOP" and rating < 70:
                    return -1
                return rating if screen != "REWARDS" else 150
            if kind == "CARD_REMOVE":
                return 88 if deck["Strike"] or deck["Defend"] else -1
            if kind == "MAP_NODE":
                return {"REST": 100, "ELITE": 12,
                        "SHOP": 80 if g[2] >= 155 else 5, "EVENT": 50 if g[22] >= 13 else 32,
                        "MONSTER": 43 if g[22] < 13 else 27}.get(sts.ROOM_NAMES[extra - 1], 60)
            if kind == "REST_OPTION":
                return {0: 100 if hp < (.88 if g[11] == 14 else .65) else 10, 1: 85, 3: 80, 4: 75, 5: 70}.get(i, 0)
            if kind == "NEOW_OPTION":
                return (3, 2, 1, 4)[i]
            if kind == "EVENT_OPTION":
                event = sts.EVENT_NAMES[g[9] - 1]
                preferred = EVENTS.get(event, 0)
                if event == "Shining Light" and hp < .55:
                    preferred = 1
                if event in ("Big Fish", "The Library"):
                    preferred = int(hp >= .65) if event == "Big Fish" else int(hp < .5)
                return 10 if i == preferred else -i
            if kind == "MATCH_CARD":
                first = g[29]
                if first >= 0 and value and choices[first, 1] == value:
                    return 10
                return 1 if not value else 0
            if kind == "POTION":
                return -1 if screen == "SHOP" else 120
            return {"GOLD": 160, "OPEN_CHEST": 100, "SINGING_BOWL": 1,
                    "SKIP": 0}.get(kind, -2)

        # Some repeatable events hide progress. Rotate on identical screens
        # so that a repeatable purchase or gamble eventually yields to leave.
        if self.floor != env.floor:
            self.floor = env.floor
            self.visits.clear()
        key = (screen, g[9], choices.tobytes(), tuple(options))
        ranked = sorted(options, key=score, reverse=True)
        action = ranked[self.visits[key] % len(ranked)]
        self.visits[key] += 1
        return action
