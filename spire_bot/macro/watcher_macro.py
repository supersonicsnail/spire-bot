"""Visible choices only. Higher scores win, zero means leave or skip."""
from collections import Counter
from functools import lru_cache
import json
import os

import sts_env as sts

from spire_bot.agents.base import block

CARDS = {
    "Rushdown": 104, "Mental Fortress": 103, "Tantrum": 106, "Fear No Evil": 103,
    "Inner Peace": 95, "Talk to the Hand": 106, "Vault": 102, "Scrawl": 105,
    "Empty Fist": 80, "Empty Mind": 91, "Flurry of Blows": 93, "Wallop": 101,
    "Cut Through Fate": 96, "Lesson Learned": 84, "Bowling Bash": 77,
    "Consecrate": 80, "Crescendo": 75, "Tranquility": 70, "Empty Body": 68,
    "Third Eye": 76, "Halt": 85, "Protect": 78, "Evaluate": 54,
    "Carve Reality": 80, "Reach Heaven": 59, "Wheel Kick": 92,
    "Sands of Time": 83, "Foresight": 86, "Like Water": 55,
    "Spirit Shield": 80, "Battle Hymn": 80, "Ragnarok": 80, "Brilliance": 60,
    "Crush Joints": 77, "Follow-Up": 73, "Devotion": 40, "Conclude": 81,
    "Worship": 34, "Prostrate": 46, "Pray": 33, "Apotheosis": 110,
    "Apparition": 99, "Sanctity": 78, "Meditate": 93, "Blasphemy": 65,
    "Omniscience": 70, "Wish": 48, "Deva Form": 57, "Indignation": 71,
    "Simmering Fury": 65, "Wave of the Hand": 77, "Deceive Reality": 84,
    "Wreath of Flame": 43, "Sash Whip": 71, "Weave": 60, "Just Lucky": 54,
    "Flying Sleeves": 61, "Establishment": 42, "Study": 47, "Swivel": 46,
    "Judgment": 62, "Master Reality": 32, "Signature Move": 45, "Alpha": 17,
    "Pressure Points": 15, "Collect": 40, "Fasting": 38,
    "Conjure Blade": 20, "Windmill Strike": 42, "Foreign Influence": 50,
    "Perseverance": 51, "Nirvana": 46,
    "Panacea": 50, "Panache": 66, "Hand of Greed": 86, "Finesse": 82,
    "Flash of Steel": 84, "Good Instincts": 70, "Dramatic Entrance": 73,
    "Trip": 82, "Blind": 76, "The Bomb": 48, "Bandage Up": 96, "Master of Strategy": 103,
}
UPGRADES = {name: 150 - i for i, name in enumerate((
    "Eruption", "Apotheosis", "Scrawl", "Vault", "Rushdown", "Mental Fortress",
    "Talk to the Hand", "Meditate", "Tantrum", "Foresight", "Omniscience",
    "Blasphemy", "Empty Mind", "Halt", "Wallop", "Cut Through Fate", "Inner Peace",
    "Third Eye", "Empty Fist", "Flurry of Blows", "Fear No Evil", "Vigilance",
    "Conclude", "Deceive Reality", "Wheel Kick", "Protect", "Sanctity",
))}
CORE = {"Mental Fortress", "Talk to the Hand", "Tantrum", "Rushdown", "Vault", "Scrawl"}
WRATH = {"Eruption", "Tantrum", "Indignation", "Crescendo", "Simmering Fury"}
CALM = {"Vigilance", "Fear No Evil", "Inner Peace", "Meditate", "Tranquility"}
EXITS = CALM | {"Empty Body", "Empty Mind", "Empty Fist"}
DRAW = {"Rushdown", "Scrawl", "Cut Through Fate", "Empty Mind", "Inner Peace", "Wheel Kick", "Sanctity"}
BLOCK = {"Mental Fortress", "Talk to the Hand", "Wallop", "Halt", "Deceive Reality", "Third Eye", "Protect",
         "Spirit Shield", "Sanctity", "Wave of the Hand", "Empty Body"}
AOE = {"Conclude", "Consecrate", "Bowling Bash", "Dramatic Entrance"}


# Tuned on development seeds 1-100. MACRO_PARAMS (JSON) overrides them for sweeps.
MP = dict(rest=.5, rest_boss=.72, elite_hp1=.55, elite_hp=.72, elite1=125, elite=108,
          pick=70, shop_pick=82, growth=.8, staple_cap=80, cap=88, remove=86)
MP.update(json.loads(os.environ.get("MACRO_PARAMS") or "{}"))

# Cards a Watcher deck keeps wanting past the opening floors: scaling, stance
# dancing, draw and AoE. Their pick threshold stays capped as the deck grows.
STAPLES = CORE | {
    "Ragnarok", "Empty Fist", "Cut Through Fate", "Foresight", "Halt", "Empty Mind",
    "Lesson Learned", "Wheel Kick", "Inner Peace", "Wallop", "Conclude", "Battle Hymn",
    "Fear No Evil", "Wave of the Hand", "Carve Reality", "Flurry of Blows", "Crush Joints",
    "Apotheosis", "Master of Strategy", "Meditate", "Omniscience", "Deva Form",
    "Spirit Shield", "Sands of Time", "Deceive Reality", "Bandage Up", "Hand of Greed",
    "Like Water", "Establishment", "Consecrate", "Bowling Bash", "Protect",
}
REMOVE_FIRST = 4
SCALING_CARDS = {"Mental Fortress", "Rushdown", "Talk to the Hand", "Foresight", "Deva Form",
                 "Like Water", "Battle Hymn", "Establishment", "Devotion", "Fasting"}


# Cheap filler that bloats Act 2-3 decks (and feeds Time Eater's clock): one copy is enough.
SINGLES = {"Flurry of Blows", "Consecrate", "Crush Joints"}


def card_score(card, upgraded, deck, shop=False, act=1):
    size = sum(deck.values())
    if act >= 2 and card in SINGLES and deck[card]:
        return -1
    score = CARDS.get(card, 0) + 6 * upgraded
    if act >= 2 and card == "Flurry of Blows":
        score -= 10
    for group, target in ((WRATH, 2), (CALM, 2), (EXITS, 3), (DRAW, 3), (BLOCK, 3), (AOE, 1)):
        if card in group:
            count = sum(deck[n] for n in group)
            score += 8 if count < target else -3
    if card in {"Carve Reality", "Wheel Kick", "Battle Hymn", "Ragnarok", "Flurry of Blows", "Crush Joints", "Empty Fist"}:
        score += 11 if size < 15 else 4
    if card == "Lesson Learned" and size > 22:
        score -= 10
    if card == "Omniscience" and (deck["Omniscience"] or deck["Ragnarok"]):
        score += 24
    if card in SCALING_CARDS and sum(deck[n] for n in SCALING_CARDS) < 3:
        score += 6
    score -= (6 if card in CORE else 14 if card in STAPLES else 23) * deck[card]
    # Grow slowly with deck size; staples keep a low cap so big decks do not starve.
    threshold = (MP["shop_pick"] if shop else MP["pick"]) + MP["growth"] * max(0, size - 14)
    threshold = min(threshold, MP["staple_cap"] if card in STAPLES else MP["cap"])
    return score if score >= threshold else -1


# One-based Bonus and Drawback IDs from game/Neow.h, with index zero unused.
# Bonus: 1 three cards, 2 rare card, 3 remove, 4 upgrade, 5 transform, 6 colorless,
# 7 three potions, 8 common relic, 9 +10% HP, 10 Neow's Lament, 11 100 gold,
# 12 colorless rare, 13 remove two, 14 rare relic, 15 three rares, 16 250 gold,
# 17 transform two, 18 +20% HP, 19 boss swap (gives up Pure Water).
BONUS = (0, 62, 58, 70, 74, 60, 45, 56, 80, 68, 84, 66, 55, 82, 90, 80, 84, 70, 80, 15)
# Drawback: 1 invalid, 2 none, 3 lose 10% max HP, 4 lose all gold, 5 curse,
# 6 take 30% damage, 7 lose starter relic.
DRAWBACK = (0, 0, 0, 10, 6, 40, 14, 30)
RELICS = {
    # Boss
    # Energy wins long boss fights. Runic Dome hides the intents the search reads.
    # Runic Pyramid keeps the whole hand for the stance dance; Sozu would waste every
    # potion saved for the bosses.
    "Violet Lotus": 100, "Runic Pyramid": 102, "Holy Water": 94,
    "Cursed Key": 90, "Slavers Collar": 89, "Fusion Hammer": 97,
    "Empty Cage": 64, "Astrolabe": 67, "Pandoras Box": 88, "Sozu": 66, "Black Star": 78,
    "Snecko Eye": -1, "Runic Dome": -1, "Velvet Choker": 45,
    "Coffee Dripper": 91, "Busted Crown": 55, "Ectoplasm": 80, "Philosophers Stone": 74,
    "Sacred Bark": 70, "Calling Bell": 52, "Tiny House": 62,
    # Common
    "Akabeko": 78, "Anchor": 90, "Ancient Tea Set": 70, "Art Of War": 66,
    "Bag Of Marbles": 92, "Bag Of Preparation": 85, "Blood Vial": 72, "Bronze Scales": 75,
    "Centennial Puzzle": 80, "Ceramic Fish": 45, "Dream Catcher": 55, "Happy Flower": 82,
    "Juzu Bracelet": 62, "Lantern": 80, "Maw Bank": 52, "Meal Ticket": 72, "Nunchaku": 84,
    "Oddly Smooth Stone": 75, "Omamori": 62, "Orichalcum": 86, "Pen Nib": 86,
    "Potion Belt": 72, "Preserved Insect": 96, "Regal Pillow": 72, "Smiling Mask": 72,
    "Strawberry": 76, "The Boot": 66, "Tiny Chest": 62, "Toy Ornithopter": 74,
    "Vajra": 76, "War Paint": 74, "Whetstone": 74, "Damaru": 82,
    # Uncommon
    "Blue Candle": 30, "Bottled Flame": 70, "Bottled Lightning": 72, "Bottled Tornado": 64,
    "Darkstone Periapt": 55, "Eternal Feather": 74, "Frozen Egg": 74, "Gremlin Horn": 78,
    "Horn Cleat": 89, "Ink Bottle": 78, "Kunai": 97, "Letter Opener": 84, "Matryoshka": 72,
    "Meat On The Bone": 90, "Mercury Hourglass": 81, "Molten Egg": 76, "Mummified Hand": 87,
    "Ornamental Fan": 84, "Pantograph": 82, "Pear": 76, "Question Card": 72,
    "Shuriken": 95, "Singing Bowl": 52, "Strike Dummy": 62, "Sundial": 84,
    "The Courier": 74, "Toxic Egg": 56, "White Beast Statue": 72, "Teardrop Locket": 101,
    "Duality": 85, "Paper Krane": 72, "Paper Phrog": 74, "Self Forming Clay": 62,
    "Ninja Scroll": 60,
    # Rare
    "Calipers": 86, "Captains Wheel": 80, "Dead Branch": 72, "Du Vu Doll": 50,
    "Fossilized Helix": 101, "Gambling Chip": 99, "Ginger": 72, "Girya": 72,
    "Ice Cream": 84, "Incense Burner": 95, "Lizard Tail": 92, "Mango": 80, "Old Coin": 62,
    "Peace Pipe": 66, "Pocketwatch": 80, "Prayer Wheel": 85, "Shovel": 56,
    "Stone Calendar": 82, "Thread And Needle": 88, "Torii": 90, "Tungsten Rod": 89,
    "Turnip": 62, "Unceasing Top": 76, "Wing Boots": 76, "Golden Eye": 80,
    "Bird Faced Urn": 74, "Cloak Clasp": 74, "Frozen Eye": 62, "Melange": 64,
    "Champion Belt": 40, "Charons Ashes": 40, "Tough Bandages": 40, "Tingsha": 40,
    "Wrist Blade": 40, "Magic Flower": 40, "Snecko Skull": 50, "Hand Drill": 44,
    "Emotion Chip": 30, "Hovering Kite": 30, "Inserter": 30, "The Specimen": 40,
    "Red Skull": 50, "Medical Kit": 62, "Toolbox": 62, "Brimstone": 30,
    # Shop
    "Cauldron": 66, "Chemical X": 60, "Clockwork Souvenir": 82, "Dollys Mirror": 76,
    "Lees Waffle": 82, "Membership Card": 88, "Orange Pellets": 80, "Orrery": 76,
    "Prismatic Shard": 50, "Sling Of Courage": 74, "Strange Spoon": 76, "The Abacus": 66,
    "Twisted Funnel": 40, "Runic Capacitor": 30,
}
USELESS_POTIONS = {"Essence Of Darkness", "Focus Potion", "Potion Of Capacity"}
EVENTS = {
    "Knowing Skull": 3, "Scrap Ooze": 1, "Dead Adventurer": 1,
    "The Ssssserpent": 1, "Vampires(?)": 2, "Winding Halls": 2, "Secret Portal": 1, "The Mausoleum": 1,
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
        curses = any(sts.CARD_FACTS[0, int(c)-1, 6] for c in block(obs, "deck")[:, 0] if c)
        key_upgrade = any(not up and UPGRADES.get(sts.CARD_NAMES[int(c)-1], 0) >= 145
                          for c, up in block(obs, "deck") if c)
        basics = deck["Strike"] + deck["Defend"]
        legal = env.mask().nonzero()[0].tolist()
        options = [a for a in legal if sts.ACT_CHOOSE <= a < sts.ACT_CONFIRM]
        if not options:
            return legal[0]

        rooms = block(obs, "map")
        strong = sum(deck[c] for c in CORE | AOE | {"Wallop", "Wheel Kick", "Battle Hymn"})
        # Act 1 elites snowball relics, gold and rares; later acts need a built deck.
        ready = (hp >= MP["elite_hp1"] if g[4] == 1 else hp >= MP["elite_hp"] and strong >= g[4] + 1)

        @lru_cache(None)
        def route(y, x, room):
            rating = {"REST": 140 if hp < .65 or key_upgrade else 101,
                      "ELITE": (MP["elite1"] if g[4] == 1 else MP["elite"]) if ready else -35,
                      "SHOP": 107 if g[2] >= 150 or (curses and g[2] >= 95) else 49 if g[2] >= 100 else 15,
                      "EVENT": 72 if g[22] >= 16 or g[4] > 1 else 33,
                      "MONSTER": 62 if g[22] < 16 and g[4] == 1 else 26}.get(sts.ROOM_NAMES[room-1], 50)
            if y >= 14:
                return rating
            edges = int(rooms[7*y+x, 1])
            return rating + .74 * max((route(y+1, nx, int(rooms[7*(y+1)+nx, 0]))
                                       for nx in range(max(x-1, 0), min(x+2, 7))
                                       if edges & (1 << (nx-x+1))), default=0)

        # Shop removals come before non-core buys while starters clog the deck.
        remove_cost = 0
        if screen == "SHOP":
            for a in options:
                row = choices[a - sts.ACT_CHOOSE]
                if sts.CHOICE_KINDS[row[0]] == "CARD_REMOVE":
                    remove_cost = int(row[3])
        reserve = bool(remove_cost) and basics >= REMOVE_FIRST and not curses

        def score(action):
            i = action - sts.ACT_CHOOSE
            kind, value, extra, price, _, _ = choices[i]
            kind = sts.CHOICE_KINDS[kind]
            if kind == "CARD":
                card = sts.CARD_NAMES[value - 1]
                quality = CARDS.get(card, 0)
                if screen == "CARD_SELECT":
                    # CardSelectScreenType in GameContext.h
                    if g[26] in (1, 2, 4, 8):
                        if sts.CARD_FACTS[0, value - 1, 6]:
                            return 150
                        return {"Defend": 95, "Strike": 110}.get(card, -quality) - extra * 10
                    if g[26] == 3:
                        return UPGRADES.get(card, quality)
                    if g[26] == 7:
                        return {"Foresight": 120, "Rushdown": 115, "Apotheosis": 130,
                                "Scrawl": 70, "Vault": 60}.get(card, quality)
                    if g[26] == 5:
                        return quality + 10 * (card in CORE) + extra * 5
                    return quality + extra * 5
                if screen == "SHOP":
                    if reserve and (card not in CORE or g[2] - price < remove_cost):
                        return -1
                    if card in CORE and remove_cost and g[2] - price >= remove_cost:
                        return 155  # a core card first when the removal stays affordable
                return card_score(card, extra, deck, screen == "SHOP", g[4])
            if kind == "RELIC":
                name = sts.RELIC_NAMES[value - 1]
                rating = RELICS.get(name, 40)
                if name in ("Pandoras Box", "Astrolabe", "Empty Cage") and basics < 3:
                    rating -= 45
                if name == "Pandoras Box" and basics >= 5:
                    rating += 12
                if name == "Fusion Hammer" and key_upgrade:
                    rating -= 22
                if screen == "SHOP" and rating < 70:
                    return -1
                return rating if screen != "REWARDS" else 150
            if kind == "CARD_REMOVE":
                return 145 if curses else 150 if basics >= REMOVE_FIRST else MP["remove"] if basics else -1
            if kind == "MAP_NODE":
                return route(g[11] + 1, value, extra)
            if kind == "REST_OPTION":
                # Smith unless HP is genuinely unsafe; top up before the boss.
                return {0: 100 if hp < (MP["rest_boss"] if g[11] == 14 else MP["rest"]) else 10,
                        1: 85, 3: 80, 4: 75, 5: 70}.get(i, 0)
            if kind == "NEOW_OPTION":
                return BONUS[value] - DRAWBACK[extra]
            if kind == "EVENT_OPTION":
                event = sts.EVENT_NAMES[g[9] - 1]
                preferred = EVENTS.get(event, 0)
                if event == "The Cleric":
                    preferred = 0 if hp < .6 else 1 if g[2] >= 50 and (curses or basics) else 2
                if event == "Augmenter":
                    preferred = 1 if basics >= 2 else 2
                if event == "Masked Bandits":
                    preferred = int(hp > .66 or g[2] > 200)
                if event in ("World of Goop", "Mysterious Sphere"):
                    preferred = int(hp < (.9 if event == "Mysterious Sphere" else .55))
                if event == "Living Wall" and not curses and key_upgrade:
                    preferred = 2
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
                potion = sts.POTION_NAMES[value - 1]
                if potion in USELESS_POTIONS:
                    return -1  # orb potions do nothing for the Watcher
                if screen != "SHOP":
                    return 120
                if all(g[17:17 + g[16]]) or reserve:
                    return -1
                upcoming = block(obs, "map")[7 * (g[11] + 1):7 * (g[11] + 3), 0]
                danger = g[11] >= 12 or sts.ROOM_NAMES.index("ELITE") + 1 in upcoming
                if potion in {"Fairy Potion", "Ghost In A Jar", "Ambrosia", "Fruit Juice"}:
                    return 96 if danger else 74
                if potion in {"Fire Potion", "Explosive Potion", "Block Potion", "Duplication Potion",
                              "Weak Potion", "Power Potion", "Strength Potion", "Cultist Potion",
                              "Heart Of Iron", "Distilled Chaos", "Liquid Bronze", "Essence Of Steel",
                              "Dexterity Potion", "Ancient Potion", "Regen Potion", "Energy Potion"}:
                    return 72 if danger else 66
                return -1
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
