"""Fair Watcher combat features from the public sts_env v3 observation (feature v3).

Only the live observation and the legal mask are read. Nothing here clones or
steps the simulator, reads draw-pile order (the observation sorts the pile, so
only its public contents are used, as counts) or peeks past End Turn. Every
projection below is arithmetic on visible numbers: card text, statuses,
intents and relics. The planner's public board evaluator is applied to the
current board and, per candidate, to an arithmetic projection of the board
after that one move (damage, block, stance, energy, debuffs, powers) - never
to a simulated or revealed board.

Layout:
  state  = [monster ids x5 (embedded by the model) | floats]
  action = [card id, potion id (embedded by the model) | floats]
Rows follow ascending legal action IDs.
"""

import math

import numpy as np
import sts_env as sim

from .layout import END_TURN_COL, STATE_ROOM_COLS, N_ACTION_IDS, N_CARD_IDS, N_MONSTER_IDS, N_POTION_IDS, N_STATE_IDS
from spire_bot.search.evaluator import (
    EXITS, FEAR_NO_EVIL, FEATURES as EVAL_FEATURES, W as EVAL_W, features as eval_features,
    hyper_beam_next, incoming_damage, intent, phase_one, threat, wrath_risk,
)

if sim.OBS_VERSION != 3:
    raise RuntimeError("Expected sts_env observation layout v3")

# ---------------------------------------------------------------- layout
PLAYER = sim.OBS_LAYOUT["player"][0]
CLASS = sim.OBS_LAYOUT["class"][0]
MON, N_MON, MON_W = sim.OBS_LAYOUT["monsters"]
HAND, N_HAND, HAND_W = sim.OBS_LAYOUT["hand"]
DRAW = sim.OBS_LAYOUT["draw"][0]
DISCARD = sim.OBS_LAYOUT["discard"][0]
EXHAUST = sim.OBS_LAYOUT["exhaust"][0]
RELICS, N_RELICS, _ = sim.OBS_LAYOUT["relics"]
RETAIN = CLASS + sim.CLASS_RETAIN
if (N_CARD_IDS, N_POTION_IDS, N_MONSTER_IDS, N_STATE_IDS) != (
        len(sim.CARD_NAMES) + 1, len(sim.POTION_NAMES) + 1, len(sim.MONSTER_NAMES) + 1, N_MON):
    raise RuntimeError("spire_bot.ml.layout does not match sts_env")
NEUTRAL, CALM, WRATH, DIVINITY = range(4)
STANCE_MULT = np.array([1., 1., 2., 3.], np.float32)

# ---------------------------------------------------------------- statuses
_PLAYER_STATUS = {  # name: scale
    "STRENGTH": 5, "DEXTERITY": 5, "VIGOR": 10, "WEAK": 3, "FRAIL": 3, "VULNERABLE": 3,
    "MANTRA": 10, "BATTLE_HYMN": 2, "FORESIGHT": 4, "DEVA": 2, "LIKE_WATER": 7,
    "ESTABLISHMENT": 2, "FASTING": 4, "DEVOTION": 4, "BLASPHEMER": 1, "BUFFER": 2,
    "METALLICIZE": 6, "PLATED_ARMOR": 6, "ENERGIZED": 3, "NEXT_TURN_BLOCK": 15,
    "DOUBLE_DAMAGE": 1, "FREE_ATTACK_POWER": 2, "DRAW_CARD_NEXT_TURN": 4, "NO_DRAW": 1,
    "WAVE_OF_THE_HAND": 3, "ARTIFACT": 2, "WRATH_NEXT_TURN": 1, "INTANGIBLE": 1,
    "PEN_NIB": 1, "NO_BLOCK": 2, "ENTANGLED": 1, "CONFUSED": 1, "HEX": 1,
    "DRAW_REDUCTION": 1, "MASTER_REALITY": 1, "OMEGA": 50, "THORNS": 5, "REGEN": 5,
    "RITUAL": 3, "LOSE_STRENGTH": 5, "LOSE_DEXTERITY": 5, "CONSTRICTED": 10,
    "DUPLICATION": 1, "EQUILIBRIUM": 2, "BLUR": 2,
}
_PS_IDX = np.array([PLAYER + sim.N_PLAYER_BASE + sim.PLAYER_STATUS_NAMES.index(k)
                    for k in _PLAYER_STATUS])
_PS_SCALE = np.array(list(_PLAYER_STATUS.values()), np.float32)


def _ps(name):
    return PLAYER + sim.N_PLAYER_BASE + sim.PLAYER_STATUS_NAMES.index(name)


P_STR, P_DEX, P_VIGOR, P_WEAK, P_FRAIL = map(_ps, ("STRENGTH", "DEXTERITY", "VIGOR", "WEAK", "FRAIL"))
P_DOUBLE, P_PEN, P_MANTRA, P_BLASPHEMER = map(_ps, ("DOUBLE_DAMAGE", "PEN_NIB", "MANTRA", "BLASPHEMER"))
P_METAL, P_PLATED, P_WATER, P_NO_BLOCK = map(_ps, ("METALLICIZE", "PLATED_ARMOR", "LIKE_WATER", "NO_BLOCK"))
P_FREE_ATTACK, P_INTANGIBLE = _ps("FREE_ATTACK_POWER"), _ps("INTANGIBLE")
P_DUPLICATION = _ps("DUPLICATION")

_MONSTER_STATUS = {
    "BLOCK_RETURN": 5, "VULNERABLE": 3, "WEAK": 3, "STRENGTH": 5, "ARTIFACT": 2,
    "CURL_UP": 10, "THORNS": 3, "ENRAGE": 3, "ANGRY": 3, "TIME_WARP": 12, "CURIOSITY": 1,
    "INTANGIBLE": 1, "RITUAL": 3, "MODE_SHIFT": 20, "MINION": 1, "METALLICIZE": 8,
    "PLATED_ARMOR": 8, "REGEN": 5, "MALLEABLE": 5, "SHARP_HIDE": 3, "SPORE_CLOUD": 2,
    "FLIGHT": 3, "INVINCIBLE": 300, "BEAT_OF_DEATH": 2, "ASLEEP": 1, "BARRICADE": 1,
    "REACTIVE": 1, "FADING": 5, "SHIFTING": 1, "STASIS": 1, "MINION_LEADER": 1,
    "POISON": 10, "MARK": 10, "SLOW": 10, "GENERIC_STRENGTH_UP": 3, "REGROW": 1,
    "PAINFUL_STABS": 1, "THIEVERY": 15,
}
_MS_OFF = np.array([sim.MONSTER_BASE + sim.MONSTER_STATUS_NAMES.index(k) for k in _MONSTER_STATUS])
_MS_SCALE = np.array(list(_MONSTER_STATUS.values()), np.float32)


def _ms(name):
    return sim.MONSTER_BASE + sim.MONSTER_STATUS_NAMES.index(name)


M_VULN, M_WEAK, M_STR, M_ART = map(_ms, ("VULNERABLE", "WEAK", "STRENGTH", "ARTIFACT"))
M_BLOCK_RETURN, M_INTANGIBLE, M_MINION = map(_ms, ("BLOCK_RETURN", "INTANGIBLE", "MINION"))
M_TIME_WARP, M_CURIOSITY, M_CURL = map(_ms, ("TIME_WARP", "CURIOSITY", "CURL_UP"))

_MONSTER = {n: sim.MONSTER_NAMES.index(n) + 1 for n in sim.MONSTER_NAMES}
_BOSS_MONSTERS = {_MONSTER[n] for n in (
    "THE_GUARDIAN", "HEXAGHOST", "SLIME_BOSS", "THE_CHAMP", "BRONZE_AUTOMATON", "THE_COLLECTOR",
    "AWAKENED_ONE", "TIME_EATER", "DONU", "DECA")}
DONU = _MONSTER["DONU"]
_MINION_IDS = {_MONSTER[n] for n in (
    "TORCH_HEAD", "BRONZE_ORB", "DAGGER", "MAD_GREMLIN", "SNEAKY_GREMLIN", "FAT_GREMLIN",
    "SHIELD_GREMLIN", "GREMLIN_WIZARD")}
_INTENTS = np.eye(len(sim.INTENT_NAMES) + 1, dtype=np.float32)[:, 1:]
_ATTACK_INTENTS = {sim.INTENT_NAMES.index(n) + 1 for n in sim.INTENT_NAMES if n.startswith("ATTACK")}

# ---------------------------------------------------------------- cards
_F = {n: i for i, n in enumerate(sim.CARD_FACT_NAMES)}
_CF = np.zeros((2, N_CARD_IDS, len(sim.CARD_FACT_NAMES)), np.float32)
_CF[:, 1:] = sim.CARD_FACTS
_CARD_FACTS = {  # fact: scale, as a candidate's card description
    "damage": 15, "cost": 3, "x_cost": 1, "attack": 1, "skill": 1, "power": 1, "curse": 1,
    "status": 1, "targets_enemy": 1, "exhaust": 1, "ethereal": 1, "retain": 1, "hits": 3,
    "aoe": 1, "random_target": 1, "block": 12, "draw": 3, "energy": 3, "scry": 3,
    "calm": 1, "wrath": 1, "divinity": 1, "exit_stance": 1, "magic": 10, "special": 1,
    "self_Mantra": 5, "enemy_Vulnerable": 2, "enemy_Weak": 2, "self_Strength": 2,
    "self_Dexterity": 2, "self_DrawCardNextTurn": 3, "card_to_hand": 1, "card_to_draw": 1,
    "rare": 1, "uncommon": 1, "basic": 1,
}
_CARD_DESC = (_CF[:, :, [_F[k] for k in _CARD_FACTS]] / np.array(list(_CARD_FACTS.values()), np.float32))
_HAND_FACTS = [_F[k] for k in ("attack", "skill", "power", "curse", "status", "damage", "block",
                               "draw", "calm", "wrath", "exit_stance", "retain", "exhaust",
                               "self_Mantra", "aoe", "energy")]
_HAND_SCALE = np.array([5, 5, 3, 3, 3, 40, 30, 5, 2, 2, 2, 3, 3, 5, 2, 3], np.float32)


def _ids(*names):
    out = np.zeros(N_CARD_IDS, bool)
    for n in names:
        out[sim.CARD_NAMES.index(n) + 1] = True
    return out


_IS_EXIT = np.zeros(N_CARD_IDS, bool)
_IS_EXIT[1:] = EXITS
_IS_CALM_ENTRY = (_CF[0, :, _F["calm"]] > 0) | _ids("Fear No Evil", "Inner Peace")
_IS_WRATH_ENTRY = _CF[0, :, _F["wrath"]] > 0
_IS_DIV_ENTRY = _CF[0, :, _F["divinity"]] > 0
_IS_EMPTY = _CF[0, :, _F["exit_stance"]] > 0
_FEAR = sim.CARD_NAMES.index("Fear No Evil") + 1
_INNER_PEACE = sim.CARD_NAMES.index("Inner Peace") + 1
_HALT, _JUDGMENT, _WALLOP = (sim.CARD_NAMES.index(n) + 1 for n in ("Halt", "Judgment", "Wallop"))
_SPIRIT_SHIELD, _BOWLING, _BLASPHEMY = (sim.CARD_NAMES.index(n) + 1 for n in (
    "Spirit Shield", "Bowling Bash", "Blasphemy"))
_PRESSURE, _INDIGNATION = (sim.CARD_NAMES.index(n) + 1 for n in ("Pressure Points", "Indignation"))
_TURN_ENDERS = _ids("Conclude", "Vault", "Meditate")
assert FEAR_NO_EVIL + 1 == _FEAR

# ---------------------------------------------------------------- relics, potions
_RELIC_LIST = (
    "Violet Lotus", "Runic Pyramid", "Pen Nib", "Damaru", "Duality", "Teardrop Locket",
    "Mummified Hand", "Strange Spoon", "Dead Branch", "Ice Cream", "Kunai", "Shuriken",
    "Ornamental Fan", "Nunchaku", "Letter Opener", "Orichalcum", "Anchor", "Horn Cleat",
    "Bronze Scales", "Torii", "Tungsten Rod", "Fossilized Helix", "Lantern", "Bag Of Preparation",
    "Happy Flower", "Ink Bottle", "Velvet Choker", "Sozu", "Snecko Eye", "Runic Dome",
    "Philosophers Stone", "Ectoplasm", "Busted Crown", "Coffee Dripper", "Fusion Hammer",
    "Mark Of Pain", "Calipers", "Golden Eye", "Melange", "Holy Water", "Gremlin Horn",
    "Art Of War", "Pocketwatch", "Incense Burner", "Thread And Needle", "Lizard Tail",
    "Champion Belt", "Odd Mushroom", "Vajra", "Oddly Smooth Stone", "Akabeko", "Bag Of Marbles",
    "Red Mask", "Captains Wheel", "Stone Calendar", "Unceasing Top", "Sacred Bark", "Cursed Key",
    "Gambling Chip", "Toy Ornithopter", "Charons Ashes", "Paper Phrog", "Bird Faced Urn",
    "Mercury Hourglass", "Meat On The Bone", "Sundial", "Ginger", "Turnip", "Frozen Eye",
)
_RELIC_COL = np.full(len(sim.RELIC_NAMES) + 2, -1)
for _i, _n in enumerate(_RELIC_LIST):
    _RELIC_COL[sim.RELIC_NAMES.index(_n) + 1] = _i
VIOLET_LOTUS = sim.RELIC_NAMES.index("Violet Lotus") + 1
SACRED_BARK = sim.RELIC_NAMES.index("Sacred Bark") + 1
_PF = {n: i for i, n in enumerate(sim.POTION_FACT_NAMES)}
_POTION_FACTS = {"potency": 20, "targeted": 1, "thrown": 1, "aoe": 1, "block": 12, "draw": 3,
                 "energy": 2, "heal": 20, "calm": 1, "wrath": 1, "divinity": 1, "enemy_Weak": 3,
                 "enemy_Vulnerable": 3, "enemy_Poison": 6, "self_Strength": 2,
                 "self_Dexterity": 2, "self_IntangiblePlayer": 1, "rare": 1, "uncommon": 1,
                 "special": 1, "card_to_hand": 1, "self_Metallicize": 4, "self_Regen": 5}
_POT = np.zeros((N_POTION_IDS, len(_POTION_FACTS)), np.float32)  # by observation id
_POT[1:] = sim.POTION_FACTS[:, [_PF[k] for k in _POTION_FACTS]] / np.array(
    list(_POTION_FACTS.values()), np.float32)
_POT_RAW = np.zeros((N_POTION_IDS, len(sim.POTION_FACT_NAMES)), np.float32)
_POT_RAW[1:] = sim.POTION_FACTS


def _potion_set(*names):
    return {sim.POTION_NAMES.index(n) + 1 for n in names}


# Public potion categories (mirrors the planner's sets, by name only).
_LIVE = _potion_set("Power Potion", "Attack Potion", "Skill Potion", "Colorless Potion",
                    "Entropic Brew", "Swift Potion", "Liquid Memories", "Stance Potion",
                    "Distilled Chaos", "Gamblers Brew", "Snecko Oil", "Elixir Potion")
_INERT = _potion_set("Essence Of Darkness", "Focus Potion", "Potion Of Capacity", "Fairy Potion")
_ANSWERS = _potion_set("Weak Potion", "Dexterity Potion", "Stance Potion", "Block Potion",
                       "Ghost In A Jar", "Essence Of Steel")
_RARE = _potion_set("Ambrosia", "Ghost In A Jar", "Duplication Potion", "Cultist Potion",
                    "Essence Of Steel", "Heart Of Iron", "Snecko Oil", "Distilled Chaos")
_DAMAGE_POTIONS = _potion_set("Fire Potion", "Explosive Potion")
FAIRY = sim.POTION_NAMES.index("Fairy Potion") + 1
_ROOMS = [sim.ROOM_NAMES.index(n) + 1 for n in ("MONSTER", "ELITE", "BOSS")]

# ---------------------------------------------------------------- sizes
_E = 16 + len(_INTENTS[0]) + len(_MONSTER_STATUS)   # per-enemy block width
STATE_DIM = (N_STATE_IDS + 31 + len(_PLAYER_STATUS) + 14 + 22 + len(_HAND_FACTS) + 10
             + len(_RELIC_LIST) + N_POTION_IDS + N_MON * _E + len(EVAL_FEATURES) + 1 + 11)
_TYPE = 6
_TARGET = 5 + 16
_TACT = 31
_POTW = len(_POTION_FACTS) + 9
_ENDW = 16
_CARDW = _CARD_DESC.shape[-1] + 8
_PROJ = 2 + len(EVAL_FEATURES)
ACTION_DIM = N_ACTION_IDS + _TYPE + _CARDW + _TARGET + _TACT + _POTW + _ENDW + _PROJ
_O_TYPE = N_ACTION_IDS
_O_CARD = _O_TYPE + _TYPE
_O_TARGET = _O_CARD + _CARDW
_O_TACT = _O_TARGET + _TARGET
_O_POT = _O_TACT + _TACT
_O_END = _O_POT + _POTW
_O_PROJ = _O_END + _ENDW
assert _O_TYPE + 3 == END_TURN_COL and STATE_ROOM_COLS[0] == N_STATE_IDS + 14


_MON_STATUS_IDX = (MON + MON_W * np.arange(N_MON))[:, None] + _MS_OFF[None, :]
_EYE4 = [[float(i == j) for j in range(4)] for i in range(4)]
_INTENT_ROWS = _INTENTS.tolist()
_N_INTENTS = len(_INTENTS[0])
_IS_EXIT_L, _IS_WRATH_L = _IS_EXIT.tolist(), _IS_WRATH_ENTRY.tolist()
_IS_CALM_L, _IS_DIV_L, _IS_EMPTY_L = _IS_CALM_ENTRY.tolist(), _IS_DIV_ENTRY.tolist(), _IS_EMPTY.tolist()
_ENDER_L = _TURN_ENDERS.tolist()
_ATTACK_L = (_CF[0, :, _F["attack"]] > 0).tolist()
_BLOCKC_L = (_CF[0, :, _F["block"]] > 0).tolist()
_JUNK_L = ((_CF[0, :, _F["curse"]] + _CF[0, :, _F["status"]]) > 0).tolist()
_MARK = sim.MONSTER_BASE + sim.MONSTER_STATUS_NAMES.index("MARK")
_FI = {k: _F[k] for k in ("attack", "damage", "hits", "aoe", "random_target", "block", "magic",
                          "self_Mantra", "power", "energy", "draw", "enemy_Weak", "retain",
                          "curse", "status", "self_Strength", "self_Dexterity", "enemy_Vulnerable")}
_EW = list(map(float, EVAL_W))
_AWAKENED, _AUTOMATON, _CHAMP, _COLLECTOR, _TIME_EATER, _DECA = (_MONSTER[n] for n in (
    "AWAKENED_ONE", "BRONZE_AUTOMATON", "THE_CHAMP", "THE_COLLECTOR", "TIME_EATER", "DECA"))
_POWER_SLOT = {sim.CARD_NAMES.index(card) + 1: slot for card, slot in (
    ("Like Water", _ps("LIKE_WATER")), ("Devotion", _ps("DEVOTION")), ("Battle Hymn", _ps("BATTLE_HYMN")),
    ("Foresight", _ps("FORESIGHT")), ("Establishment", _ps("ESTABLISHMENT")), ("Deva Form", _ps("DEVA")),
    ("Wave of the Hand", _ps("WAVE_OF_THE_HAND")), ("Fasting", _ps("FASTING")),
    ("Master Reality", _ps("MASTER_REALITY")), ("Mental Fortress", CLASS + 62), ("Rushdown", CLASS + 63))}


def _block(obs, name):
    start, rows, width = sim.OBS_LAYOUT[name]
    return obs[start:start + rows * width].reshape(rows, width)


def _pile(ol, start):
    out = []
    for j in range(start, start + 128, 2):
        if not ol[j]:
            break
        out.append(int(ol[j]))
    return out


class _Board:
    """Visible combat quantities shared by state and candidate features.

    Small arrays (at most 10 cards, 5 enemies) are Python lists for speed.
    """

    def __init__(self, obs):
        self.obs = obs
        o = self.ol = obs.tolist()
        self.hp, self.max_hp = o[0], max(1., o[1])
        self.block, self.energy = o[PLAYER + 2], o[PLAYER + 3]
        self.turn, self.n_hand, self.n_draw = o[PLAYER + 4], int(o[PLAYER + 5]), o[PLAYER + 6]
        self.stance = int(o[CLASS + 1])
        self.mf, self.rushdown = o[CLASS + 62], o[CLASS + 63]
        self.strength, self.dex = o[P_STR], o[P_DEX]
        self.vigor, self.weak, self.frail = o[P_VIGOR], o[P_WEAK] > 0, o[P_FRAIL] > 0
        self.mantra = o[P_MANTRA]
        self.no_block = o[P_NO_BLOCK] > 0
        self.passive = o[P_METAL] + o[P_PLATED]
        self.water = o[P_WATER]
        self.relics = [int(r) for r in o[RELICS:RELICS + 2 * N_RELICS:2] if r]
        self.lotus = float(VIOLET_LOTUS in self.relics)
        self.room = int(o[8])
        self.rows = rows = [o[MON + MON_W * i:MON + MON_W * (i + 1)] for i in range(N_MON)]
        self.alive = [m[0] > 0 and not m[4] and not m[5] for m in rows]
        self.targetable = [a and m[6] > 0 for a, m in zip(self.alive, rows)]
        self.any_target = any(self.targetable)
        self.per_hit, self.hits = [0.] * N_MON, [0.] * N_MON
        for i in range(N_MON):
            if self.alive[i]:
                self.per_hit[i], self.hits[i] = intent(o, MON + MON_W * i)
        self.incoming = [d * h for d, h in zip(self.per_hit, self.hits)]  # shown: stance included
        self.total_in = sum(self.incoming)
        self.unblocked = float(incoming_damage(o))
        self.ehp = [m[1] if a else 0. for m, a in zip(rows, self.alive)]
        self.eblock = [m[3] if a else 0. for m, a in zip(rows, self.alive)]
        self.vuln = [m[M_VULN] > 0 for m in rows]
        self.intangible = [m[M_INTANGIBLE] > 0 for m in rows]
        n = self.n_hand
        hand = [o[HAND + HAND_W * h:HAND + HAND_W * (h + 1)] for h in range(n)]
        self.hand = hand
        self.ids = [int(c[0]) for c in hand]
        self.up = [int(c[1] > 0) for c in hand]
        self.cost = [max(0., c[2]) for c in hand]
        self.playable = [c[3] > 0 for c in hand]
        self.targeted = [c[4] > 0 for c in hand]
        self.facts_np = _CF[self.up, self.ids] if n else np.zeros((0, _CF.shape[-1]), np.float32)
        self.facts = [{k: row[i] for k, i in _FI.items()} for row in self.facts_np.tolist()]
        self.affordable = [p and c <= self.energy for p, c in zip(self.playable, self.cost)]
        self.warp = max([m[M_TIME_WARP] for m, a in zip(rows, self.alive) if a], default=0.)
        self.curiosity = bool(phase_one(o))
        self.free_attack = o[P_FREE_ATTACK] > 0
        self.eval_before = eval_features(o)
        self._card_math()

    def _card_math(self):
        """Exact per-card damage per target and block from visible modifiers."""
        mult = STANCE_MULT[self.stance] * (.75 if self.weak else 1.)
        if self.ol[P_DOUBLE]:
            mult *= 2
        if self.ol[P_PEN]:
            mult *= 2
        n_alive = max(1, sum(self.alive))
        frail = .75 if self.frail else 1.
        self.dmg, self.card_hits, self.block_gain, self.stance_after = [], [], [], []
        for h, (cid, up, f) in enumerate(zip(self.ids, self.up, self.facts)):
            hits = n_alive if cid == _BOWLING else max(1., f["hits"])
            raw = max(0., (f["damage"] + self.strength + self.vigor) * mult) \
                if f["attack"] > 0 and f["damage"] > 0 else 0.
            per = []
            for t in range(N_MON):
                d = math.floor(raw * (1.5 if self.vuln[t] else 1.))
                per.append((min(d, 1) if self.intangible[t] else d) * hits)
            self.dmg.append(per)
            self.card_hits.append(hits)
            gain = 0.
            if f["block"] > 0:
                gain = math.floor(max(0., f["block"] + self.dex) * frail)
            if cid == _HALT:  # 3 (4) Block, plus 9 (14) in Wrath: one Dexterity-modified gain
                gain = math.floor(max(0., 3 + up + (9 + 5 * up if self.stance == WRATH else 0) + self.dex) * frail)
            elif cid == _SPIRIT_SHIELD:
                gain = f["magic"] * max(0, self.n_hand - 1)
            self.block_gain.append(0. if self.no_block else gain)
            st = self.stance
            if _IS_EMPTY_L[cid]:
                st = NEUTRAL
            if _IS_CALM_L[cid] and cid not in (_FEAR, _INNER_PEACE):
                st = CALM
            if cid == _INNER_PEACE and self.stance != CALM:
                st = CALM
            if _IS_WRATH_L[cid] or (cid == _INDIGNATION and self.stance != WRATH):
                st = WRATH
            if _IS_DIV_L[cid] or (f["self_Mantra"] > 0 and self.mantra + f["self_Mantra"] >= 10):
                st = DIVINITY
            self.stance_after.append(st)
        self.best = [max(d) if d else 0. for d in self.dmg]
        self.aoe = [f["aoe"] > 0 for f in self.facts]
        self.random = [f["random_target"] > 0 for f in self.facts]
        # Greedy lethal: known affordable attacks, by damage per energy, on one pool of HP.
        total = sum(hp + bl for hp, bl, ok in zip(self.ehp, self.eblock, self.targetable) if ok)
        n_t = sum(self.targetable)
        order = sorted(range(self.n_hand), key=lambda c: -self.best[c] / max(.5, self.cost[c]))
        energy, dealt = self.energy, 0.
        for c in order:
            if self.playable[c] and self.best[c] > 0 and self.cost[c] <= energy:
                energy -= self.cost[c]
                dealt += self.best[c] * (n_t if self.aoe[c] else 1)
        self.greedy_damage = dealt
        self.lethal_in_hand = bool(total > 0 and dealt >= total)

    def stance_incoming(self, stance, killed=(), weakened=-1):
        """Visible incoming after a stance change, kills and a fresh Weak."""
        total = 0.
        for i in range(N_MON):
            if not self.incoming[i] or i in killed:
                continue
            per = self.per_hit[i]
            if self.stance == WRATH and stance != WRATH:
                per = math.floor(per / 2)
            elif stance == WRATH and self.stance != WRATH:
                per = per * 2
            if i == weakened:
                per = math.floor(per * .75)
            total += per * self.hits[i]
        return total

    def unblocked_after(self, incoming, block, stance):
        guard = block + self.passive + (self.water if stance == CALM else 0)
        return max(0., incoming - guard)


def _state(b):
    o, ol = b.obs, b.ol
    discard, exhaust, draw = _pile(ol, DISCARD), _pile(ol, EXHAUST), _pile(ol, DRAW)
    potions = [int(p) for p in ol[17:22]]
    belt = [p for p in potions if p]
    retained = sum(ol[RETAIN:RETAIN + 10])
    act = int(ol[4])
    head = [
        b.hp / 80, b.max_hp / 80, b.hp / b.max_hp, b.block / 30, b.energy / 5, b.turn / 10,
        b.n_hand / 10, b.n_draw / 30, len(discard) / 30, len(exhaust) / 20, ol[3] / 55,
        float(act == 1), float(act == 2), float(act == 3),
        *[float(b.room == r) for r in _ROOMS], *_EYE4[b.stance],
        b.mf / 6, b.rushdown / 2, retained / 5, b.mantra / 10,
        len(belt) / 5, ol[16] / 5, float(FAIRY in belt), b.lotus, b.warp / 12, float(b.curiosity),
    ]
    risk = wrath_risk(ol) if b.stance == WRATH else 0.
    calm_in = b.stance_incoming(NEUTRAL) if b.stance == WRATH else b.total_in
    alive = sum(b.alive)
    danger = [
        b.total_in / 40, b.unblocked / 40, float(b.unblocked >= b.hp), b.unblocked / max(1., b.hp),
        calm_in / 40, threat(ol) / 40, risk, float(b.total_in > 0), alive / 5,
        sum(b.ehp) / 200, sum(b.eblock) / 40, b.passive / 10,
        float(b.lethal_in_hand), b.greedy_damage / 60,
    ]
    ids, aff, facts = b.ids, b.affordable, b.facts
    hand = [
        sum(b.playable) / 10, sum(aff) / 10, sum(c for c, a in zip(b.cost, aff) if a) / 6,
        sum(_IS_EXIT_L[i] and a for i, a in zip(ids, aff)) / 2, sum(_IS_EXIT_L[i] for i in ids) / 2,
        sum(_IS_WRATH_L[i] and a for i, a in zip(ids, aff)) / 2,
        sum(_IS_CALM_L[i] and a for i, a in zip(ids, aff)) / 2, float(sum(_IS_DIV_L[i] for i in ids)),
        sum(d for d, a in zip(b.best, aff) if a) / 50, max(b.best, default=0.) / 40,
        sum(g for g, a in zip(b.block_gain, aff) if a) / 30,
        float(sum(_ENDER_L[i] for i in ids)), float(ids.count(_BLASPHEMY)),
        sum(f["power"] > 0 for f in facts) / 3, sum(f["curse"] + f["status"] > 0 for f in facts) / 3,
        float(b.free_attack), float(ol[P_BLASPHEMER] > 0), sum(f["retain"] > 0 for f in facts) / 3,
        float(ol[P_DUPLICATION] > 0), float(ol[P_INTANGIBLE] > 0), float(b.no_block), float(b.energy == 0),
    ]
    exits_draw = sum(_IS_EXIT_L[i] for i in draw)
    p_miss = 1.
    for k in range(min(5, len(draw))):
        p_miss *= max(0., (len(draw) - exits_draw - k) / (len(draw) - k))
    piles = [
        exits_draw / 3, sum(_IS_EXIT_L[i] for i in discard) / 3, 1 - p_miss if draw else 0.,
        sum(_IS_WRATH_L[i] for i in draw) / 3, sum(_ATTACK_L[i] for i in draw) / 15,
        sum(_BLOCKC_L[i] for i in draw) / 15, sum(_ENDER_L[i] for i in draw) / 2,
        sum(_JUNK_L[i] for i in draw) / 5, sum(_IS_WRATH_L[i] for i in discard) / 3,
        sum(_ATTACK_L[i] for i in discard) / 15,
    ]
    relics = [0.] * len(_RELIC_LIST)
    for r in b.relics:
        col = _RELIC_COL[r]
        if col >= 0:
            relics[col] = 1.
    potion_belt = [0.] * N_POTION_IDS
    for p in belt:
        potion_belt[p] += 1.
    lowest = -1
    if b.any_target:
        lowest = min((i for i in range(N_MON) if b.targetable[i]), key=lambda i: b.ehp[i] + b.eblock[i])
    enemies = []
    zero = [0.] * (16 + _N_INTENTS)
    for i, m in enumerate(b.rows):
        if not m[0]:
            enemies.extend(zero)
            continue
        mid = int(m[0])
        enemies.extend((
            float(b.alive[i]), float(b.targetable[i]), float(m[5] > 0 and not m[4]), m[1] / 100,
            m[2] / 200, m[1] / max(1., m[2]), m[3] / 30, b.per_hit[i] / 30, b.hits[i] / 5,
            b.incoming[i] / 40, float(int(m[7]) in _ATTACK_INTENTS and b.incoming[i] > 0),
            float(mid in _MINION_IDS or m[M_MINION] > 0), float(mid in _BOSS_MONSTERS),
            float(mid == DONU), float(i == lowest), float(b.alive[i] and m[M_CURIOSITY] > 0),
        ))
        enemies.extend(_INTENT_ROWS[int(m[7])])
    floats = np.array([r[0] for r in b.rows] + head, np.float32)
    rest = np.array(danger + hand + piles + relics + potion_belt, np.float32)
    pooled = (b.facts_np[:, _HAND_FACTS].sum(0) / _HAND_SCALE if b.n_hand
              else np.zeros(len(_HAND_FACTS), np.float32))
    enemy = np.array(enemies, np.float32).reshape(N_MON, 16 + _N_INTENTS)
    enemy = np.concatenate((enemy, o[_MON_STATUS_IDX] / _MS_SCALE), 1)
    enemy[[not m[0] for m in b.rows]] = 0
    weighted = [w * x for w, x in zip(_EW, b.eval_before)]
    alive_ids = [int(m[0]) for m, a in zip(b.rows, b.alive) if a]
    automaton = _AUTOMATON in alive_ids
    cycle = int(b.turn) % 6
    boss = [
        *[float(automaton and cycle == k) for k in range(6)],
        float(any(hyper_beam_next(ol, MON + MON_W * i) for i in range(N_MON) if b.alive[i])),
        float(any(m[0] == _CHAMP and m[1] * 2 < m[2] for m, a in zip(b.rows, b.alive) if a)),
        float(_COLLECTOR in alive_ids), float(_TIME_EATER in alive_ids),
        float(DONU in alive_ids or _DECA in alive_ids),
    ]
    tail = np.array([max(-10., min(10., x / 50)) for x in weighted]
                    + [max(-10., min(10., sum(weighted) / 100))] + boss, np.float32)
    return np.concatenate((floats, o[_PS_IDX] / _PS_SCALE, rest[:14], rest[14:36], pooled,
                           rest[36:], enemy.ravel(), tail)).astype(np.float32)


def _target_feats(b, t):
    m = b.rows[t]
    mid = int(m[0])
    return (
        m[1] / 100, m[3] / 30, b.incoming[t] / 40, float(b.incoming[t] > 0),
        float(mid in _MINION_IDS or m[M_MINION] > 0), float(mid == DONU),
        m[M_BLOCK_RETURN] / 5, float(b.vuln[t]), float(m[M_WEAK] > 0), m[M_ART] / 2,
        float(b.intangible[t]), m[M_CURL] / 10, float(mid in _BOSS_MONSTERS),
        (m[1] + m[3]) / 100, m[1] / max(1., m[2]), float(b.targetable[t]),
    )


def encode_decision(env, obs=None, legal=None):
    """Return (state, candidate rows, simulator action IDs) for a live combat decision."""
    obs = env.observe() if obs is None else obs
    legal = np.flatnonzero(env.mask()) if legal is None else np.asarray(legal)
    if not obs[7] or not len(legal):
        raise ValueError("Expected a live combat decision")
    return encode_obs(obs, legal)


def encode_obs(obs, legal):
    """Features from one observation and its legal IDs alone (no env access)."""
    obs = np.asarray(obs, np.float32)
    b = _Board(obs)
    state = _state(b)
    rows = np.zeros((len(legal), ACTION_DIM), np.float32)
    hard = b.room in _ROOMS[1:]
    boss = b.room == _ROOMS[2]
    for action, row in zip(legal.tolist(), rows):
        if action < sim.ACT_POTION:
            _card_row(b, row, *divmod(action, 5))
        elif action < sim.ACT_END_TURN:
            _potion_row(b, row, action, hard, boss)
        elif action == sim.ACT_END_TURN:
            row[_O_TYPE + 3] = 1
            playable_left = sum(b.affordable)
            row[_O_END:_O_END + _ENDW] = (
                1., b.unblocked / 40, b.unblocked / max(1., b.hp), float(b.unblocked >= b.hp),
                float(b.stance == WRATH), float(b.stance == CALM), float(b.stance == NEUTRAL),
                float(b.stance == DIVINITY), b.energy / 5, playable_left / 10,
                float(b.lethal_in_hand), (wrath_risk(b.ol) if b.stance == WRATH else 0.),
                float(b.stance == WRATH and b.total_in > 0), sum(b.ol[RETAIN:RETAIN + 10]) / 5,
                float(b.energy > 0 and playable_left > 0), max(0., b.hp - b.unblocked) / b.max_hp,
            )
        elif action < sim.ACT_CONFIRM:
            row[_O_TYPE + 4] = 1
            kind, card, upgraded, selected = _block(obs, "choices")[action - sim.ACT_CHOOSE, :4].astype(int)
            if kind == 1 and 0 < card < N_CARD_IDS:
                d = _CARD_DESC.shape[-1]
                row[0] = card
                row[_O_CARD:_O_CARD + d] = _CARD_DESC[min(upgraded, 1), card]
                row[_O_CARD + d + 1] = upgraded
                row[_O_CARD + d + 7] = selected
        else:
            row[_O_TYPE + 5] = 1
    return state, rows, legal


def _card_row(b, row, h, t):
    cid, up, f = b.ids[h], b.up[h], b.facts[h]
    row[0] = cid
    row[_O_TYPE] = 1
    d = _CARD_DESC.shape[-1]
    row[_O_CARD:_O_CARD + d] = _CARD_DESC[up, cid]
    row[_O_CARD + d:_O_CARD + d + 8] = (
        b.cost[h] / 3, up, float(b.ol[RETAIN + h] > 0), float(_IS_EXIT_L[cid]),
        float(_ENDER_L[cid]), float(cid == _BLASPHEMY), float(f["power"] > 0), float(b.affordable[h]),
    )
    killed = []
    weakened = vulned = -1
    dealt = single = 0.
    block = b.block_gain[h]
    stance_after = b.stance_after[h]
    hits, direct = {}, {}  # projected damage before block, and direct HP loss
    if b.targeted[h]:
        row[_O_TARGET + t] = 1
        row[_O_TARGET + 5:_O_TARGET + _TARGET] = _target_feats(b, t)
        m = b.rows[t]
        single = b.dmg[h][t]
        hits[t] = single
        dealt = min(b.ehp[t], max(0., single - b.eblock[t]))
        if b.alive[t] and single > 0 and single >= b.eblock[t] + b.ehp[t]:
            killed.append(t)
        if cid == _JUDGMENT and b.alive[t] and b.ehp[t] <= f["magic"]:
            killed, dealt = [t], b.ehp[t]
            direct[t] = b.ehp[t]
        elif cid == _PRESSURE:
            mark = m[_MARK] + f["magic"]
            dealt = min(b.ehp[t], mark)
            direct[t] = dealt
            killed = [t] if b.alive[t] and mark >= b.ehp[t] else []
        if m[M_BLOCK_RETURN] and f["attack"] > 0:
            block += m[M_BLOCK_RETURN] * b.card_hits[h]  # Talk to the Hand already on target
        if cid == _WALLOP:
            block += dealt
        if f["enemy_Weak"] > 0 and not m[M_ART] and not m[M_WEAK]:
            weakened = t
        if f["enemy_Vulnerable"] > 0 and not m[M_ART]:
            vulned = t
        if cid == _FEAR and b.incoming[t] > 0:
            stance_after = CALM
    elif b.aoe[h]:
        per = b.dmg[h]
        for i in range(N_MON):
            if b.targetable[i]:
                hits[i] = per[i]
                dealt += min(b.ehp[i], max(0., per[i] - b.eblock[i]))
                single = max(single, per[i])
                if per[i] > 0 and per[i] >= b.eblock[i] + b.ehp[i]:
                    killed.append(i)
    elif b.random[h] and b.any_target:
        vals = [p for p, ok in zip(b.dmg[h], b.targetable) if ok]
        single = dealt = sum(vals) / len(vals)
    free = b.free_attack and f["attack"] > 0
    energy = b.energy - (0. if free else b.cost[h]) + f["energy"]
    changed = stance_after != b.stance
    if changed:
        block += b.mf
        if b.stance == CALM:
            energy += 2 + b.lotus
        if stance_after == DIVINITY:
            energy += 3
    draws = f["draw"] + (b.rushdown if changed and stance_after == WRATH else 0)
    incoming = b.stance_incoming(stance_after, killed, weakened)
    unblocked = b.unblocked_after(incoming, b.block + block, stance_after)
    kills_all = b.any_target and all(not ok or i in killed for i, ok in enumerate(b.targetable))
    playable_after = sum(a and c <= energy for k, (a, c) in enumerate(zip(b.affordable, b.cost)) if k != h)
    warp12 = float(b.warp >= 11 - int(b.ol[P_DUPLICATION] > 0))
    wrath_in = stance_after == WRATH and b.stance != WRATH
    row[_O_TACT:_O_TACT + _TACT] = (
        single / 40, dealt / 40, float(bool(killed)), len(killed) / 5, float(kills_all),
        block / 20, *_EYE4[stance_after], float(changed), energy / 5, draws / 5, incoming / 40,
        unblocked / 40, float(unblocked >= b.hp), (b.unblocked - unblocked) / 20,
        float(stance_after == DIVINITY and b.stance != DIVINITY),
        float(b.curiosity and f["power"] > 0), warp12, float(b.ol[P_BLASPHEMER] > 0),
        playable_after / 10, float(b.stance == WRATH and stance_after == WRATH),
        float(b.stance == WRATH and stance_after != WRATH), float(wrath_in),
        float(stance_after == WRATH and b.total_in > 0), b.greedy_damage / 60,
        float(b.lethal_in_hand), (sum(b.ehp) - dealt) / 200, float(b.cost[h] > b.energy),
        float(_IS_EXIT_L[cid] and b.stance == WRATH),
    )
    powers = []
    if cid in _POWER_SLOT:
        powers.append((_POWER_SLOT[cid], f["magic"] or 1.))
    if f["self_Strength"]:
        powers.append((P_STR, f["self_Strength"]))
    if f["self_Dexterity"]:
        powers.append((P_DEX, f["self_Dexterity"]))
    if f["self_Mantra"]:
        mantra = b.mantra + f["self_Mantra"]
        powers.append((P_MANTRA, (mantra - 10 if mantra >= 10 else mantra) - b.mantra))
    board = _project(b, hits, direct, block, stance_after, energy, weakened, f["enemy_Weak"],
                     vulned, f["enemy_Vulnerable"], powers, curiosity=b.curiosity and f["power"] > 0)
    _projection_row(b, row, board)


def _project(b, hits, direct, block, stance, energy, weakened, weak, vulned, vuln, powers,
             curiosity=False):
    """The visible board after one move, by arithmetic on public numbers only."""
    o = list(b.ol)
    o[PLAYER + 2] = 0. if b.no_block else b.block + block
    o[PLAYER + 3] = energy
    if stance != b.stance:
        o[CLASS + 1] = stance
        for i in range(N_MON):
            j = MON + MON_W * i + 8
            if o[j]:
                if b.stance == WRATH and stance != WRATH:
                    o[j] = math.floor(o[j] / 2)
                elif stance == WRATH and b.stance != WRATH:
                    o[j] = o[j] * 2
    for i, d in hits.items():
        j = MON + MON_W * i
        through = max(0., d - o[j + 3])
        o[j + 3] = max(0., o[j + 3] - d)
        o[j + 1] -= through
    for i, d in direct.items():
        o[MON + MON_W * i + 1] -= d
    for i in set(hits) | set(direct):
        j = MON + MON_W * i
        if o[j + 1] <= 0:
            o[j + 1], o[j + 4] = 0., 1.
    if weakened >= 0:
        j = MON + MON_W * weakened
        o[j + M_WEAK] += weak
        o[j + 8] = math.floor(o[j + 8] * .75)
    if vulned >= 0:
        o[MON + MON_W * vulned + M_VULN] += vuln
    for slot, amount in powers:
        o[slot] += amount
    if curiosity:
        for i in range(N_MON):
            if b.rows[i][0] == _AWAKENED and b.alive[i]:
                o[MON + MON_W * i + M_STR] += 1
    return o


def _projection_row(b, row, board):
    after = eval_features(board)
    deltas = [w * (a - c) for w, a, c in zip(_EW, after, b.eval_before)]
    total = sum(deltas)
    row[_O_PROJ:_O_PROJ + _PROJ] = (
        1., max(-10., min(10., total / 20)), *[max(-5., min(5., d / 20)) for d in deltas])


def _potion_row(b, row, action, hard, boss):
    drink = action < sim.ACT_DISCARD
    slot, t = divmod(action - sim.ACT_POTION, 5) if drink else (action - sim.ACT_DISCARD, 0)
    pid = int(b.ol[17 + slot])
    row[1] = pid
    row[_O_TYPE + (1 if drink else 2)] = 1
    p = _O_POT
    row[p:p + len(_POTION_FACTS)] = _POT[pid]
    row[p + len(_POTION_FACTS):p + _POTW] = (
        float(pid in _LIVE), float(pid in _INERT), float(pid in _ANSWERS), float(pid in _RARE),
        float(boss), float(hard), b.total_in / 40, b.unblocked / 40, b.hp / b.max_hp,
    )
    if not drink or not pid:
        return
    raw = _POT_RAW[pid]
    potency = float(raw[_PF["potency"]]) * (2 if SACRED_BARK in b.relics else 1)
    killed, weakened, vulned = [], -1, -1
    dealt = single = 0.
    hits = {}
    if raw[_PF["targeted"]] > 0:
        row[_O_TARGET + t] = 1
        row[_O_TARGET + 5:_O_TARGET + _TARGET] = _target_feats(b, t)
        if raw[_PF["enemy_Weak"]] and not b.rows[t][M_ART]:
            weakened = t
        if raw[_PF["enemy_Vulnerable"]] and not b.rows[t][M_ART]:
            vulned = t
    if pid in _DAMAGE_POTIONS:
        hit = [t] if raw[_PF["targeted"]] > 0 else range(N_MON)
        for i in hit:
            if b.targetable[i]:
                per = 1. if b.intangible[i] else potency
                hits[i] = per
                dealt += min(b.ehp[i], max(0., per - b.eblock[i]))
                single = max(single, per)
                if per >= b.eblock[i] + b.ehp[i]:
                    killed.append(i)
    block = potency if raw[_PF["block"]] else 0.
    energy = b.energy + (potency if raw[_PF["energy"]] else 0.)
    stance_after = (WRATH if raw[_PF["wrath"]] else CALM if raw[_PF["calm"]] else
                    DIVINITY if raw[_PF["divinity"]] else b.stance)
    changed = stance_after != b.stance
    if changed:
        block += b.mf
        if b.stance == CALM:
            energy += 2 + b.lotus
    incoming = b.stance_incoming(stance_after, killed, weakened)
    if raw[_PF["self_IntangiblePlayer"]]:
        incoming = sum(h * min(1., d) for d, h in zip(b.per_hit, b.hits))
    unblocked = b.unblocked_after(incoming, b.block + block, stance_after)
    kills_all = b.any_target and all(not ok or i in killed for i, ok in enumerate(b.targetable))
    row[_O_TACT:_O_TACT + 17] = (
        single / 40, dealt / 40, float(bool(killed)), len(killed) / 5, float(kills_all),
        block / 20, *_EYE4[stance_after], float(changed), energy / 5,
        (potency if raw[_PF["draw"]] else 0.) / 5, incoming / 40, unblocked / 40,
        float(unblocked >= b.hp), (b.unblocked - unblocked) / 20,
    )
    if pid in _LIVE or raw[_PF["self_IntangiblePlayer"]]:
        return  # outcome unknown (random) or not expressible on the board: no projection
    powers = []
    if raw[_PF["self_Strength"]]:
        powers.append((P_STR, potency))
    if raw[_PF["self_Dexterity"]]:
        powers.append((P_DEX, potency))
    board = _project(b, hits, {}, block, stance_after, energy, weakened, potency, vulned, potency, powers)
    _projection_row(b, row, board)
