"""Value a visible Watcher position as if we stopped playing cards now."""
import json
import os

import sts_env as sts

PLAYER = sts.OBS_LAYOUT["player"][0]
CLASS = sts.OBS_LAYOUT["class"][0]
FIRST, COUNT, WIDTH = sts.OBS_LAYOUT["monsters"]
SLOTS = range(FIRST, FIRST + COUNT * WIDTH, WIDTH)
CALM, WRATH = 1, 2
BOSS = sts.ROOM_NAMES.index("BOSS") + 1
ELITE = sts.ROOM_NAMES.index("ELITE") + 1
WIN = 1_000_000


def status(name):
    return PLAYER + sts.N_PLAYER_BASE + sts.PLAYER_STATUS_NAMES.index(name)


def monster_status(name):
    return sts.MONSTER_BASE + sts.MONSTER_STATUS_NAMES.index(name)


METAL = status("METALLICIZE")
PLATED = status("PLATED_ARMOR")
WATER = status("LIKE_WATER")
BLASPHEMER = status("BLASPHEMER")
PLAYER_VULNERABLE = status("VULNERABLE")
INTANGIBLE = status("INTANGIBLE")
VULNERABLE = monster_status("VULNERABLE")
BLOCK_RETURN = monster_status("BLOCK_RETURN")
WEAK = monster_status("WEAK")
MONSTER_STRENGTH = monster_status("STRENGTH")
DARKLING = sts.MONSTER_NAMES.index("DARKLING") + 1
FAIRY = sts.POTION_NAMES.index("Fairy Potion") + 1
HAND, _, HAND_WIDTH = sts.OBS_LAYOUT["hand"]
DRAW = sts.OBS_LAYOUT["draw"][0]
DISCARD = sts.OBS_LAYOUT["discard"][0]
EXHAUST = sts.OBS_LAYOUT["exhaust"][0]
_FACT = {name: i for i, name in enumerate(sts.CARD_FACT_NAMES)}
# Cards that leave Wrath: enter Calm or exit the stance outright.
EXITS = (sts.CARD_FACTS[0, :, _FACT["calm"]] > 0) | (sts.CARD_FACTS[0, :, _FACT["exit_stance"]] > 0)
for _name in ("Fear No Evil", "Inner Peace"):  # Calm by a card's special rule
    EXITS[sts.CARD_NAMES.index(_name)] = True
# Fear No Evil enters Calm only when its target intends to attack (Watcher.cpp).
FEAR_NO_EVIL = sts.CARD_NAMES.index("Fear No Evil")
# Minions are real threats: Daggers hit hard, Torch Heads and Orbs add up.
MINIONS = {sts.MONSTER_NAMES.index(n) + 1: w for n, w in (
    ("TORCH_HEAD", 1.0), ("BRONZE_ORB", 1.0), ("DAGGER", 1.25),
    ("MAD_GREMLIN", 1.0), ("SNEAKY_GREMLIN", 1.0), ("FAT_GREMLIN", 1.0),
    ("SHIELD_GREMLIN", 1.0), ("GREMLIN_WIZARD", 1.1),
)}
SCALING = [(status(name), weight) for name, weight in {
    "RITUAL": 18, "THORNS": 3, "REGEN": 3, "ARTIFACT": 2,
    "MANTRA": 3, "STRENGTH": 9, "DEXTERITY": 6, "PLATED_ARMOR": 1,
    "METALLICIZE": 1, "INTANGIBLE": 5, "LIKE_WATER": 1, "DEVOTION": 10,
    "BATTLE_HYMN": 21, "VIGOR": .65, "ENERGIZED": 3, "DRAW_CARD_NEXT_TURN": 2,
    "NEXT_TURN_BLOCK": .65, "DEVA": 22, "BUFFER": 14, "FORESIGHT": 6, "WAVE_OF_THE_HAND": 4,
    "ESTABLISHMENT": 6, "FASTING": -9,
}.items()]
# Permanent powers pay off over a long boss or elite fight; play them early.
POWERS = {status(n) for n in ("DEVOTION", "BATTLE_HYMN", "DEVA", "FORESIGHT", "LIKE_WATER",
                              "ESTABLISHMENT", "STRENGTH", "DEXTERITY", "RITUAL", "METALLICIZE",
                              "PLATED_ARMOR", "THORNS")}


WRITHING_MASS = sts.MONSTER_NAMES.index("WRITHING_MASS") + 1
ATTACK_DEBUFF = sts.INTENT_NAMES.index("ATTACK_DEBUFF") + 1


def _shown(obs, i, base):
    """Damage the game would display for `base`, from public modifiers."""
    damage = base + obs[i + MONSTER_STRENGTH]
    if obs[i + WEAK]:
        damage *= .75
    if obs[PLAYER_VULNERABLE]:
        damage *= 1.5
    if obs[CLASS + 1] == WRATH:
        damage *= 2
    damage = max(0, int(damage))
    return min(1, damage) if obs[INTANGIBLE] else damage


def intent(obs, i):
    """(damage per hit, hits) of a living monster's visible intent.

    Two sim observations disagree with the game's public intents, so correct
    them here: Darkling Chomp shows 8x1 but is 8x2 (only end Darklings can
    Chomp; a Nip of exactly 8 is read as Chomp, conservatively), and Writhing
    Mass's Wither shows 0x0 but is a 10 damage attack.
    """
    damage, hits = obs[i + 8], obs[i + 9]
    if obs[i] == DARKLING and hits == 1 and i != SLOTS[1] and damage == _shown(obs, i, 8):
        return damage, 2
    if obs[i] == WRITHING_MASS and obs[i + 7] == ATTACK_DEBUFF and not damage:
        return _shown(obs, i, 10), 1
    return damage, hits


def _exits(obs, start, stop, fear=True):
    count = total = 0
    for j in range(start, stop, 2):
        if not obs[j]:
            break
        total += 1
        idx = int(obs[j]) - 1
        count += bool(EXITS[idx]) and (fear or idx != FEAR_NO_EVIL)
    return count, total


def _miss(exits, total, draws):
    """Probability that `draws` cards from a pile contain no exit."""
    if exits == 0 or draws <= 0:
        return 1.
    if draws >= total:
        return 0.
    p = 1.
    for k in range(int(draws)):
        p *= (total - exits - k) / (total - k)
        if p <= 0:
            return 0.
    return p


RELIC_SLOTS = range(sts.OBS_LAYOUT["relics"][0], sts.OBS_LAYOUT["map"][0], 2)
RUNIC_PYRAMID = sts.RELIC_NAMES.index("Runic Pyramid") + 1


def pyramid(obs):
    return any(obs[j] == RUNIC_PYRAMID for j in RELIC_SLOTS)


def fear_exits(obs):
    """Whether a drawn Fear No Evil can be trusted to exit next turn.

    It needs an attacking target. The Collector buffs and debuffs between
    attacks; only its Torch Heads always attack. Without them it is no exit.
    """
    alive = [int(obs[i]) for i in SLOTS if obs[i] and not obs[i + 4] and not obs[i + 5]]
    return COLLECTOR not in alive or TORCH_HEAD in alive


def wrath_risk(obs):
    """Chance of starting next turn in Wrath with no way out, from public piles.

    Retained exits in hand are certain. Otherwise five draws come from the
    draw pile (its contents are public, the order is not), then the discard.
    """
    retain = CLASS + sts.CLASS_RETAIN
    fear = fear_exits(obs)
    keep = pyramid(obs)  # Runic Pyramid keeps the whole hand
    for h in range(int(obs[PLAYER + 5])):
        idx = int(obs[HAND + HAND_WIDTH * h]) - 1
        if (keep or obs[retain + h]) and EXITS[idx] and (fear or idx != FEAR_NO_EVIL):
            return 0.
    exits, total = _exits(obs, DRAW, DISCARD, fear)
    if total >= 5:
        return _miss(exits, total, 5)
    if exits:
        return 0.
    exits, rest = _exits(obs, DISCARD, EXHAUST, fear)
    return _miss(exits, rest, 5 - total)


# Public A0 move sets: a typical heavy attack per monster, for turns whose
# intent is not yet shown (buffs, set-ups, the next turn after a Wrath end).
HEAVY = {sts.MONSTER_NAMES.index(n) + 1: d for n, d in {
    "GREMLIN_NOB": 14, "LAGAVULIN": 18, "SENTRY": 9, "THE_GUARDIAN": 32,
    "SLIME_BOSS": 35, "BRONZE_AUTOMATON": 30, "BRONZE_ORB": 8, "THE_CHAMP": 18,
    "THE_COLLECTOR": 18, "TORCH_HEAD": 7, "AWAKENED_ONE": 30, "TIME_EATER": 26,
    "DONU": 20, "DECA": 20, "BOOK_OF_STABBING": 24, "GREMLIN_LEADER": 18,
    "TASKMASTER": 7, "BLUE_SLAVER": 12, "RED_SLAVER": 13, "NEMESIS": 45,
    "REPTOMANCER": 26, "DAGGER": 9, "GIANT_HEAD": 35, "WRITHING_MASS": 32,
    "TRANSIENT": 40, "SPIRE_GROWTH": 22, "THE_MAW": 25, "ORB_WALKER": 15,
    "DARKLING": 16, "SNAKE_PLANT": 21, "SNECKO": 15, "CHOSEN": 18, "CENTURION": 12,
    "MYSTIC": 8, "SHELLED_PARASITE": 18, "SPHERIC_GUARDIAN": 20, "BYRD": 6,
    "JAW_WORM": 11, "CULTIST": 9, "FUNGI_BEAST": 6, "GREEN_LOUSE": 7, "RED_LOUSE": 7,
    "ACID_SLIME_L": 16, "SPIKE_SLIME_L": 16, "ACID_SLIME_M": 10, "SPIKE_SLIME_M": 8,
    "ACID_SLIME_S": 3, "SPIKE_SLIME_S": 5, "LOOTER": 10, "MUGGER": 16, "EXPLODER": 30,
    "REPULSOR": 11, "SPIKER": 9, "BEAR": 18, "POINTY": 10, "ROMEO": 15,
    "MAD_GREMLIN": 4, "SNEAKY_GREMLIN": 9, "FAT_GREMLIN": 4, "SHIELD_GREMLIN": 6,
    "GREMLIN_WIZARD": 25,
}.items()}
HEXAGHOST = sts.MONSTER_NAMES.index("HEXAGHOST") + 1
CHAMP = sts.MONSTER_NAMES.index("THE_CHAMP") + 1
AWAKENED = sts.MONSTER_NAMES.index("AWAKENED_ONE") + 1
RITUAL = monster_status("RITUAL")
AUTOMATON = sts.MONSTER_NAMES.index("BRONZE_AUTOMATON") + 1
COLLECTOR = sts.MONSTER_NAMES.index("THE_COLLECTOR") + 1
TORCH_HEAD = sts.MONSTER_NAMES.index("TORCH_HEAD") + 1
DONU = sts.MONSTER_NAMES.index("DONU") + 1
TIME_EATER = sts.MONSTER_NAMES.index("TIME_EATER") + 1
CURIOSITY = monster_status("CURIOSITY")
TIME_WARP = monster_status("TIME_WARP")
# Living threats worth killing first: Donu's Circle of Power gives both
# bosses +3 Strength every other turn, Deca only blocks and adds Dazed.
# Tuned on dev seeds: a stronger pull (1.4, 1.8) wins fewer Donu and Deca fights.
PRIORITY = {DONU: 1.2}
# Time Eater clips the turn at the twelfth card (+2 Strength). Ending a turn
# with the counter high leaves only 12 - w plays for the next hand.
# A hand holds about five plays: each one below that next turn is lost,
# and with it the block against Time Eater's next blow.
def warp_cost(obs, i):
    lost = max(0, 5 - (12 - int(obs[i + TIME_WARP])))
    return lost * (1 + threat(obs) / 26) if lost else 0.


def hyper_beam_next(obs, i):
    """Bronze Automaton's public cycle: Spawn Orbs, then Flail, Boost, Flail,
    Boost, Hyper Beam, Stunned and again from Flail: Hyper Beam lands on
    turns 5, 11, 17 (Env turn counter from 0)."""
    return obs[i] == AUTOMATON and int(obs[PLAYER + 4]) % 6 == 4


def phase_one(obs):
    """Awakened One before its rebirth: every Power played gives it Strength."""
    return any(obs[i] == AWAKENED and obs[i + CURIOSITY] > 0 and not obs[i + 4] and not obs[i + 5]
               for i in SLOTS)


def threat(obs):
    """Rough next-turn attack before stance: shown intents or the public move set."""
    total = 0
    for i in SLOTS:
        if obs[i] and not obs[i + 4] and not obs[i + 5]:
            damage, hits = intent(obs, i)
            shown = damage * hits
            if obs[i] == HEXAGHOST and obs[PLAYER + 4] == 0:
                heavy = 6 * (int(obs[0] / 12) + 1)  # Divider follows Activate
            elif obs[i] == CHAMP and obs[i + 1] * 2 < obs[i + 2]:
                # Below half: Anger (+6 Strength) then Execute 10x2.
                heavy = 2 * (16 + max(0, obs[i + MONSTER_STRENGTH]))
            elif hyper_beam_next(obs, i):
                heavy = 45 + max(0, obs[i + MONSTER_STRENGTH])  # Hyper Beam
            else:
                heavy = HEAVY.get(int(obs[i]), min(30, .11 * obs[i + 2]))
                heavy += max(0, obs[i + MONSTER_STRENGTH]) * max(1, obs[i + 9])
            if obs[CLASS + 1] == WRATH:
                shown /= 2  # shown intents already include Wrath
            total += max(shown, heavy)
    return total


AO_REBIRTH_TURNS = 5.


def enemy_strength(obs):
    """Future damage from enemy Strength (Enrage, Collector buffs) and Ritual gains."""
    alive = [i for i in SLOTS if obs[i] and not obs[i + 4] and not obs[i + 5]]
    turns = min(6, max(1.5, sum(obs[i + 1] for i in alive) / 30)) - .5
    # Ritual adds Strength every turn: on average half the remaining turns' worth.
    total = 0.
    for i in alive:
        if obs[i] == AWAKENED and obs[i + CURIOSITY]:
            # Phase 1 alternates Slash and Soul Strike (6x4); its Curiosity
            # Strength stays through the rebirth into a full-HP second phase.
            total += obs[i + MONSTER_STRENGTH] * (2.5 * turns + 1.7 * AO_REBIRTH_TURNS)
        else:
            total += ((obs[i + MONSTER_STRENGTH] + .5 * obs[i + RITUAL] * turns)
                      * max(1, obs[i + 9]) * turns)
    return total


def reviving(obs, i):
    """HP a half-dead monster comes back with: Awakened One rebirths at full
    HP; a Darkling revives at half while another Darkling lives."""
    if not obs[i + 5] or obs[i + 4]:
        return 0
    if obs[i] == AWAKENED:
        return obs[i + 2]
    if obs[i] == DARKLING and any(obs[j] == DARKLING and not obs[j + 4] and not obs[j + 5]
                                  for j in SLOTS if j != i):
        return obs[i + 2] / 2
    return 0


def incoming_damage(obs):
    """Unblocked visible intent damage, before on-hit triggers and relics.

    Env.cpp calls calculateDamageToPlayer per hit (including Weak, Strength,
    Vulnerable, Wrath, Intangible). Dexterity is already in granted block.
    Hidden intents such as Runic Dome have no observable damage.
    """
    block = obs[PLAYER + 2] + obs[METAL] + obs[PLATED]
    if obs[CLASS + 1] == CALM:
        block += obs[WATER]
    for i in SLOTS:
        if obs[i] and not obs[i + 4] and not obs[i + 5]:
            damage, hits = intent(obs, i)
            block -= damage * hits
    return max(0, -block)


# Linear value over named public features, hand-tuned on development seeds 1-100.
# EVAL_PARAMS (JSON) overrides individual weights for sweeps.
FEATURES = ("rem_boss", "rem_other", "low_hp", "calm", "divinity", "wrath_free", "wrath_hit",
            "wrath_hurt", "wrath_doom", "enemy_str", "survivors", "enemy_hp_boss",
            "enemy_hp_other", "enemy_block", "block_return", "weak", "vuln", "scaling",
            "mental_fortress", "rushdown", "retain", "time_warp", "champ_split", "hyper_beam")
DEFAULT_WEIGHTS = dict(rem_boss=1.7, rem_other=2.35, low_hp=-.04, calm=11, divinity=32,
                       wrath_free=10, wrath_hit=-.6, wrath_hurt=-.55, wrath_doom=-40,
                       enemy_str=-.9, survivors=-16, enemy_hp_boss=-1.12, enemy_hp_other=-1,
                       enemy_block=-.35, block_return=1, weak=4, vuln=6, scaling=1,
                       mental_fortress=7, rushdown=15, retain=4, time_warp=-16, champ_split=-35,
                       hyper_beam=-1.5)


def _load_weights():
    weights = dict(DEFAULT_WEIGHTS)
    weights.update(json.loads(os.environ.get("EVAL_PARAMS") or "{}"))
    return [weights[name] for name in FEATURES]


W = _load_weights()


def features(obs, *, count_retain=True, piles=None):
    """Public features of a live, non-lethal-or-lethal combat board, in FEATURES order."""
    damage = incoming_damage(obs)
    stance = obs[CLASS + 1]
    hp = obs[0]
    remaining = hp - damage
    boss = obs[8] == BOSS
    hard = boss or obs[8] == ELITE
    hp_weight = W[0] if boss else W[1]
    wrath = stance == WRATH
    hurt = doom = 0.
    beam = any(hyper_beam_next(obs, i) for i in SLOTS if not obs[i + 4])
    if wrath:
        # Wrath doubles next turn's attacks too, unless an exit shows up.
        # After a draw, judge the piles from the pre-draw board only.
        risk = wrath_risk(obs if piles is None else piles)
        if risk:
            if beam:
                risk = 1.  # never face Hyper Beam in Wrath on a shuffle's luck
            elif any(obs[i] == COLLECTOR for i in SLOTS if not obs[i + 4]):
                risk = min(1., 1.5 * risk)  # Mega Debuff and buffs: no free exits
            danger = 2 * threat(obs)
            hurt = hp_weight * .5 * danger * risk
            # A boss blow that nearly kills is as bad as one that does.
            doom = risk if danger >= remaining * (.75 if boss else 1) else 0.
    survivors = enemy_hp = enemy_block = block_return = weak = vuln = 0.
    warp = champ = hyper = 0.
    for i in SLOTS:
        back = reviving(obs, i) if obs[i] else 0
        if back:
            # Not finished: it will rise again with this much HP.
            survivors += 1
            enemy_hp += back
        if obs[i] and not obs[i + 4] and not obs[i + 5]:
            # A fixed cost per survivor rewards finishing one threat.
            weight = MINIONS.get(int(obs[i]), PRIORITY.get(int(obs[i]), 1))
            if obs[i] == TIME_EATER:
                warp = warp_cost(obs, i)
            elif obs[i] == CHAMP and obs[i + 1] * 2 < obs[i + 2]:
                champ = 1.  # below half: Anger (+Strength) and Execute follow
            elif obs[i] == AUTOMATON and int(obs[PLAYER + 4]) % 6 == 5:
                hyper = 1.  # Hyper Beam is the shown intent: block it hard
            survivors += weight
            enemy_hp += weight * obs[i + 1]
            enemy_block += weight * obs[i + 3]
            block_return += min(obs[i + 1] * .6, 10 * obs[i + BLOCK_RETURN])
            if intent(obs, i)[0]:
                weak += min(2, obs[i + WEAK])
            vuln += min(2, obs[i + VULNERABLE])
    # Early scaling powers are worth more in long fights.
    early = 1.6 if hard and obs[PLAYER + 4] <= 3 else 1.25 if hard else 1
    retain = CLASS + sts.CLASS_RETAIN
    return (
        remaining if boss else 0., 0. if boss else remaining, max(0, 26 - remaining) ** 2,
        float(stance == CALM), float(stance == 3),
        float(wrath and not damage), damage if wrath else 0., hurt, doom,
        hp_weight * enemy_strength(obs), survivors,
        enemy_hp if boss else 0., 0. if boss else enemy_hp, enemy_block, block_return, weak, vuln,
        sum(obs[i] * weight * (early if i in POWERS else 1) for i, weight in SCALING),
        early * obs[CLASS + 62], early * obs[CLASS + 63],
        sum(obs[retain:retain + 10]) if count_retain else 0.,
        warp, champ, hyper * damage,
    )


def evaluate(obs, *, lost=False, count_retain=True, piles=None):
    """Scores use approximately one enemy HP per point. Higher is better."""
    hp = obs[0]
    if lost or hp <= 0:
        return -WIN
    if not obs[7]:
        return WIN + 10 * hp
    value = sum(w * f for w, f in zip(W, features(obs, count_retain=count_retain, piles=piles)))
    if obs[BLASPHEMER]:
        value -= WIN / 2
    elif incoming_damage(obs) >= hp:
        if FAIRY in obs[17:22]:
            # Fairy revives at 30%, but costs the potion.
            value += (W[0] if obs[8] == BOSS else W[1]) * (.3 * obs[1] - (hp - incoming_damage(obs))) - 60
        else:
            value -= WIN / 2
    return value
