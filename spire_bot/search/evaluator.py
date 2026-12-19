"""Value a visible Watcher position as if we stopped playing cards now."""
import sts_env as sts

PLAYER = sts.OBS_LAYOUT["player"][0]
CLASS = sts.OBS_LAYOUT["class"][0]
FIRST, COUNT, WIDTH = sts.OBS_LAYOUT["monsters"]
SLOTS = range(FIRST, FIRST + COUNT * WIDTH, WIDTH)
CALM, WRATH = 1, 2
WIN = 1_000_000


def status(name):
    return PLAYER + sts.N_PLAYER_BASE + sts.PLAYER_STATUS_NAMES.index(name)


METAL = status("METALLICIZE")
PLATED = status("PLATED_ARMOR")
WATER = status("LIKE_WATER")
BLASPHEMER = status("BLASPHEMER")
VULNERABLE = sts.MONSTER_BASE + sts.MONSTER_STATUS_NAMES.index("VULNERABLE")
SCALING = [(status(name), weight) for name, weight in {
    "MANTRA": 3, "STRENGTH": 7, "DEXTERITY": 2, "PLATED_ARMOR": 1,
    "METALLICIZE": 1, "INTANGIBLE": 5, "LIKE_WATER": 1, "DEVOTION": 10,
    "BATTLE_HYMN": 23, "VIGOR": .65, "ENERGIZED": 3, "DRAW_CARD_NEXT_TURN": 2,
    "NEXT_TURN_BLOCK": .65, "DEVA": 6, "BUFFER": 6, "FORESIGHT": 2,
}.items()]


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
            block -= obs[i + 8] * obs[i + 9]
    return max(0, -block)


def evaluate(obs, *, lost=False, count_retain=True):
    """Scores use approximately one enemy HP per point. Higher is better."""
    hp = obs[0]
    if lost or hp <= 0:
        return -WIN
    if not obs[7]:
        return WIN + 10 * hp
    damage = incoming_damage(obs)
    stance = obs[CLASS + 1]
    value = 2.55 * (hp - damage)
    if damage >= hp or obs[BLASPHEMER]:
        value -= WIN / 2
    if stance == 3:
        value += 32
    elif stance == CALM:
        value += 5  # energy on exit
    elif stance == WRATH:
        value += 9 if not damage else 0
    for i in SLOTS:
        if obs[i] and not obs[i + 4] and not obs[i + 5]:
            # A fixed cost per survivor rewards finishing one threat.
            value -= 12 + obs[i + 1] + 0.75 * obs[i + 3]
            value += 6 * min(2, obs[i + VULNERABLE])
    value += sum(obs[i] * weight for i, weight in SCALING)
    value += 4 * obs[CLASS + 62] + 7 * obs[CLASS + 63]
    if not count_retain:
        return value
    retain = CLASS + sts.CLASS_RETAIN
    return value + 2 * sum(obs[retain:retain + 10])
