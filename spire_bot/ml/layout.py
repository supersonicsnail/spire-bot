"""Feature-layout constants shared by training and inference (no simulator import).

`features.py` checks these against sts_env at import time.
"""

N_CARD_IDS = 372        # observation card id = enum + 1, 0 = empty
N_POTION_IDS = 45       # observation potion id = enum + 1, 0 = empty
N_MONSTER_IDS = 67      # observation monster id = enum + 1, 0 = empty
N_STATE_IDS = 5         # leading monster-id columns of a state vector
N_ACTION_IDS = 2        # leading card-id, potion-id columns of a candidate row
END_TURN_COL = N_ACTION_IDS + 3  # candidate column flagging End Turn
STATE_ROOM_COLS = (19, 20, 21)    # state one-hot: hallway, elite, boss
