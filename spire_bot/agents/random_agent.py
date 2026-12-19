import random


class RandomAgent:
    name = "Random"

    def __init__(self, seed: int = 0):
        self.seed = seed
        self.reset()

    def reset(self):
        self.rng = random.Random(self.seed)

    def select_action(self, env) -> int:
        return int(self.rng.choice(env.mask().nonzero()[0]))
