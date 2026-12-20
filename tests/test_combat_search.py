"""Real A0 Watcher fixtures. Use tuning seeds only."""
import unittest
from time import perf_counter

import sts_env as sts

from spire_bot.search import WatcherCombatSearchAgent
from spire_bot.search.combat_search import CARD_WIDTH, END, HAND
from spire_bot.search.evaluator import CLASS, PLAYER, SLOTS, WRATH, incoming_damage


def first_fight(seed, extra=()):
    env = sts.Env()
    env.reset(seed, 0, False, "watcher", [sts.CARD_NAMES.index(n) for n in extra])
    for _ in range(40):
        if env.observe()[7]:
            return env
        assert env.step(int(env.mask().nonzero()[0][0]))
    raise AssertionError("No combat")


def card(env, action):
    return sts.CARD_NAMES[int(env.observe()[HAND + CARD_WIDTH * (action // 5)]) - 1]


class CombatSearchTests(unittest.TestCase):
    def test_lethal_and_cache(self):
        env = first_fight(12)
        agent = WatcherCombatSearchAgent()
        for i in range(4):
            before = env.steps, env.observe().tobytes(), env.mask().tobytes()
            action = agent.select_action(env)
            self.assertEqual(before, (env.steps, env.observe().tobytes(), env.mask().tobytes()))
            self.assertNotEqual(action, END)
            if i:
                self.assertEqual(agent.search_stats["nodes_expanded"], 0)
            self.assertTrue(env.step(action))
        self.assertTrue(env.done or not env.observe()[7])
        self.assertFalse(env.lost)

    def test_replan_after_deviation(self):
        env = first_fight(12)
        agent = WatcherCombatSearchAgent()
        agent.select_action(env)
        env.step(END)
        self.assertTrue(env.is_valid(agent.select_action(env)))
        self.assertGreater(agent.search_stats["nodes_expanded"], 0)

    def test_wrath_is_lethal_to_player(self):
        env = first_fight(1)
        for _ in range(5):
            self.assertTrue(env.step(END))
        unsafe = env.clone()
        eruption = next(int(k) for k in unsafe.mask().nonzero()[0]
                        if k < 50 and card(unsafe, k) == "Eruption")
        unsafe.step(eruption)
        self.assertEqual(incoming_damage(unsafe.observe()), 36)
        unsafe.step(END)
        self.assertTrue(unsafe.lost)
        agent = WatcherCombatSearchAgent()
        for _ in range(12):
            action = agent.select_action(env)
            if action == END:
                self.assertNotEqual(env.observe()[CLASS + 1], WRATH)
                hp = env.observe()[0] - incoming_damage(env.observe())
                env.step(action)
                self.assertEqual(env.observe()[0], hp)
                self.assertGreater(hp, 0)
                return
            self.assertTrue(env.step(action))
        self.fail("Turn did not end")

    def test_multihit_and_block(self):
        obs = first_fight(1).observe()
        for i in SLOTS:
            obs[i:i + 10] = 0
        for i in SLOTS[:2]:
            obs[i], obs[i + 8], obs[i + 9] = 1, 7, 3
        obs[PLAYER + 2] = 17
        self.assertEqual(incoming_damage(obs), 25)

    def test_scry_and_replan(self):
        env = first_fight(2, ["Cut Through Fate"] * 10)
        agent = WatcherCombatSearchAgent()
        self.assertEqual(card(env, 10), "Cut Through Fate")
        self.assertTrue(env.step(10))
        self.assertFalse(env.is_valid(END))
        for _ in range(4):
            if env.is_valid(END):
                break
            self.assertTrue(env.step(agent.select_action(env)))
        self.assertTrue(env.is_valid(END))
        self.assertTrue(env.is_valid(agent.select_action(env)))
        self.assertGreater(agent.search_stats["nodes_expanded"], 0)

    def test_clone_boundaries(self):
        # Fail if the planner steps End Turn, a forced turn transition,
        # or any continuation after a simulated draw.
        checked = []

        class Guard:
            def __init__(self, env, drew=False):
                self.env = env
                self.drew = drew

            def __getattr__(self, attr):
                return getattr(self.env, attr)

            def clone(self):
                return Guard(self.env.clone(), self.drew)

            def step(self, action):
                assert not self.drew and action < 50
                name = card(self.env, action)
                assert name not in ("Conclude", "Meditate", "Vault")
                checked.append(name)
                self.drew = name == "Wheel Kick"
                return self.env.step(action)

        for name in ("Wheel Kick", "Conclude", "Meditate", "Vault"):
            env = first_fight(2, [name] * 10)
            self.assertEqual(card(env, 10), name)
            action = WatcherCombatSearchAgent().select_action(Guard(env))
            self.assertTrue(env.is_valid(action))
        self.assertIn("Wheel Kick", checked)

    def test_budget(self):
        env = first_fight(12)
        agent = WatcherCombatSearchAgent(node_budget=3, max_depth=1)
        self.assertTrue(env.is_valid(agent.select_action(env)))
        self.assertEqual(agent.search_stats["nodes_expanded"], 3)
        self.assertLess(agent.search_stats["search_time_ms"], 100)

    def test_tuning_slice(self):
        losses = [0, 0]
        seconds = turns = 0
        for seed in range(1, 51):
            initial = first_fight(seed)
            for idx, agent in enumerate((WatcherCombatSearchAgent(), None)):
                env = initial.clone()
                turns += int(agent is not None)
                for _ in range(200):
                    if env.done or not env.observe()[7]:
                        break
                    if agent:
                        start = perf_counter()
                        action = agent.select_action(env)
                        seconds += perf_counter() - start
                        turns += int(action == END)
                        self.assertLessEqual(agent.search_stats["nodes_expanded"], agent.node_budget)
                    else:
                        # Greedy leftmost playable card, then End Turn.
                        action = int(env.mask().nonzero()[0][0])
                    self.assertTrue(env.is_valid(action))
                    self.assertTrue(env.step(action))
                self.assertTrue(env.done or not env.observe()[7])
                losses[idx] += initial.observe()[0] - max(0, env.observe()[0])
        print(f"50 opening fights: HP lost search={losses[0]}, greedy={losses[1]}, "
              f"{seconds * 1000 / turns:.2f} ms/turn ({turns} turns)")
        self.assertLess(losses[0], losses[1])


if __name__ == "__main__":
    unittest.main()
