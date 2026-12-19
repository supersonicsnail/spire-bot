"""Run with scripts/dev.sh python -m unittest discover -s tests."""
import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
import sts_env as sts

from spire_bot.agents import CompositeAgent, RandomAgent
from spire_bot.agents.base import block, in_combat
from spire_bot.agents.scripted_agent import ScriptedFullRunAgent, ScriptedWatcherCombatAgent
from spire_bot.eval.benchmark import HELD_OUT_SEEDS, TUNING_SEEDS, combat_starts, evaluate
from spire_bot.macro import WatcherMacroAgent


class BaselineTests(unittest.TestCase):
    def test_seed_split(self):
        self.assertEqual(len(set(HELD_OUT_SEEDS)), 500)
        self.assertTrue(set(TUNING_SEEDS).isdisjoint(HELD_OUT_SEEDS))

    def test_repeatable_legal_runs(self):
        for agent in (RandomAgent(42), ScriptedFullRunAgent(),
                      CompositeAgent(RandomAgent(13), WatcherMacroAgent())):
            traces = []
            for _ in range(2):
                env = sts.Env()
                env.reset(9, 0, False, "watcher")
                agent.reset()
                trace = []
                while not env.done:
                    self.assertLess(len(trace), 2000)
                    action = agent.select_action(env)
                    self.assertIsInstance(action, int)
                    self.assertTrue(env.mask()[action])
                    self.assertTrue(env.step(action))
                    trace.append(action)
                traces.append(trace)
            self.assertEqual(*traces)

    def test_macro_priorities(self):
        env = sts.Env()
        env.reset(1, 0, False, "watcher")
        obs = env.observe()
        g = block(obs, "global")[0]
        g[0:2] = 72, 72
        choices = block(obs, "choices")
        mask = np.zeros(sts.N_ACTIONS, dtype=np.uint8)
        mask[sts.ACT_CHOOSE:sts.ACT_CHOOSE + 2] = 1

        class Screen:
            floor = 5

            def observe(self):
                return obs

            def mask(self):
                return mask

        def chosen(screen, first, second):
            g[6] = sts.SCREEN_NAMES.index(screen)
            for row, (kind, value, extra) in zip(choices, (first, second)):
                row[:3] = sts.CHOICE_KINDS.index(kind), value, extra
            return WatcherMacroAgent().select_action(Screen()) - sts.ACT_CHOOSE

        def card(name):
            return "CARD", sts.CARD_NAMES.index(name) + 1, 0

        skip = ("SKIP", 0, 0)
        rest = ("REST_OPTION", 0, 0)
        smith = ("REST_OPTION", 1, 0)
        self.assertEqual(chosen("REST", rest, smith), 1)
        self.assertEqual(chosen("REWARDS", card("Strike"), skip), 1)
        self.assertEqual(chosen("REWARDS", card("Rushdown"), skip), 0)
        self.assertEqual(chosen("SHOP", skip, ("CARD_REMOVE", 0, 0)), 1)
        g[26] = 3
        self.assertEqual(chosen("CARD_SELECT", card("Strike"), card("Eruption")), 1)
        g[0] = 12
        self.assertEqual(chosen("REST", rest, smith), 0)
        self.assertEqual(chosen("MAP", ("MAP_NODE", 0, 4), ("MAP_NODE", 1, 2)), 1)

    def test_lethal_and_wrath_safety(self):
        obs = np.zeros(sts.OBS_SIZE, dtype=np.float32)
        player = block(obs, "player")[0]
        player[:6] = 35, 72, 0, 2, 1, 2
        monster = block(obs, "monsters")[0]
        monster[:10] = 1, 50, 50, 0, 0, 0, 1, 1, 12, 1
        hand = block(obs, "hand")
        hand[0, :4] = sts.CARD_NAMES.index("Eruption") + 1, 0, 2, 1
        hand[1, :4] = sts.CARD_NAMES.index("Defend") + 1, 0, 1, 1
        mask = np.zeros(sts.N_ACTIONS, dtype=np.uint8)
        mask[[0, 5, sts.ACT_END_TURN]] = 1

        class Battle:
            def observe(self):
                return obs

            def mask(self):
                return mask

        agent = ScriptedWatcherCombatAgent()
        self.assertEqual(agent.select_action(Battle()), 5)
        monster[1] = 9
        self.assertEqual(agent.select_action(Battle()), 0)

    def test_combat_fixtures_and_json(self):
        starts = list(combat_starts(1, 2))
        self.assertEqual(len(starts), 2)
        self.assertTrue(all(in_combat(e) for e in starts))
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "out.json"
            scripted = evaluate(ScriptedWatcherCombatAgent(), range(1, 21),
                                mode="combat", output=path, fights_per_seed=2)
            self.assertEqual(json.loads(path.read_text()), scripted)
        random = evaluate(RandomAgent(), range(1, 21), mode="combat", fights_per_seed=2)
        for result in (scripted, random):
            self.assertEqual(result["summary"]["combats"], 40)
        self.assertEqual([(r["seed"], r["floor"], r["encounter"]) for r in scripted["runs"]],
                         [(r["seed"], r["floor"], r["encounter"]) for r in random["runs"]])
        self.assertLess(scripted["summary"]["mean_hp_lost_per_combat"],
                        random["summary"]["mean_hp_lost_per_combat"])

    def test_step_limit(self):
        with self.assertRaises(RuntimeError):
            evaluate(ScriptedFullRunAgent(), [1], max_steps=1)

    def test_scripted_beats_random(self):
        seeds = TUNING_SEEDS[:25]
        scripted = evaluate(ScriptedFullRunAgent(), seeds, max_steps=2000)["summary"]
        random = evaluate(RandomAgent(), seeds, max_steps=2000)["summary"]
        self.assertGreater(scripted["mean_floor"], random["mean_floor"])
        self.assertGreater(scripted["combat_survival_rate"], random["combat_survival_rate"])
        self.assertEqual(scripted["act_3_clear_rate"], scripted["win_rate"])


if __name__ == "__main__":
    unittest.main()
