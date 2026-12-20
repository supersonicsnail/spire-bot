"""Regression checks for the integrated policies on development seeds."""
import unittest

from spire_bot.agents.full_run import SearchFullRunAgent, ImitationFullRunAgent
from spire_bot.eval.benchmark import evaluate, combat_starts, _play


class FullRunTests(unittest.TestCase):
    def test_required_multi_select(self):
        # These runs used to unselect the first card indefinitely.
        result = evaluate(SearchFullRunAgent(), [259, 518, 521], max_steps=2000)
        self.assertEqual(result["summary"]["episodes"], 3)

    def test_paired_start_and_checkpoint(self):
        agent = ImitationFullRunAgent()
        meta = agent.combat_agent.metadata
        train, val = map(set, (meta["train_seeds"], meta["val_seeds"]))
        self.assertTrue(train.isdisjoint(val))
        # Dev seeds 1-100 and held-out seeds 10001-10500 never reach training.
        self.assertTrue(all(101 <= s < 10000 for s in train | val))
        fixture = list(combat_starts(27, 3))[-1]
        before = fixture.observe().tobytes()
        rows = [_play(fixture.clone(), policy, True, 500)
                for policy in (agent, SearchFullRunAgent())]
        self.assertEqual(rows[0]["encounter"], rows[1]["encounter"])
        self.assertEqual(fixture.observe().tobytes(), before)
