"""Run with scripts/dev.sh python -m unittest discover -s tests -p test_ml_pipeline.py."""

import json
import tempfile
import unittest
from unittest.mock import patch
from pathlib import Path

import numpy as np
import sts_env
import torch

from spire_bot.agents.full_run import ImitationFullRunAgent
from spire_bot.search.combat_search import WatcherCombatSearchAgent
from spire_bot.ml.dataset import ImitationDataset, collate_fn, collect_imitation_dataset
from spire_bot.ml.features import ACTION_DIM, STATE_DIM, encode_decision
from spire_bot.ml.imitation_agent import ImitationWatcherCombatAgent
from spire_bot.ml.train import train_imitation_model


class FirstLegal:
    def select_action(self, env):
        return int(np.flatnonzero(env.mask())[0])


class PipelineTest(unittest.TestCase):
    def test_notebook(self):
        path = Path(__file__).resolve().parents[1] / "notebooks/train_watcher_imitation.ipynb"
        notebook = json.loads(path.read_text())
        self.assertEqual(notebook["nbformat"], 4)
        for cell in notebook["cells"]:
            if cell["cell_type"] == "code":
                compile("".join(cell["source"]), str(path), "exec")
        try:
            import nbformat
        except ImportError:
            return
        nbformat.validate(notebook)

    def test_uncertain_model_never_calls_search(self):
        env = sts_env.Env()
        env.reset(9, 0, False, "WATCHER")
        agent = ImitationFullRunAgent()
        policy = agent.combat_agent
        # Uniform logits would have triggered the old confidence fallback.
        with torch.no_grad():
            for parameter in policy.model.parameters():
                parameter.zero_()
        combat_steps = 0
        with patch.object(WatcherCombatSearchAgent, "select_action",
                          side_effect=AssertionError("unexpected search")):
            while not env.done and env.steps < 80:
                combat = bool(env.observe()[7])
                legal = np.flatnonzero(env.mask())
                action = agent.select_action(env)
                if combat:
                    combat_steps += 1
                    if len(legal) > 1 and sts_env.ACT_END_TURN in legal:
                        self.assertEqual(action, legal[0])
                self.assertTrue(env.step(action))
        self.assertGreater(policy.model_actions, 0)
        self.assertEqual(combat_steps, policy.model_actions + policy.forced_actions
                         + policy.choice_actions)
        agent.reset()
        self.assertEqual((policy.model_actions, policy.forced_actions, policy.choice_actions),
                         (0, 0, 0))

    def test_pipeline(self):
        teacher = FirstLegal()
        with tempfile.TemporaryDirectory() as tmp:
            data = Path(tmp) / "tiny.npz"
            checkpoint = Path(tmp) / "policy.pt"
            for seed in (10001, 10500):
                with self.assertRaisesRegex(ValueError, "Held-out"):
                    collect_imitation_dataset(teacher, teacher, [1, seed], data)
                self.assertFalse(data.exists())
            count = collect_imitation_dataset(teacher, teacher, range(1, 6), data, max_steps=70)
            dataset = ImitationDataset(data)
            self.assertEqual(len(dataset), count)
            self.assertEqual(set(dataset.seeds.tolist()), set(range(1, 6)))
            self.assertEqual(dataset.states.shape, (count, STATE_DIM))
            self.assertEqual(dataset.actions.shape[1], ACTION_DIM)
            self.assertTrue(np.all(np.diff(dataset.offsets) > 1))
            batch = collate_fn(list(dataset))
            states, actions, mask, labels = batch
            self.assertTrue(mask.gather(1, labels[:, None]).all())
            self.assertFalse(mask.all())
            history = train_imitation_model(data, checkpoint, epochs=2, batch_size=32)
            self.assertEqual(len(history), 2)
            self.assertEqual(history, json.loads(checkpoint.with_suffix(".json").read_text()))
            agent = ImitationWatcherCombatAgent(checkpoint)
            agent.reset()
            meta = agent.metadata
            self.assertEqual(meta["device"], "cuda" if torch.cuda.is_available() else "cpu")
            self.assertTrue(set(meta["train_seeds"]).isdisjoint(meta["val_seeds"]))
            self.assertEqual(meta["metrics"]["val_loss"], min(r["val_loss"] for r in history))
            logits = agent.model(states, actions, mask)
            self.assertTrue(torch.isneginf(logits[~mask]).all())
            self.assertTrue(torch.isfinite(logits[mask]).all())
            env = sts_env.Env()
            env.reset(9, 0, False, "WATCHER")
            moves = 0
            while not env.done and env.steps < 80:
                if env.observe()[7]:
                    state, rows, legal = encode_decision(env)
                    self.assertEqual(state.shape, (STATE_DIM,))
                    self.assertEqual(rows.shape, (len(legal), ACTION_DIM))
                    np.testing.assert_array_equal(legal, np.flatnonzero(env.mask()))
                    action = agent.select_action(env)
                    self.assertTrue(env.is_valid(action))
                    moves += 1
                else:
                    action = teacher.select_action(env)
                env.step(action)
            self.assertGreater(moves, 5)
            print(f"{count} decisions, {meta['device']}, {moves} legal combat moves")
