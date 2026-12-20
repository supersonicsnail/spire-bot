"""Run with scripts/dev.sh python -m pytest -q tests/test_ml_pipeline.py."""

import json
import tempfile
import unittest
from unittest.mock import patch
from pathlib import Path

import numpy as np
import sts_env
import torch

from spire_bot.agents.full_run import ImitationFullRunAgent
from spire_bot.macro import WatcherMacroAgent
from spire_bot.search.combat_search import WatcherCombatSearchAgent
from spire_bot.ml import FEATURE_VERSION
from spire_bot.ml.dataset import (ImitationDataset, _check_seeds, collate_fn,
                                  collect_imitation_dataset, merge_datasets)
from spire_bot.ml.features import ACTION_DIM, STATE_DIM, encode_decision, encode_obs
from spire_bot.ml.imitation_agent import ImitationWatcherCombatAgent
from spire_bot.ml.layout import END_TURN_COL
from spire_bot.ml.model import WatcherCombatPolicyNet
from spire_bot.ml.train import train_imitation_model

DRAW = sts_env.OBS_LAYOUT["draw"][0]


class FirstLegal:
    def select_action(self, env):
        return int(np.flatnonzero(env.mask())[0])


class PublicEnv:
    """Exposes only the public observation and legal mask: no clone, no step."""

    def __init__(self, env):
        self._env = env

    def observe(self):
        return self._env.observe()

    def mask(self):
        return self._env.mask()


def combat_states(seed=105, limit=60, max_steps=900):
    """Public End-Turn-legal combat states from a Search-played run."""
    env = sts_env.Env()
    env.reset(seed, 0, False, "WATCHER")
    teacher, macro = WatcherCombatSearchAgent(), WatcherMacroAgent()
    out = []
    while not env.done and env.steps < max_steps and len(out) < limit:
        obs = env.observe()
        legal = np.flatnonzero(env.mask())
        if obs[7] and len(legal) > 1 and sts_env.ACT_END_TURN in legal:
            out.append((obs.copy(), legal))
        env.step((teacher if obs[7] else macro).select_action(env))
    return out


class FeatureTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.states = combat_states()

    def test_dimensions_and_values(self):
        self.assertGreater(len(self.states), 20)
        for obs, legal in self.states:
            state, rows, ids = encode_obs(obs, legal)
            self.assertEqual(state.shape, (STATE_DIM,))
            self.assertEqual(rows.shape, (len(legal), ACTION_DIM))
            np.testing.assert_array_equal(ids, legal)
            self.assertTrue(np.isfinite(state).all() and np.isfinite(rows).all())
            # Exactly one End Turn row, flagged in its column.
            self.assertEqual(rows[:, END_TURN_COL].sum(), 1)
            self.assertEqual(rows[list(legal).index(sts_env.ACT_END_TURN), END_TURN_COL], 1)

    def test_draw_pile_order_is_never_read(self):
        """Any permutation of the (public, sorted) draw pile gives identical features."""
        rng = np.random.default_rng(0)
        checked = 0
        for obs, legal in self.states:
            pile = obs[DRAW:DRAW + 128].reshape(64, 2)
            n = int((pile[:, 0] > 0).sum())
            if n < 2:
                continue
            shuffled = obs.copy()
            shuffled[DRAW:DRAW + 2 * n] = pile[rng.permutation(n)].ravel()
            a, b = encode_obs(obs, legal), encode_obs(shuffled, legal)
            np.testing.assert_array_equal(a[0], b[0])
            np.testing.assert_array_equal(a[1], b[1])
            checked += 1
        self.assertGreater(checked, 5)

    def test_encoder_reads_only_public_observation(self):
        env = sts_env.Env()
        env.reset(105, 0, False, "WATCHER")
        macro = WatcherMacroAgent()
        while not env.observe()[7]:
            env.step(macro.select_action(env))
        public = PublicEnv(env)  # any clone/step/other attribute raises AttributeError
        state, rows, legal = encode_decision(public)
        np.testing.assert_array_equal(legal, np.flatnonzero(env.mask()))
        state2, rows2, _ = encode_obs(env.observe(), legal)
        np.testing.assert_array_equal(state, state2)
        np.testing.assert_array_equal(rows, rows2)


class ModelTest(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(0)
        self.model = WatcherCombatPolicyNet(STATE_DIM, ACTION_DIM).eval()
        states = combat_states(limit=6)
        enc = [encode_obs(o, l) for o, l in states]
        self.batch = [(torch.from_numpy(s), torch.from_numpy(r)) for s, r, _ in enc]

    def test_padding_mask_matches_unpadded(self):
        states = torch.stack([s for s, _ in self.batch])
        actions = torch.nn.utils.rnn.pad_sequence([r for _, r in self.batch], batch_first=True)
        counts = torch.tensor([len(r) for _, r in self.batch])
        mask = torch.arange(actions.size(1)) < counts[:, None]
        self.assertFalse(mask.all())
        with torch.no_grad():
            padded = self.model(states, actions, mask)
            for i, (s, r) in enumerate(self.batch):
                torch.testing.assert_close(padded[i, :len(r)], self.model(s, r), atol=1e-5, rtol=1e-4)
        self.assertTrue(torch.isneginf(padded[~mask]).all())
        self.assertTrue(torch.isfinite(padded[mask]).all())

    def test_candidates_compare_and_permute(self):
        s, r = self.batch[0]
        perm = torch.randperm(len(r))
        with torch.no_grad():
            base = self.model(s, r)
            torch.testing.assert_close(self.model(s, r[perm]), base[perm], atol=1e-5, rtol=1e-4)
            # Cross-candidate attention: removing a rival changes the others' scores.
            fewer = self.model(s, r[1:])
        self.assertFalse(torch.allclose(fewer, base[1:], atol=1e-6))
        params = sum(p.numel() for p in self.model.parameters())
        self.assertTrue(250_000 <= params <= 800_000, params)


class GuardTest(unittest.TestCase):
    def test_seed_guards(self):
        for seeds in ([10001], [10500], [101, 10250]):
            with self.assertRaisesRegex(ValueError, "Held-out"):
                _check_seeds(seeds)
        for seeds in ([10000], [12000], [0]):
            with self.assertRaisesRegex(ValueError, "1..9999"):
                _check_seeds(seeds)
        with self.assertRaisesRegex(ValueError, "Dev seeds"):
            _check_seeds([50, 200], allow_dev=False)
        self.assertEqual(_check_seeds([101, 9999], allow_dev=False), [101, 9999])

    def test_collection_and_training_refuse_reserved_seeds(self):
        teacher = FirstLegal()
        with tempfile.TemporaryDirectory() as tmp:
            data = Path(tmp) / "tiny.npz"
            for seed in (10001, 10500, 1, 100):
                with self.assertRaises(ValueError):
                    collect_imitation_dataset(teacher, teacher, [101, seed], data)
                self.assertFalse(data.exists())
            # A tampered archive with a held-out seed is refused at load time.
            collect_imitation_dataset(teacher, teacher, [101, 102], data, max_steps=60)
            with np.load(data) as part:
                arrays = dict(part)
            arrays["seeds"] = arrays["seeds"].copy()
            arrays["seeds"][0] = 10042
            bad = Path(tmp) / "bad.npz"
            np.savez(bad, **arrays)
            with self.assertRaisesRegex(ValueError, "Held-out"):
                ImitationDataset(bad)
            with self.assertRaisesRegex(ValueError, "Held-out"):
                train_imitation_model(bad, Path(tmp) / "x.pt", epochs=1)


class PipelineTest(unittest.TestCase):
    def test_notebook(self):
        path = Path(__file__).resolve().parents[1] / "notebooks/train_watcher_imitation.ipynb"
        notebook = json.loads(path.read_text())
        self.assertEqual(notebook["nbformat"], 4)
        for cell in notebook["cells"]:
            if cell["cell_type"] == "code":
                compile("".join(cell["source"]), str(path), "exec")

    def test_pipeline_with_dagger(self):
        teacher = FirstLegal()
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp) / "base.npz"
            checkpoint = Path(tmp) / "policy.pt"
            count = collect_imitation_dataset(teacher, teacher, range(101, 106), base, max_steps=70)
            dataset = ImitationDataset(base)
            self.assertEqual(len(dataset), count)
            self.assertEqual(set(dataset.seeds.tolist()), set(range(101, 106)))
            self.assertEqual(dataset.states.shape, (count, STATE_DIM))
            self.assertEqual(dataset.actions.shape[1], ACTION_DIM)
            self.assertTrue(np.all(np.diff(dataset.offsets) > 1))
            states, actions, mask, labels = collate_fn(list(dataset))
            self.assertTrue(mask.gather(1, labels[:, None]).all())
            history = train_imitation_model(base, checkpoint, epochs=2, batch_size=32, val_fraction=.4)
            self.assertEqual(len(history), 2)
            self.assertEqual(history, json.loads(checkpoint.with_suffix(".json").read_text()))
            # DAgger: the student plays, the teacher labels, then aggregate and retrain.
            student = ImitationWatcherCombatAgent(checkpoint)
            dagger = Path(tmp) / "dagger.npz"
            n = collect_imitation_dataset(teacher, teacher, range(106, 109), dagger, max_steps=70,
                                          student_agent=student, source=1)
            self.assertGreater(student.model_actions, 0)
            merged = Path(tmp) / "all.npz"
            self.assertEqual(merge_datasets([base, dagger], merged), count + n)
            both = ImitationDataset(merged)
            self.assertEqual(int((both.source == 1).sum()), n)
            if torch.cuda.is_available():
                # Host-memory gathering (very large datasets) matches on-device gathering.
                from spire_bot.ml.train import _Device
                cuda = torch.device("cuda")
                fast, host = _Device(both, cuda), _Device(both, cuda, max_gpu_bytes=0)
                self.assertTrue(host.host_actions and not fast.host_actions)
                ids = np.arange(min(64, len(both)))
                for a, b in zip(fast.gather(ids), host.gather(ids)):
                    self.assertTrue(torch.equal(a, b))
            history_path = Path(tmp) / "history.json"
            train_imitation_model([base, dagger], checkpoint, epochs=1, batch_size=32,
                                  history_path=history_path)
            self.assertEqual(len(json.loads(history_path.read_text())), 1)
            agent = ImitationWatcherCombatAgent(checkpoint)
            meta = agent.metadata
            self.assertEqual(meta["device"], "cuda" if torch.cuda.is_available() else "cpu")
            self.assertTrue(set(meta["train_seeds"]).isdisjoint(meta["val_seeds"]))
            self.assertEqual(meta["dagger_decisions"], n)
            env = sts_env.Env()
            env.reset(109, 0, False, "WATCHER")
            moves = 0
            while not env.done and env.steps < 80:
                if env.observe()[7]:
                    action = agent.select_action(PublicEnv(env))
                    self.assertTrue(env.is_valid(action))
                    moves += 1
                else:
                    action = teacher.select_action(env)
                env.step(action)
            self.assertGreater(moves, 5)


class ZeroSearchTest(unittest.TestCase):
    def test_committed_checkpoint_plays_without_search(self):
        agent = ImitationFullRunAgent()
        policy = agent.combat_agent
        self.assertEqual(FEATURE_VERSION, 4)
        self.assertFalse(any(isinstance(v, WatcherCombatSearchAgent) for v in vars(policy).values()))
        env = sts_env.Env()
        env.reset(9, 0, False, "WATCHER")
        combat_steps = 0
        boom = AssertionError("unexpected search")
        with patch.object(WatcherCombatSearchAgent, "select_action", side_effect=boom), \
                patch.object(WatcherCombatSearchAgent, "_search", side_effect=boom), \
                patch.object(WatcherCombatSearchAgent, "__init__", side_effect=boom):
            while not env.done and env.steps < 400:
                combat = bool(env.observe()[7])
                # The combat policy sees only observe() and mask(): it cannot clone or step.
                action = (policy.select_action(PublicEnv(env)) if combat
                          else agent.macro_agent.select_action(env))
                combat_steps += combat
                self.assertTrue(env.step(action))
        self.assertGreater(policy.model_actions, 10)
        self.assertEqual(combat_steps, policy.model_actions + policy.forced_actions
                         + policy.choice_actions)
        self.assertLess(1000 * policy.model_seconds / policy.model_actions, 25)

    def test_uniform_scores_pick_first_legal(self):
        agent = ImitationFullRunAgent()
        policy = agent.combat_agent
        with torch.no_grad():
            for parameter in policy.model.parameters():
                parameter.zero_()
        policy.refresh()
        env = sts_env.Env()
        env.reset(9, 0, False, "WATCHER")
        while not env.done and env.steps < 80:
            legal = np.flatnonzero(env.mask())
            if env.observe()[7]:
                action = policy.select_action(env)
                if len(legal) > 1 and sts_env.ACT_END_TURN in legal:
                    self.assertEqual(action, legal[0])
            else:
                action = agent.macro_agent.select_action(env)
            self.assertTrue(env.step(action))
        self.assertGreater(policy.model_actions, 0)
        agent.reset()
        self.assertEqual((policy.model_actions, policy.forced_actions, policy.choice_actions), (0, 0, 0))
