"""A0 Watcher evaluation. Use tuning seeds until policies are frozen.

Run with python -m spire_bot.eval.benchmark --mode full --output tuning.json
or call evaluate(agent, seeds, mode="combat") for a combat-only policy.
"""
import argparse
import json
from pathlib import Path
from statistics import mean, median
from time import perf_counter

import sts_env as sts

from spire_bot.agents import BaseAgent, RandomAgent
from spire_bot.agents.base import in_combat
from spire_bot.agents.scripted_agent import ScriptedFullRunAgent, ScriptedWatcherCombatAgent

TUNING_SEEDS = tuple(range(1, 101))
HELD_OUT_SEEDS = tuple(range(10001, 10501))


def _start(seed):
    env = sts.Env()
    env.record = True
    env.reset(seed, ascension=0, final_act=False, character="watcher")
    return env


def _step(env, action):
    if not env.step(action):
        raise ValueError(f"Illegal action {action} at seed {env.seed}, step {env.steps}")


def combat_starts(seed, fights_per_seed=1, max_steps=10000):
    """Clone fights on one fixed scripted route, independent of candidate play."""
    env = _start(seed)
    reference = ScriptedFullRunAgent()
    count = 0
    was_fighting = False
    while not env.done:
        fighting = in_combat(env)
        if fighting and not was_fighting:
            yield env.clone()
            count += 1
            if count == fights_per_seed:
                return
        if env.steps >= max_steps:
            raise RuntimeError(f"Reference route exceeded step limit on seed {seed}")
        was_fighting = fighting
        _step(env, reference.select_action(env))


def _play(env, agent, combat_only, max_steps):
    agent.reset()
    actions = 0
    seconds = 0.
    while not env.done and (not combat_only or in_combat(env)):
        if actions >= max_steps:
            raise RuntimeError(f"{agent.name} exceeded {max_steps} actions on seed {env.seed}")
        start = perf_counter()
        action = agent.select_action(env)
        seconds += perf_counter() - start
        _step(env, action)
        actions += 1

    episode = env.episode()
    fights = [f for f in episode["path"] if f["fought"]]
    if combat_only:
        fights = fights[-1:]
    # The log captures HP before post-battle rewards and act-transition healing.
    row = dict(seed=env.seed, floor=env.floor, actions=actions, decision_seconds=seconds,
               combats=len(fights), survived=sum(f["hp_after"] > 0 for f in fights),
               hp_lost=sum(max(0, f["hp_before"] - f["hp_after"]) for f in fights))
    if combat_only:
        row["encounter"] = fights[0]["encounter"]
    else:
        row["won"] = env.won
        row["acts_cleared"] = 3 if env.won else episode["act"] - 1
    return row


def evaluate(agent: BaseAgent, seeds=TUNING_SEEDS, *, mode="full", output=None,
             fights_per_seed=1, max_steps=10000):
    """Rates are fractions. HP loss is net per fight, floored at zero.

    Step limits and illegal actions fail the benchmark instead of counting as losses.
    Timing excludes fixture generation from decision time, but includes it in wall time.
    """
    if mode not in ("full", "combat") or fights_per_seed < 1:
        raise ValueError("Expected full or combat mode and positive fights_per_seed")
    start = perf_counter()
    rows = []
    for seed in seeds:
        if mode == "full":
            rows.append(_play(_start(int(seed)), agent, False, max_steps))
        else:
            for env in combat_starts(int(seed), fights_per_seed, max_steps):
                rows.append(_play(env, agent, True, max_steps))
    if not rows:
        raise ValueError("No evaluation episodes")
    result = summarize(rows, agent.name, mode, perf_counter() - start)
    if output is not None:
        path = Path(output)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    return result


def summarize(rows, name, mode, elapsed):
    combats = sum(r["combats"] for r in rows)
    actions = sum(r["actions"] for r in rows)
    summary = dict(
        episodes=len(rows), combats=combats, actions=actions,
        mean_hp_lost_per_combat=sum(r["hp_lost"] for r in rows) / combats if combats else None,
        combat_survival_rate=sum(r["survived"] for r in rows) / combats if combats else None,
        mean_decision_ms=1000 * sum(r["decision_seconds"] for r in rows) / actions,
        wall_time_seconds=elapsed,
    )
    if mode == "full":
        floors = [r["floor"] for r in rows]
        summary.update(mean_floor=mean(floors), median_floor=median(floors),
                       win_rate=mean(r["won"] for r in rows))
        for act in (1, 2, 3):
            summary[f"act_{act}_clear_rate"] = mean(r["acts_cleared"] >= act for r in rows)
    return dict(agent=name, mode=mode, character="watcher", ascension=0,
                  final_act=False, summary=summary, runs=rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--agent", choices=["scripted", "random"], default="scripted")
    parser.add_argument("--mode", choices=["full", "combat"], default="full")
    parser.add_argument("--split", choices=["tuning", "held-out"], default="tuning")
    parser.add_argument("--fights-per-seed", type=int, default=1)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    seeds = TUNING_SEEDS if args.split == "tuning" else HELD_OUT_SEEDS
    if args.agent == "random":
        agent = RandomAgent()
    else:
        agent = ScriptedFullRunAgent() if args.mode == "full" else ScriptedWatcherCombatAgent()
    result = evaluate(agent, seeds, mode=args.mode, output=args.output,
                      fights_per_seed=args.fights_per_seed)
    print(json.dumps(result["summary"], indent=2))


if __name__ == "__main__":
    main()
