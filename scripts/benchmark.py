"""Paired A0 evaluation. Default to development seeds."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path
from time import perf_counter

import torch

from spire_bot.agents import RandomAgent
from spire_bot.agents.full_run import SearchFullRunAgent, ImitationFullRunAgent
from spire_bot.agents.scripted_agent import ScriptedFullRunAgent
from spire_bot.eval.benchmark import (
    TUNING_SEEDS, HELD_OUT_SEEDS, _play, _start, combat_starts, summarize,
)


def initialize(include_ml):
    global agents
    torch.set_num_threads(1)
    agents = dict(Random=RandomAgent(), Scripted=ScriptedFullRunAgent(),
                  Search=SearchFullRunAgent())
    if include_ml:
        agents["Imitation"] = ImitationFullRunAgent()


def play(env, agent, combat_only):
    row = _play(env, agent, combat_only, 10000)
    if isinstance(agent, ImitationFullRunAgent):
        policy = agent.combat_agent
        row.update(model_actions=policy.model_actions, forced_actions=policy.forced_actions,
                   choice_actions=policy.choice_actions)
    return row


def paired(seed):
    # Select the fight number before playing. If the reference dies early,
    # take its last encounter. Clone the same state for every policy.
    starts = list(combat_starts(seed, 1 + (seed - 1) % 10))
    result = {}
    for name, agent in agents.items():
        fight = play(starts[-1].clone(), agent, True)
        fight["fight_number"] = len(starts)
        result[name] = (fight, play(_start(seed), agent, False))
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--held-out", action="store_true")
    parser.add_argument("--without-ml", action="store_true")
    args = parser.parse_args()
    if args.held_out and args.without_ml:
        parser.error("Held-out evaluation requires all policies")
    seeds = HELD_OUT_SEEDS if args.held_out else TUNING_SEEDS
    prefix = "results/heldout_500" if args.held_out else "runs/tuning"
    start = perf_counter()
    with ProcessPoolExecutor(5, initializer=initialize, initargs=(not args.without_ml,)) as pool:
        pairs = []
        for i, pair in enumerate(pool.map(paired, seeds), 1):
            pairs.append(pair)
            if i % 50 == 0:
                print(i, "paired seeds", flush=True)
    for index, mode in enumerate(("combat", "fullrun")):
        results = {}
        for name in pairs[0]:
            rows = [pair[name][index] for pair in pairs]
            summary = summarize(rows, name, "full" if index else "combat", None)["summary"]
            del summary["wall_time_seconds"]
            results[name] = dict(summary=summary, runs=rows)
        base = results["Scripted"]["summary"]["mean_hp_lost_per_combat"]
        for name, data in results.items():
            summary = data["summary"]
            summary["hp_reduction_vs_scripted"] = 1 - summary["mean_hp_lost_per_combat"] / base
            print(mode, name, summary)
        path = Path(f"{prefix}_{mode}.json")
        path.parent.mkdir(exist_ok=True, parents=True)
        path.write_text(json.dumps(dict(mode=mode, ascension=0, character="Watcher",
                                       agents=results), indent=2, allow_nan=False) + "\n")
    print("Elapsed seconds", perf_counter() - start)
