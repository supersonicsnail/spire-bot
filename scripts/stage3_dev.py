"""Stage 3: benchmark a pure-imitation checkpoint on development seeds 1-100.

    scripts/dev.sh python scripts/stage3_dev.py --checkpoint artifacts/watcher_imitation_best.pt \
        --label "base imitation"

The network makes every non-forced End-Turn-legal combat move (zero search
fallback); the shared macro policy handles map, rewards, shops and events.
Appends the summary to results/watcher_a0_stage3_dev.json. Only dev seeds are
accepted; held-out seeds 10001-10500 are refused.
"""
import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path
from statistics import mean, median
from time import perf_counter

DEV = range(1, 101)
# Extra model-selection seeds: never collected, labelled or trained on (--split val2).
VAL2 = range(2501, 2801)
LOG = Path("results/watcher_a0_stage3_dev.json")
CHECKPOINT = None


def init(checkpoint):
    global CHECKPOINT
    import torch
    torch.set_num_threads(1)
    CHECKPOINT = checkpoint


def run(seed):
    from spire_bot.agents.full_run import ImitationFullRunAgent
    from spire_bot.eval.benchmark import _start, _step

    if seed not in DEV and seed not in VAL2:
        raise ValueError(f"Seed {seed} is outside the development splits 1-100 and 2501-2800")
    env = _start(seed)
    agent = ImitationFullRunAgent(CHECKPOINT)
    agent.reset()
    policy = agent.combat_agent
    actions, seconds = 0, 0.
    while not env.done:
        if actions >= 10000:
            raise RuntimeError(f"Step limit on seed {seed}")
        start = perf_counter()
        action = agent.select_action(env)
        seconds += perf_counter() - start
        _step(env, action)
        actions += 1
    ep = env.episode()
    fights = [f for f in ep["path"] if f["fought"]]
    return dict(
        seed=seed, won=env.won, floor=env.floor, acts_cleared=3 if env.won else ep["act"] - 1,
        actions=actions, decision_seconds=seconds, model_actions=policy.model_actions,
        model_seconds=policy.model_seconds, forced_actions=policy.forced_actions,
        choice_actions=policy.choice_actions, death=None if env.won else ep["death"],
        hp_lost=sum(max(0, f["hp_before"] - f["hp_after"]) for f in fights), combats=len(fights),
    )


def summarize(rows):
    deaths = [r["death"] for r in rows if r["death"]]
    actions = sum(r["actions"] for r in rows)
    model = sum(r["model_actions"] for r in rows)
    return dict(
        episodes=len(rows),
        win_rate=mean(r["won"] for r in rows),
        act_1_clear_rate=mean(r["acts_cleared"] >= 1 for r in rows),
        act_2_clear_rate=mean(r["acts_cleared"] >= 2 for r in rows),
        act_3_clear_rate=mean(r["acts_cleared"] >= 3 for r in rows),
        mean_floor=mean(r["floor"] for r in rows),
        median_floor=median(r["floor"] for r in rows),
        mean_hp_lost_per_combat=sum(r["hp_lost"] for r in rows) / max(1, sum(r["combats"] for r in rows)),
        boss_deaths=sum(d["room"] == "BOSS" for d in deaths),
        elite_deaths=sum(d["room"] == "ELITE" for d in deaths),
        hallway_deaths=sum(d["room"] == "MONSTER" for d in deaths),
        mean_decision_ms=1000 * sum(r["decision_seconds"] for r in rows) / actions,
        mean_model_decision_ms=1000 * sum(r["model_seconds"] for r in rows) / max(1, model),
        model_actions=model,
        forced_actions=sum(r["forced_actions"] for r in rows),
        choice_actions=sum(r["choice_actions"] for r in rows),
        top_killers=Counter(d["encounter"] for d in deaths).most_common(10),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--checkpoint", default="artifacts/watcher_imitation_best.pt")
    parser.add_argument("--label", required=True)
    parser.add_argument("--first", type=int, default=1)
    parser.add_argument("--last", type=int, default=100)
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--no-log", action="store_true")
    parser.add_argument("--split", choices=["dev", "val2"], default="dev",
                        help="val2: seeds 2501-2800 for model selection (never logged)")
    args = parser.parse_args()
    if args.split == "val2":
        args.first, args.last, args.no_log = VAL2[0], VAL2[-1], True
    seeds = list(range(args.first, args.last + 1))
    if not seeds or any(s not in (DEV if args.split == "dev" else VAL2) for s in seeds):
        parser.error("Only development seeds 1-100 (or --split val2) are allowed")
    start = perf_counter()
    with ProcessPoolExecutor(args.workers, initializer=init, initargs=(args.checkpoint,)) as pool:
        rows = list(pool.map(run, seeds))
    summary = summarize(rows)
    summary["wall_time_seconds"] = perf_counter() - start
    print(json.dumps(summary, indent=1))
    if args.no_log or (args.first, args.last) != (1, 100):
        return
    log = json.loads(LOG.read_text()) if LOG.exists() else dict(
        description="Stage 3 pure imitation (zero search fallback) on dev seeds 1-100, A0 Watcher.",
        baselines={"v2_search": {"win_rate": .22, "act_1_clear_rate": .94, "act_2_clear_rate": .64,
                                 "mean_floor": 41.49},
                   "v1_imitation_dev": {"mean_floor": 22.43}},
        rounds=[])
    log["rounds"].append(dict(round=len(log["rounds"]) + 1, label=args.label,
                              checkpoint=args.checkpoint, summary=summary))
    LOG.write_text(json.dumps(log, indent=1) + "\n")


if __name__ == "__main__":
    main()
