"""Stage 2 hill-climb round on development seeds only.

    scripts/dev.sh python scripts/stage2_dev.py --label "round 1: neow fix"

Plays SearchFullRunAgent on dev seeds 1-100 (or a narrower dev slice), prints a
summary with failure diagnostics and appends the round to
results/watcher_a0_stage2_dev.json. Held-out seeds are refused outright.
"""
import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
import json
import os
from pathlib import Path
from statistics import mean, median
from time import perf_counter

import sts_env as sts

from spire_bot.agents.base import block, in_combat
from spire_bot.agents.full_run import SearchFullRunAgent
from spire_bot.eval.benchmark import _start, _step

DEV = range(1, 101)
LOG = Path("results/watcher_a0_stage2_dev.json")
BUDGET = tuple(map(int, os.environ["SEARCH_BUDGET"].split(","))) if os.environ.get("SEARCH_BUDGET") else None


def run(seed):
    if seed not in DEV:
        raise ValueError(f"Seed {seed} is outside the development split 1-100")
    env = _start(seed)
    agent = SearchFullRunAgent()
    if BUDGET:
        agent.combat_agent.node_budget, agent.combat_agent.hard_budget = BUDGET
    agent.reset()
    search = agent.combat_agent
    actions = searches = truncated = 0
    seconds = 0.
    hard_searches = hard_truncated = 0
    while not env.done:
        if actions >= 10000:
            raise RuntimeError(f"Step limit on seed {seed}")
        start = perf_counter()
        action = agent.select_action(env)
        seconds += perf_counter() - start
        if in_combat(env) and search.search_stats["nodes_expanded"]:
            searches += 1
            full = search.search_stats["nodes_expanded"] >= search.last_budget
            truncated += full
            if env.observe()[8] in (4, 7):  # ELITE, BOSS
                hard_searches += 1
                hard_truncated += full
        _step(env, action)
        actions += 1
    ep = env.episode()
    g = block(env.observe(), "global")[0].astype(int)
    potions = [sts.POTION_NAMES[p - 1] for p in g[17:17 + g[16]] if p > 1]
    fights = [f for f in ep["path"] if f["fought"]]
    return dict(
        seed=seed, won=env.won, floor=env.floor,
        acts_cleared=3 if env.won else ep["act"] - 1,
        actions=actions, decision_seconds=seconds,
        searches=searches, truncated=truncated,
        hard_searches=hard_searches, hard_truncated=hard_truncated,
        death=None if env.won else ep["death"], hp_lost=sum(max(0, f["hp_before"] - f["hp_after"]) for f in fights),
        boss_fights=[(f["encounter"], f["hp_before"], f["hp_after"]) for f in fights if f["room"] == "BOSS"],
        elites=[(f["encounter"], f["hp_before"], f["hp_after"]) for f in fights if f["room"] == "ELITE"],
        deck=ep["deck"], relics=ep["relics"], potions_held=potions,
        potions_used=ep["potions_used"], upgrades=len(ep["upgrades"]),
        neow=[r["relic"] for r in ep["relics_gained"] if r["source"] == "neow"],
        rests=sum(1 for f in ep["path"] if f["room"] == "REST"),
        elites_by_act=[sum(1 for f in ep["path"] if f["room"] == "ELITE" and f["act"] == a) for a in (1, 2, 3)],
        smiths=sum(1 for u in ep["upgrades"] if u["source"] == "rest"),
    )


def summarize(rows):
    floors = [r["floor"] for r in rows]
    deaths = [r["death"] for r in rows if r["death"]]
    boss_deaths = sum(d["room"] == "BOSS" for d in deaths)
    actions = sum(r["actions"] for r in rows)
    searches = sum(r["searches"] for r in rows)
    hard = sum(r["hard_searches"] for r in rows)
    return dict(
        episodes=len(rows),
        win_rate=mean(r["won"] for r in rows),
        act_1_clear_rate=mean(r["acts_cleared"] >= 1 for r in rows),
        act_2_clear_rate=mean(r["acts_cleared"] >= 2 for r in rows),
        act_3_clear_rate=mean(r["acts_cleared"] >= 3 for r in rows),
        mean_floor=mean(floors), median_floor=median(floors),
        boss_deaths=boss_deaths, elite_deaths=sum(d["room"] == "ELITE" for d in deaths),
        hallway_deaths=sum(d["room"] == "MONSTER" for d in deaths),
        mean_decision_ms=1000 * sum(r["decision_seconds"] for r in rows) / actions,
        truncation_rate=sum(r["truncated"] for r in rows) / max(1, searches),
        hard_truncation_rate=sum(r["hard_truncated"] for r in rows) / max(1, hard),
        mean_upgrades=mean(r["upgrades"] for r in rows),
        mean_smiths=mean(r["smiths"] for r in rows),
        mean_rests=mean(r["rests"] for r in rows),
        act1_elites=mean(r["elites_by_act"][0] for r in rows),
        mean_deck_size=mean(len(r["deck"]) for r in rows),
        died_with_potions=sum(bool(r["potions_held"]) for r in rows if not r["won"]),
        top_killers=Counter(d["encounter"] for d in deaths).most_common(12),
        neow=Counter(n for r in rows for n in r["neow"]).most_common(8),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--label", required=True)
    parser.add_argument("--first", type=int, default=1)
    parser.add_argument("--last", type=int, default=100)
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--no-log", action="store_true")
    parser.add_argument("--runs", help="Also write per-run rows to this path")
    args = parser.parse_args()
    seeds = list(range(args.first, args.last + 1))
    if not seeds or any(s not in DEV for s in seeds):
        parser.error("Only development seeds 1-100 are allowed")
    start = perf_counter()
    with ProcessPoolExecutor(args.workers) as pool:
        rows = list(pool.map(run, seeds))
    summary = summarize(rows)
    summary["wall_time_seconds"] = perf_counter() - start
    print(json.dumps(summary, indent=1))
    if args.runs:
        Path(args.runs).write_text(json.dumps(rows, indent=1) + "\n")
    if args.no_log or (args.first, args.last) != (1, 100):
        return
    log = json.loads(LOG.read_text()) if LOG.exists() else dict(
        description="Stage 2 hill-climb on dev seeds 1-100 (SearchFullRunAgent, A0 Watcher).",
        baselines={"v1": {"win_rate": .04, "mean_floor": 29.65},
                   "stage1": {"win_rate": .08, "act_1_clear_rate": .81, "act_2_clear_rate": .31,
                              "act_3_clear_rate": .08, "mean_floor": 32.27}},
        rounds=[])
    log["rounds"].append(dict(round=len(log["rounds"]) + 1, label=args.label, summary=summary))
    LOG.write_text(json.dumps(log, indent=1) + "\n")


if __name__ == "__main__":
    main()
