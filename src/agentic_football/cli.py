from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from .optimizer import optimize
from .replay import generate_replay
from .schema import PlayerArchetype, StrategyConfig
from .simulator import simulate
from .official_scaffold import scaffold_official_agents


@dataclass(frozen=True)
class LoadedTeamConfig:
    strategy: StrategyConfig
    archetypes: dict[str, PlayerArchetype]


def load_team_config(path: str | None) -> LoadedTeamConfig:
    if not path:
        return LoadedTeamConfig(strategy=StrategyConfig(), archetypes={})
    payload = json.loads(Path(path).read_text(encoding="utf-8"))
    archetypes: dict[str, PlayerArchetype] = {}
    for player in payload.get("players", []):
        player_id = player.get("id")
        archetype = player.get("archetype")
        if player_id and archetype:
            archetypes[player_id] = PlayerArchetype(archetype)
    return LoadedTeamConfig(strategy=StrategyConfig.from_mapping(payload.get("strategy", payload)), archetypes=archetypes)


def load_strategy(path: str | None) -> StrategyConfig:
    return load_team_config(path).strategy


def mirror_archetypes_for_away(archetypes: dict[str, PlayerArchetype]) -> dict[str, PlayerArchetype]:
    mirrored: dict[str, PlayerArchetype] = {}
    for player_id, archetype in archetypes.items():
        if player_id.startswith("home-"):
            mirrored[f"away-{player_id.removeprefix('home-')}"] = archetype
    return mirrored


def load_competitive_configs(strategy_path: str | None, home_strategy_path: str | None = None, away_strategy_path: str | None = None) -> tuple[LoadedTeamConfig, LoadedTeamConfig, str | None, str | None]:
    home_path = home_strategy_path or strategy_path
    home_config = load_team_config(home_path)
    away_config = load_team_config(away_strategy_path) if away_strategy_path else LoadedTeamConfig(
        strategy=home_config.strategy,
        archetypes=mirror_archetypes_for_away(home_config.archetypes),
    )
    return home_config, away_config, home_path, away_strategy_path


def print_json(data: Any) -> None:
    print(json.dumps(data, indent=2, sort_keys=True))


def run_simulate(args: argparse.Namespace) -> None:
    home_config, away_config, _, _ = load_competitive_configs(args.strategy, args.home_strategy, args.away_strategy)
    report = simulate(
        ticks=args.ticks,
        seed=args.seed,
        home_strategy=home_config.strategy,
        away_strategy=away_config.strategy,
        home_archetypes=home_config.archetypes,
        away_archetypes=away_config.archetypes,
    )
    summary = report.summary()
    if args.json:
        print_json(summary)
        return
    print(f"Final score: home {summary['score']['home']} - {summary['score']['away']} away")
    print(f"Winner: {summary['winner'] or 'draw'}")
    print(
        f"Decisions: {summary['decisions']} | invalid: {summary['invalid_commands']} | "
        f"fallbacks: {summary['fallbacks']} | timeouts: {summary['timeout_fallbacks']}"
    )
    print(f"Latency p50/p95: {summary['p50_latency_ms']}ms / {summary['p95_latency_ms']}ms")
    print(f"Shots: {summary['shots']}")
    print(f"Passes: {summary['passes']}")
    print(f"Final stamina: {summary['final_stamina']}")
    print("Action counts:")
    print_json(summary["action_counts"])


def run_benchmark(args: argparse.Namespace) -> None:
    home_config, away_config, _, _ = load_competitive_configs(args.strategy, args.home_strategy, args.away_strategy)
    reports = [
        simulate(
            ticks=args.ticks,
            seed=args.seed + index,
            home_strategy=home_config.strategy,
            away_strategy=away_config.strategy,
            home_archetypes=home_config.archetypes,
            away_archetypes=away_config.archetypes,
        )
        for index in range(args.matches)
    ]
    summaries = [report.summary() for report in reports]
    total_decisions = sum(item["decisions"] for item in summaries)
    invalid = sum(item["invalid_commands"] for item in summaries)
    fallbacks = sum(item["fallbacks"] for item in summaries)
    timeout_fallbacks = sum(item["timeout_fallbacks"] for item in summaries)
    p95 = max(item["p95_latency_ms"] for item in summaries) if summaries else 0
    tick_p95 = max(item["p95_tick_latency_ms"] for item in summaries) if summaries else 0
    home_goals = sum(item["score"]["home"] for item in summaries)
    away_goals = sum(item["score"]["away"] for item in summaries)
    home_stamina = sum(item["final_stamina"]["home"]["avg"] for item in summaries) / len(summaries) if summaries else 0
    away_stamina = sum(item["final_stamina"]["away"]["avg"] for item in summaries) / len(summaries) if summaries else 0
    print_json(
        {
            "matches": args.matches,
            "ticks_per_match": args.ticks,
            "decisions": total_decisions,
            "invalid_commands": invalid,
            "fallbacks": fallbacks,
            "timeout_fallbacks": timeout_fallbacks,
            "worst_match_p95_latency_ms": p95,
            "worst_match_p95_tick_latency_ms": tick_p95,
            "aggregate_score": {"home": home_goals, "away": away_goals},
            "avg_final_stamina": {"home": round(home_stamina, 3), "away": round(away_stamina, 3)},
        }
    )


def run_replay(args: argparse.Namespace) -> None:
    home_config, away_config, home_strategy_path, away_strategy_path = load_competitive_configs(args.strategy, args.home_strategy, args.away_strategy)
    output = Path(args.output) if args.output else Path("docs/replays") / f"match-seed-{args.seed}-ticks-{args.ticks}.html"
    result = generate_replay(
        output,
        ticks=args.ticks,
        seed=args.seed,
        home_strategy=home_config.strategy,
        away_strategy=away_config.strategy,
        home_archetypes=home_config.archetypes,
        away_archetypes=away_config.archetypes,
        kickoff_team=args.kickoff,
        home_label=home_strategy_path or "default",
        away_label=away_strategy_path or f"mirror:{home_strategy_path or 'default'}",
    )
    summary = result["summary"]
    print(f"Replay: {result['output']}")
    print(f"Final score: home {summary['score']['home']} - {summary['score']['away']} away")
    print(
        f"Decisions: {summary['decisions']} | invalid: {summary['invalid_commands']} | "
        f"fallbacks: {summary['fallbacks']} | timeouts: {summary['timeout_fallbacks']}"
    )
    print(f"Latency p50/p95: {summary['p50_latency_ms']}ms / {summary['p95_latency_ms']}ms")


def run_scaffold_official(args: argparse.Namespace) -> None:
    created = scaffold_official_agents(args.output)
    print(f"Generated {len(created)} official AgentCore agent folders under {args.output}")
    for path in created:
        print(path)


def run_optimize(args: argparse.Namespace) -> None:
    results = optimize(trials=args.trials, ticks=args.ticks, seed=args.seed)
    rows = [
        {
            "name": result.name,
            "score": round(result.score, 3),
            "wins": result.wins,
            "goals_for": result.goals_for,
            "goals_against": result.goals_against,
            "worst_opponent": result.worst_opponent,
            "worst_goal_diff": result.worst_goal_diff,
            "p95_latency_ms": result.p95_latency_ms,
            "strategy": result.strategy.model_dump(),
        }
        for result in results
    ]
    print_json(rows)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Agentic Football Cup local toolkit.")
    subcommands = parser.add_subparsers(dest="command", required=True)

    simulate_parser = subcommands.add_parser("simulate", help="Run one local 5v5 simulation.")
    simulate_parser.add_argument("--ticks", type=int, default=90)
    simulate_parser.add_argument("--seed", type=int, default=7)
    simulate_parser.add_argument("--strategy", default="config/team.json")
    simulate_parser.add_argument("--home-strategy")
    simulate_parser.add_argument("--away-strategy")
    simulate_parser.add_argument("--json", action="store_true")
    simulate_parser.set_defaults(func=run_simulate)

    benchmark_parser = subcommands.add_parser("benchmark", help="Run repeated matches for validity/latency metrics.")
    benchmark_parser.add_argument("--ticks", type=int, default=120)
    benchmark_parser.add_argument("--matches", type=int, default=5)
    benchmark_parser.add_argument("--seed", type=int, default=7)
    benchmark_parser.add_argument("--strategy", default="config/team.json")
    benchmark_parser.add_argument("--home-strategy")
    benchmark_parser.add_argument("--away-strategy")
    benchmark_parser.set_defaults(func=run_benchmark)

    replay_parser = subcommands.add_parser("replay", help="Generate a local HTML replay for one simulated match.")
    replay_parser.add_argument("--ticks", type=int, default=90)
    replay_parser.add_argument("--seed", type=int, default=7)
    replay_parser.add_argument("--strategy", default="config/team.json")
    replay_parser.add_argument("--home-strategy")
    replay_parser.add_argument("--away-strategy")
    replay_parser.add_argument("--kickoff", choices=["random", "home", "away"], default="random")
    replay_parser.add_argument("--output")
    replay_parser.set_defaults(func=run_replay)

    scaffold_parser = subcommands.add_parser("scaffold-official", help="Generate five official-compatible AgentCore agent folders.")
    scaffold_parser.add_argument("--output", default="build/official-agentcore")
    scaffold_parser.set_defaults(func=run_scaffold_official)

    optimize_parser = subcommands.add_parser("optimize", help="Evaluate strategy presets against the baseline.")
    optimize_parser.add_argument("--trials", type=int, default=10)
    optimize_parser.add_argument("--ticks", type=int, default=90)
    optimize_parser.add_argument("--seed", type=int, default=7)
    optimize_parser.set_defaults(func=run_optimize)

    return parser


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()
    args.func(args)
