from __future__ import annotations

from dataclasses import dataclass

from .schema import StrategyConfig
from .simulator import simulate


@dataclass(frozen=True)
class OptimizationResult:
    name: str
    strategy: StrategyConfig
    score: float
    wins: int
    goals_for: int
    goals_against: int
    p95_latency_ms: float
    worst_opponent: str
    worst_goal_diff: int


PRESETS: dict[str, StrategyConfig] = {
    "balanced": StrategyConfig(),
    "tuned_compact_finish": StrategyConfig(
        press_radius=12.0,
        shoot_score_threshold=0.52,
        pass_score_threshold=0.52,
        risk_tolerance=0.44,
        defensive_line=27.0,
    ),
    "high_press": StrategyConfig(press_radius=22.0, defensive_line=38.0, risk_tolerance=0.62, counter_attack_bias=0.68),
    "compact_counter": StrategyConfig(press_radius=12.0, defensive_line=24.0, pass_score_threshold=0.42, counter_attack_bias=0.80),
    "shoot_early": StrategyConfig(shoot_distance=32.0, shoot_score_threshold=0.48, risk_tolerance=0.68),
    "safe_pass": StrategyConfig(pass_score_threshold=0.56, risk_tolerance=0.34, support_width=14.0),
}


def optimize(trials: int = 10, ticks: int = 90, seed: int = 7) -> list[OptimizationResult]:
    results: list[OptimizationResult] = []
    for name, strategy in PRESETS.items():
        wins = 0
        goals_for = 0
        goals_against = 0
        p95_values: list[float] = []
        opponent_items = [(opponent_name, opponent) for opponent_name, opponent in PRESETS.items() if opponent_name != name]
        matchup_goal_diffs: dict[str, int] = {}
        for opponent_index, (_, opponent) in enumerate(opponent_items):
            opponent_name = opponent_items[opponent_index][0]
            matchup_for = 0
            matchup_against = 0
            for index in range(trials):
                base_seed = seed + opponent_index * 10_000 + index * 4
                for kickoff in ("home", "away"):
                    home_report = simulate(
                        ticks=ticks,
                        seed=base_seed + (0 if kickoff == "home" else 1),
                        home_strategy=strategy,
                        away_strategy=opponent,
                        kickoff_team=kickoff,
                    )
                    home_summary = home_report.summary()
                    goals_for += home_report.final_score.home
                    goals_against += home_report.final_score.away
                    matchup_for += home_report.final_score.home
                    matchup_against += home_report.final_score.away
                    wins += 1 if home_report.winner == "home" else 0
                    p95_values.append(home_summary["p95_latency_ms"])

                    away_report = simulate(
                        ticks=ticks,
                        seed=base_seed + (2 if kickoff == "home" else 3),
                        home_strategy=opponent,
                        away_strategy=strategy,
                        kickoff_team=kickoff,
                    )
                    away_summary = away_report.summary()
                    goals_for += away_report.final_score.away
                    goals_against += away_report.final_score.home
                    matchup_for += away_report.final_score.away
                    matchup_against += away_report.final_score.home
                    wins += 1 if away_report.winner == "away" else 0
                    p95_values.append(away_summary["p95_latency_ms"])
            matchup_goal_diffs[opponent_name] = matchup_for - matchup_against
        score = wins * 3.0 + (goals_for - goals_against) + goals_for * 0.2
        p95 = sorted(p95_values)[int((len(p95_values) - 1) * 0.95)] if p95_values else 0.0
        worst_opponent = min(matchup_goal_diffs, key=matchup_goal_diffs.get) if matchup_goal_diffs else "none"
        results.append(
            OptimizationResult(
                name=name,
                strategy=strategy,
                score=score,
                wins=wins,
                goals_for=goals_for,
                goals_against=goals_against,
                p95_latency_ms=p95,
                worst_opponent=worst_opponent,
                worst_goal_diff=matchup_goal_diffs.get(worst_opponent, 0),
            )
        )
    return sorted(results, key=lambda item: item.score, reverse=True)
