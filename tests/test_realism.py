from statistics import mean, median
from pathlib import Path

from agentic_football.cli import load_competitive_configs
from agentic_football.replay import frame_payload, product_metrics
from agentic_football.simulator import FootballMatch, MatchConfig


SENTINEL_SEEDS = (0, 3, 11, 16, 22, 26)


def test_multi_seed_realism_gate() -> None:
    rows: list[dict[str, object]] = []
    outfield_stamina: list[float] = []
    stamina_by_role: dict[str, list[float]] = {"defender": [], "striker": []}
    strategy_path = Path(__file__).resolve().parents[1] / "config" / "team.json"
    home_config, away_config, _, _ = load_competitive_configs(str(strategy_path))

    for kickoff_team in ("home", "away"):
        for seed in SENTINEL_SEEDS:
            match = FootballMatch(
                MatchConfig(
                    ticks=90,
                    seed=seed,
                    kickoff_team=kickoff_team,
                    home_strategy=home_config.strategy,
                    away_strategy=away_config.strategy,
                    home_archetypes=home_config.archetypes,
                    away_archetypes=away_config.archetypes,
                )
            )
            frames = [frame_payload(match, completed_tick=None)]
            for _ in range(90):
                match.step()
                frames.append(frame_payload(match, completed_tick=match.state.tick - 1))
            metrics = product_metrics(frames)
            for player in match.state.players:
                if player.role.value != "goalkeeper":
                    outfield_stamina.append(player.stamina)
                if player.role.value in stamina_by_role:
                    stamina_by_role[player.role.value].append(player.stamina)
            rows.append(
                {
                    "score": match.state.score,
                    "shots": dict(match.metrics.shots),
                    "passes_attempted": sum(match.metrics.passes_attempted.values()),
                    "passes_completed": sum(match.metrics.passes_completed.values()),
                    "duels_attempted": sum(match.metrics.duels_attempted.values()),
                    "duels_won": sum(match.metrics.duels_won.values()),
                    "invalid": match.metrics.invalid_commands,
                    "fallbacks": match.metrics.fallbacks,
                    "timeouts": match.metrics.timeout_fallbacks,
                    "product": metrics,
                }
            )

    assert all(row["invalid"] == row["fallbacks"] == row["timeouts"] == 0 for row in rows)
    assert all(row["product"]["boundary_ownerless_frames"] == 0 for row in rows)
    assert max(row["product"]["max_ownerless_stretch"] for row in rows) <= 3
    assert max(row["product"]["max_static_ball_stretch"] for row in rows) <= 4
    assert max(row["product"]["max_goalkeeper_owner_stretch"] for row in rows) <= 3

    center_ratios = sorted(row["product"]["center_corridor_ratio"] for row in rows)
    assert mean(center_ratios) <= 0.67
    assert center_ratios[int((len(center_ratios) - 1) * 0.90)] <= 0.80

    home_widths = [row["product"]["median_team_width"]["home"] for row in rows]
    away_widths = [row["product"]["median_team_width"]["away"] for row in rows]
    assert mean(home_widths + away_widths) >= 20.0
    assert mean(home_widths) >= 18.5
    assert mean(away_widths) >= 18.5
    assert min(home_widths + away_widths) >= 10.0

    pass_rate = sum(row["passes_completed"] for row in rows) / sum(row["passes_attempted"] for row in rows)
    duel_rate = sum(row["duels_won"] for row in rows) / sum(row["duels_attempted"] for row in rows)
    assert 0.58 <= pass_rate <= 0.76
    assert 0.20 <= duel_rate <= 0.45

    home_shots = sum(row["shots"]["home"] for row in rows)
    away_shots = sum(row["shots"]["away"] for row in rows)
    assert 0.40 <= home_shots / (home_shots + away_shots) <= 0.60
    assert sum(abs(row["shots"]["home"] - row["shots"]["away"]) > 4 for row in rows) <= 2
    assert sum(row["shots"]["home"] == 0 or row["shots"]["away"] == 0 for row in rows) <= 1

    assert 0.45 <= median(outfield_stamina) <= 0.75
    assert min(outfield_stamina) >= 0.15
    defender_average = mean(stamina_by_role["defender"])
    striker_average = mean(stamina_by_role["striker"])
    assert defender_average - striker_average <= 0.30
