import json

from agentic_football import cli
from agentic_football.cli import build_parser, load_team_config, mirror_archetypes_for_away
from agentic_football.schema import MatchReport, MatchMetrics, PlayerArchetype, Score, StrategyConfig


def test_team_config_loads_player_archetypes(tmp_path) -> None:
    config_path = tmp_path / "team.json"
    config_path.write_text(
        json.dumps(
            {
                "strategy": {"press_radius": 18.0},
                "players": [
                    {"id": "home-gk", "role": "goalkeeper", "archetype": "sweeper_keeper"},
                    {"id": "home-def", "role": "defender", "archetype": "fixo_cover"},
                ],
            }
        ),
        encoding="utf-8",
    )

    config = load_team_config(str(config_path))

    assert config.strategy.press_radius == 18.0
    assert config.archetypes["home-gk"] == PlayerArchetype.SWEEPER_KEEPER
    assert config.archetypes["home-def"] == PlayerArchetype.FIXO_COVER


def test_mirror_archetypes_for_away() -> None:
    mirrored = mirror_archetypes_for_away(
        {
            "home-gk": PlayerArchetype.SWEEPER_KEEPER,
            "home-fwd2": PlayerArchetype.FAR_POST_PIVO,
            "neutral": PlayerArchetype.TEMPO_ALA,
        }
    )

    assert mirrored == {
        "away-gk": PlayerArchetype.SWEEPER_KEEPER,
        "away-fwd2": PlayerArchetype.FAR_POST_PIVO,
    }


def test_benchmark_accepts_strategy_config(monkeypatch, tmp_path, capsys) -> None:
    config_path = tmp_path / "team.json"
    config_path.write_text(
        json.dumps(
            {
                "strategy": {"press_radius": 19.0},
                "players": [{"id": "home-fwd2", "archetype": "far_post_pivo"}],
            }
        ),
        encoding="utf-8",
    )
    calls = []

    def fake_simulate(**kwargs):
        calls.append(kwargs)
        return MatchReport(
            seed=kwargs["seed"],
            ticks=kwargs["ticks"],
            final_score=Score(),
            metrics=MatchMetrics(decisions=10),
            winner=None,
        )

    monkeypatch.setattr(cli, "simulate", fake_simulate)

    args = build_parser().parse_args(["benchmark", "--matches", "1", "--ticks", "8", "--strategy", str(config_path)])
    args.func(args)
    capsys.readouterr()

    assert calls[0]["home_strategy"] == StrategyConfig(press_radius=19.0)
    assert calls[0]["away_strategy"] == StrategyConfig(press_radius=19.0)
    assert calls[0]["home_archetypes"] == {"home-fwd2": PlayerArchetype.FAR_POST_PIVO}
    assert calls[0]["away_archetypes"] == {"away-fwd2": PlayerArchetype.FAR_POST_PIVO}


def test_simulate_mirrors_strategy_for_competitive_local_match(monkeypatch, tmp_path, capsys) -> None:
    config_path = tmp_path / "team.json"
    config_path.write_text(
        json.dumps(
            {
                "strategy": {"press_radius": 18.0},
                "players": [{"id": "home-fwd1", "archetype": "inside_creator"}],
            }
        ),
        encoding="utf-8",
    )
    calls = []

    def fake_simulate(**kwargs):
        calls.append(kwargs)
        return MatchReport(
            seed=kwargs["seed"],
            ticks=kwargs["ticks"],
            final_score=Score(),
            metrics=MatchMetrics(decisions=10),
            winner=None,
        )

    monkeypatch.setattr(cli, "simulate", fake_simulate)

    args = build_parser().parse_args(["simulate", "--ticks", "8", "--strategy", str(config_path)])
    args.func(args)
    capsys.readouterr()

    kwargs = calls[0]
    assert kwargs["home_strategy"] == StrategyConfig(press_radius=18.0)
    assert kwargs["away_strategy"] == StrategyConfig(press_radius=18.0)
    assert kwargs["home_archetypes"] == {"home-fwd1": PlayerArchetype.INSIDE_CREATOR}
    assert kwargs["away_archetypes"] == {"away-fwd1": PlayerArchetype.INSIDE_CREATOR}


def test_replay_accepts_explicit_home_and_away_strategy(monkeypatch, tmp_path, capsys) -> None:
    home_path = tmp_path / "home.json"
    away_path = tmp_path / "away.json"
    output = tmp_path / "match.html"
    home_path.write_text(json.dumps({"strategy": {"press_radius": 19.0}, "players": [{"id": "home-fwd2", "archetype": "far_post_pivo"}]}), encoding="utf-8")
    away_path.write_text(json.dumps({"strategy": {"press_radius": 21.0}, "players": [{"id": "away-fwd1", "archetype": "inside_creator"}]}), encoding="utf-8")
    calls = []

    def fake_generate_replay(output_path, **kwargs):
        calls.append((output_path, kwargs))
        return {
            "output": str(output_path),
            "summary": {
                "score": {"home": 0, "away": 0},
                "decisions": 10,
                "invalid_commands": 0,
                "fallbacks": 0,
                "timeout_fallbacks": 0,
                "p50_latency_ms": 0.1,
                "p95_latency_ms": 0.2,
            },
        }

    monkeypatch.setattr(cli, "generate_replay", fake_generate_replay)

    args = build_parser().parse_args(
        [
            "replay",
            "--ticks",
            "1",
            "--home-strategy",
            str(home_path),
            "--away-strategy",
            str(away_path),
            "--output",
            str(output),
        ]
    )
    args.func(args)
    capsys.readouterr()

    kwargs = calls[0][1]
    assert kwargs["home_strategy"] == StrategyConfig(press_radius=19.0)
    assert kwargs["away_strategy"] == StrategyConfig(press_radius=21.0)
    assert kwargs["home_archetypes"] == {"home-fwd2": PlayerArchetype.FAR_POST_PIVO}
    assert kwargs["away_archetypes"] == {"away-fwd1": PlayerArchetype.INSIDE_CREATOR}


def test_replay_mirrors_strategy_for_competitive_local_match(monkeypatch, tmp_path, capsys) -> None:
    config_path = tmp_path / "team.json"
    output = tmp_path / "match.html"
    config_path.write_text(
        json.dumps(
            {
                "strategy": {"press_radius": 17.0},
                "players": [{"id": "home-mid", "archetype": "tempo_ala"}],
            }
        ),
        encoding="utf-8",
    )
    calls = []

    def fake_generate_replay(output_path, **kwargs):
        calls.append((output_path, kwargs))
        return {
            "output": str(output_path),
            "summary": {
                "score": {"home": 0, "away": 0},
                "decisions": 10,
                "invalid_commands": 0,
                "fallbacks": 0,
                "timeout_fallbacks": 0,
                "p50_latency_ms": 0.1,
                "p95_latency_ms": 0.2,
            },
        }

    monkeypatch.setattr(cli, "generate_replay", fake_generate_replay)

    args = build_parser().parse_args(["replay", "--ticks", "1", "--strategy", str(config_path), "--output", str(output)])
    args.func(args)
    capsys.readouterr()

    kwargs = calls[0][1]
    assert kwargs["home_strategy"] == StrategyConfig(press_radius=17.0)
    assert kwargs["away_strategy"] == StrategyConfig(press_radius=17.0)
    assert kwargs["home_archetypes"] == {"home-mid": PlayerArchetype.TEMPO_ALA}
    assert kwargs["away_archetypes"] == {"away-mid": PlayerArchetype.TEMPO_ALA}
    assert kwargs["away_label"] == f"mirror:{config_path}"
