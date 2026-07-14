from agentic_football.replay import frame_payload, generate_replay, product_metrics
from agentic_football.schema import ActionType, AgentCommand, PlayerArchetype, StrategyConfig, Vector2
from agentic_football.simulator import FootballMatch, MatchConfig


def test_generate_replay_writes_html(tmp_path) -> None:
    output = tmp_path / "match.html"

    result = generate_replay(output, ticks=2, seed=7, kickoff_team="home")

    text = output.read_text(encoding="utf-8")
    assert output.exists()
    assert "Agentic Football Match Replay" in text
    assert "const REPLAY_DATA" in text
    assert "Completed Tick Commands" in text
    assert "Player Stamina" in text
    assert "team aggregate avg" in text
    assert "<th>Stamina</th>" in text
    assert "<th>Delta</th>" in text
    assert "<th>Power</th>" in text
    assert "<th>Risk</th>" in text
    assert "Resolved" in text
    assert "Status" in text
    assert "Match Timeline" in text
    assert "final_whistle" in text
    assert "Full time. No further commands." in text
    assert "Inside Creator" in text
    assert "Far-post Pivo" in text
    assert "scrollIntoView" not in text
    assert result["summary"]["decisions"] == 20
    assert result["summary"]["invalid_commands"] == 0
    assert "home-gk" in result["summary"]["final_player_stamina"]


def test_frame_payload_keeps_action_count_snapshot() -> None:
    match = FootballMatch(MatchConfig(kickoff_team="home"))
    initial = frame_payload(match, completed_tick=None)

    match.step()

    assert initial["metrics"]["action_counts"] == {"home": {}, "away": {}}


def test_generate_replay_accepts_mirrored_away_config(tmp_path) -> None:
    output = tmp_path / "match.html"

    result = generate_replay(
        output,
        ticks=1,
        seed=7,
        kickoff_team="home",
        home_strategy=StrategyConfig(press_radius=18.0),
        away_strategy=StrategyConfig(press_radius=18.0),
        home_archetypes={"home-fwd2": PlayerArchetype.FAR_POST_PIVO},
        away_archetypes={"away-fwd2": PlayerArchetype.FAR_POST_PIVO},
    )

    assert output.exists()
    assert result["summary"]["decisions"] == 10


def test_frame_payload_marks_goal_restart_event(monkeypatch) -> None:
    match = FootballMatch(MatchConfig(kickoff_team="home"))
    monkeypatch.setattr(match.rng, "random", lambda: 0.0)
    shooter = next(player for player in match.state.players if player.id == "home-fwd1")
    shooter.x = 95.0
    shooter.y = 34.0
    match._set_possession(shooter.id)

    match._apply_commands(
        [
            AgentCommand(player_id="home-fwd1", action=ActionType.SHOOT, target_position=Vector2(x=105.0, y=34.0), power=1.0, risk=0.2),
        ]
    )
    frame = frame_payload(match, completed_tick=0)

    assert match.state.play_mode == "kickoff"
    assert frame["play_mode"] == "goal"
    assert frame["events"][0]["type"] == "goal"
    assert frame["events"][0]["scorer"] == "home-fwd1"
    assert frame["events"][0]["restart_team"] == "away"
    assert frame["ball"]["owner_player_id"] is None
    assert frame["ball"]["x"] == 105.0
    assert frame["resolutions"][0]["status"] == "executed"
    assert frame["resolutions"][0]["resolved_action"] == "shoot"


def test_frame_payload_marks_loose_ball_claim_event() -> None:
    match = FootballMatch(MatchConfig(kickoff_team="home"))

    match._drop_ball(Vector2(x=95.8, y=34.0))
    match._resolve_loose_ball()
    frame = frame_payload(match, completed_tick=0)

    assert frame["events"][0]["type"] == "loose_claim"
    assert frame["events"][0]["player"] == "away-gk"
    assert frame["ball"]["owner_player_id"] == "away-gk"
    assert next(player for player in frame["players"] if player["id"] == "away-gk")["current_action"] == "claim"


def test_frame_payload_marks_goalkeeper_save_event(monkeypatch) -> None:
    match = FootballMatch(MatchConfig(kickoff_team="home"))
    random_values = iter([0.99, 0.0])
    monkeypatch.setattr(match.rng, "random", lambda: next(random_values))
    shooter = next(player for player in match.state.players if player.id == "home-fwd2")
    shooter.x = 84.0
    shooter.y = 34.0
    match._set_possession(shooter.id)

    match._attempt_shot(
        shooter,
        AgentCommand(player_id=shooter.id, action=ActionType.SHOOT, target_position=Vector2(x=105.0, y=34.0), power=0.75, risk=0.2),
    )
    frame = frame_payload(match, completed_tick=0)

    assert frame["events"][0]["type"] == "save"
    assert frame["events"][0]["goalkeeper"] == "away-gk"
    assert frame["events"][0]["shot_by"] == "home-fwd2"
    assert frame["ball"]["owner_player_id"] == "away-gk"
    assert next(player for player in frame["players"] if player["id"] == "away-gk")["current_action"] == "save"


def test_product_metrics_cover_demo_value() -> None:
    frames = [
        {"play_mode": "kickoff", "ball": {"x": 52.5, "y": 34.0, "owner_player_id": "home-fwd1", "is_free": False}, "events": []},
        {"play_mode": "live", "ball": {"x": 76.0, "y": 30.0, "owner_player_id": "home-fwd2", "is_free": False}, "events": [{"type": "pass_completed"}]},
        {"play_mode": "kickoff", "ball": {"x": 24.0, "y": 38.0, "owner_player_id": "away-fwd1", "is_free": False}, "events": [{"type": "goal"}]},
        {"play_mode": "live", "ball": {"x": 14.0, "y": 34.0, "owner_player_id": None, "is_free": False}, "events": [{"type": "turnover"}, {"type": "pass_intercepted"}]},
        {
            "play_mode": "goal_kick",
            "ball": {"x": 40.0, "y": 34.0, "owner_player_id": None, "is_free": True},
            "events": [{"type": "restart"}, {"type": "final_whistle"}],
            "metrics": {"turnovers": {"home": 3, "away": 2}},
        },
    ]

    metrics = product_metrics(frames)

    assert metrics["home_final_third_entries"] == 1
    assert metrics["away_final_third_entries"] == 1
    assert metrics["away_final_third_frames"] == 2
    assert metrics["goal_events"] == 1
    assert metrics["possession_frames"] == {"home": 2, "away": 1, "loose": 2}
    assert metrics["max_ownerless_stretch"] == 2
    assert metrics["ownerless_penalty_area_frames"] == 1
    assert metrics["ownerless_non_free_frames"] == 1
    assert metrics["possession_changes"] == 1
    assert metrics["owner_changes"] == 2
    assert metrics["pass_events"] == 2
    assert metrics["turnover_events"] == 5
    assert metrics["restart_events"] == 1
    assert metrics["restart_setup_frames"] == 1
    assert metrics["live_restart_events"] == 0
    assert metrics["final_whistle_events"] == 1


def test_frame_payload_exposes_command_resolution_status() -> None:
    match = FootballMatch(MatchConfig(kickoff_team="home"))

    match.step()
    frame = frame_payload(match, completed_tick=0)

    assert len(frame["resolutions"]) == 10
    assert {item["status"] for item in frame["resolutions"]} <= {"executed", "superseded", "ignored", "failed"}
    assert all(item["status"] != "pending" for item in frame["resolutions"])
