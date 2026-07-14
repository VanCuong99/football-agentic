import pytest
from pydantic import ValidationError

from agentic_football.schema import ActionType, AgentCommand, GameState, Vector2


def test_action_type_matches_event_command_surface() -> None:
    assert {action.value for action in ActionType} == {
        "pass",
        "shoot",
        "dribble",
        "press",
        "mark",
        "intercept",
        "tackle",
        "clear",
        "move",
        "support",
        "hold",
    }


def test_pass_requires_target_player() -> None:
    with pytest.raises(ValidationError):
        AgentCommand(player_id="home-fwd1", action=ActionType.PASS)


def test_move_requires_target_position() -> None:
    with pytest.raises(ValidationError):
        AgentCommand(player_id="home-mid", action=ActionType.MOVE)


def test_valid_shoot_command() -> None:
    command = AgentCommand(
        player_id="home-fwd1",
        action=ActionType.SHOOT,
        target_position=Vector2(x=105, y=34),
        power=0.9,
        risk=0.4,
    )
    assert command.action == ActionType.SHOOT


def test_agent_command_forbids_extra_fields() -> None:
    with pytest.raises(ValidationError):
        AgentCommand.model_validate(
            {
                "player_id": "home-fwd1",
                "action": "hold",
                "unexpected": "not allowed",
            }
        )


def test_game_state_normalizes_possession_invariants() -> None:
    state = GameState.model_validate(
        {
            "tick": 0,
            "time_seconds": 0,
            "ball": {"x": 10, "y": 34, "owner_player_id": "home-gk", "is_free": True},
            "players": [
                {"id": "home-gk", "team": "home", "role": "goalkeeper", "x": 10, "y": 34, "has_ball": False},
                {"id": "away-gk", "team": "away", "role": "goalkeeper", "x": 95, "y": 34, "has_ball": False},
            ],
        }
    )

    assert state.ball.is_free is False
    assert [player.id for player in state.players if player.has_ball] == ["home-gk"]
