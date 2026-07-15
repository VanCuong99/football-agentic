import json

from agentic_football.agentcore_official_app import invoke
from agentic_football.official_adapter import (
    OFFICIAL_COMMAND_TYPES,
    agent_command_to_official,
    handle_official_invocation,
    internal_position_to_official,
    official_position_to_internal,
    official_state_to_game_state,
)
from agentic_football.schema import ActionType, AgentCommand, Vector2
from agentic_football.tactics import compact_state_for_prompt, find_player, shape_position
from agentic_football.schema import StrategyConfig, TacticalPlan


def official_payload(player_id: int = 3, team_id: int = 0, possession_agent_id: str = "home_3") -> dict:
    return {
        "prompt": json.dumps(
            {
                "teamId": team_id,
                "myPlayers": [player_id],
                "engine": "heuristic",
                "gameState": {
                    "gameTime": 24,
                    "playMode": 1,
                    "score": {"home": 0, "away": 0},
                    "ball": {
                        "position": {"x": 18, "y": 0},
                        "velocity": {"x": 3, "y": -1},
                        "possessionAgentId": possession_agent_id,
                        "isFree": False,
                    },
                    "players": [
                        {"agentId": "home_0", "teamCode": "home", "position": {"x": -48, "y": 0}, "velocity": {"x": 0, "y": 0}, "stamina": 100},
                        {"agentId": "home_1", "teamCode": "home", "position": {"x": -24, "y": -10}, "stamina": 91},
                        {"agentId": "home_2", "teamCode": "home", "position": {"x": 0, "y": 0}, "stamina": 84},
                        {"agentId": "agentId_3", "teamCode": "home", "position": {"x": 18, "y": 0}, "velocity": {"x": 1, "y": 0}, "stamina": 73, "currentAction": 5, "isSprinting": True},
                        {"agentId": "home_4", "teamCode": "home", "position": {"x": 24, "y": 12}, "stamina": 80},
                        {"agentId": "away_0", "teamCode": "away", "position": {"x": 48, "y": 0}, "stamina": 100},
                        {"agentId": "away_1", "teamCode": "away", "position": {"x": 26, "y": -9}, "stamina": 88},
                        {"agentId": "away_2", "teamCode": "away", "position": {"x": 10, "y": 0}, "stamina": 82},
                        {"agentId": "agentId_3", "teamCode": "away", "position": {"x": -10, "y": -12}, "velocity": {"x": -1, "y": 1}, "stamina": 75},
                        {"agentId": "away_4", "teamCode": "away", "position": {"x": -12, "y": 12}, "stamina": 75},
                    ],
                },
            }
        )
    }


def test_official_coordinate_roundtrip() -> None:
    internal = official_position_to_internal({"x": 0, "y": 0})
    assert round(internal.x, 3) == 52.5
    assert round(internal.y, 3) == 34.0
    assert internal_position_to_official(internal) == {"x": 0.0, "y": 0.0}


def test_official_state_maps_roles_and_possession() -> None:
    state = official_state_to_game_state(json.loads(official_payload()["prompt"])["gameState"])

    assert state.ball.owner_player_id == "home-fwd1"
    assert len(state.players) == 10
    assert next(player for player in state.players if player.id == "home-gk").role == "goalkeeper"
    assert next(player for player in state.players if player.id == "home-def").role == "defender"
    assert next(player for player in state.players if player.id == "home-mid").role == "midfielder"
    assert next(player for player in state.players if player.id == "home-fwd2").role == "striker"
    assert next(player for player in state.players if player.id == "home-fwd1").has_ball is True


def test_ambiguous_agent_id_uses_invocation_team_for_controlled_player() -> None:
    home_state = official_state_to_game_state(json.loads(official_payload(team_id=0, possession_agent_id="agentId_3")["prompt"])["gameState"], team_id=0, controlled_index=3)
    away_state = official_state_to_game_state(json.loads(official_payload(team_id=1, possession_agent_id="agentId_3")["prompt"])["gameState"], team_id=1, controlled_index=3)

    assert home_state.ball.owner_player_id == "home-fwd1"
    assert away_state.ball.owner_player_id == "away-fwd1"


def test_old_possession_player_id_uses_invocation_team_and_proximity() -> None:
    prompt = json.loads(official_payload(team_id=1)["prompt"])
    game_state = prompt["gameState"]
    game_state["ball"].pop("possessionAgentId", None)
    game_state["ball"]["possessionPlayerId"] = 3
    game_state["ball"]["position"] = {"x": -10, "y": -12}

    state = official_state_to_game_state(game_state, team_id=1, controlled_index=3)

    assert state.ball.owner_player_id == "away-fwd1"


def test_official_invocation_falls_back_for_string_team_id() -> None:
    payload = official_payload(player_id=1, team_id=0)
    prompt = json.loads(payload["prompt"])
    prompt["teamId"] = "home"
    payload["prompt"] = json.dumps(prompt)

    commands = invoke(payload)

    assert len(commands) == 1
    assert commands[0]["teamId"] == 0
    assert commands[0]["playerId"] == 1
    assert commands[0]["commandType"] in OFFICIAL_COMMAND_TYPES


def test_official_invocation_has_last_resort_for_malformed_payload() -> None:
    commands = invoke({"prompt": {"teamId": object(), "myPlayers": ["bad"], "gameState": "bad"}})

    assert commands == [
        {
            "commandType": "SET_STANCE",
            "playerId": 0,
            "teamId": 0,
            "parameters": {"stance": 0},
            "duration": 0,
        }
    ] or commands[0]["commandType"] in OFFICIAL_COMMAND_TYPES


def test_official_state_preserves_velocity_and_prompt_metadata() -> None:
    state = official_state_to_game_state(json.loads(official_payload()["prompt"])["gameState"], team_id=0, controlled_index=3)
    player = find_player(state, "home-fwd1")
    snapshot = compact_state_for_prompt(state, player, StrategyConfig())

    assert state.play_mode == 1
    assert state.ball.vx != 0
    assert player.vx != 0
    assert player.current_action == "5"
    assert player.is_sprinting is True
    assert snapshot["play_mode"] == 1
    assert snapshot["ball_is_free"] is False


def test_official_state_accepts_string_and_numeric_current_actions() -> None:
    prompt = json.loads(official_payload()["prompt"])

    for current_action in ("DRIBBLE", 5, 0):
        prompt["gameState"]["players"][3]["currentAction"] = current_action
        state = official_state_to_game_state(prompt["gameState"], team_id=0, controlled_index=3)

        assert find_player(state, "home-fwd1").current_action == str(current_action)


def test_agent_command_maps_to_official_command_shape() -> None:
    command = AgentCommand(
        player_id="home-fwd1",
        action=ActionType.PASS,
        target_player_id="home-fwd2",
        power=0.6,
        risk=0.2,
    )

    official = agent_command_to_official(command, team_id=0, fallback_player_index=3)

    assert official == {
        "commandType": "PASS",
        "playerId": 3,
        "teamId": 0,
        "parameters": {"target_player_id": 4, "type": "GROUND"},
        "duration": 0,
    }


def test_clear_maps_to_valid_official_fallback_command() -> None:
    command = AgentCommand(
        player_id="home-def",
        action=ActionType.CLEAR,
        target_position=Vector2(x=105, y=34),
        power=0.7,
        risk=0.2,
    )

    official = agent_command_to_official(command, team_id=0, fallback_player_index=1)

    assert official["commandType"] == "SHOOT"
    assert official["parameters"]["power"] >= 0.85
    assert official["commandType"] in OFFICIAL_COMMAND_TYPES


def test_pass_can_target_goalkeeper_player_zero() -> None:
    command = AgentCommand(
        player_id="home-def",
        action=ActionType.PASS,
        target_player_id="home-gk",
        power=0.4,
        risk=0.1,
    )

    official = agent_command_to_official(command, team_id=0, fallback_player_index=1)

    assert official["commandType"] == "PASS"
    assert official["parameters"]["target_player_id"] == 0


def test_pass_fallback_never_targets_self() -> None:
    for player_index in range(5):
        command = AgentCommand(player_id=f"home-p{player_index}", action=ActionType.PASS, target_player_id="unknown")
        official = agent_command_to_official(command, team_id=0, fallback_player_index=player_index)
        assert official["parameters"]["target_player_id"] != player_index


def test_official_forward_archetypes_do_not_collapse_to_same_shape() -> None:
    state = official_state_to_game_state(json.loads(official_payload()["prompt"])["gameState"], team_id=0, controlled_index=3)
    fwd1 = find_player(state, "home-fwd1")
    fwd2 = find_player(state, "home-fwd2")

    fwd1_target = shape_position(fwd1, state, StrategyConfig(), TacticalPlan.CONTROL)
    fwd2_target = shape_position(fwd2, state, StrategyConfig(), TacticalPlan.CONTROL)

    assert fwd1.archetype == "inside_creator"
    assert fwd2.archetype == "far_post_pivo"
    assert fwd1_target != fwd2_target


def test_official_invocation_returns_command_list() -> None:
    commands = handle_official_invocation(official_payload())

    assert len(commands) == 1
    assert commands[0]["commandType"] in OFFICIAL_COMMAND_TYPES
    assert commands[0]["commandType"] != "SET_STANCE"
    assert commands[0]["teamId"] == 0
    assert commands[0]["playerId"] == 3
    assert "parameters" in commands[0]


def test_official_agentcore_invoke_uses_official_adapter() -> None:
    commands = invoke(official_payload(player_id=2))

    assert len(commands) == 1
    assert commands[0]["commandType"] in OFFICIAL_COMMAND_TYPES
    assert commands[0]["playerId"] == 2


def test_all_local_actions_map_to_valid_official_command_arrays() -> None:
    examples = [
        AgentCommand(player_id="home-fwd1", action=ActionType.MOVE, target_position=Vector2(x=70, y=34)),
        AgentCommand(player_id="home-fwd1", action=ActionType.SUPPORT, target_position=Vector2(x=70, y=20)),
        AgentCommand(player_id="home-fwd1", action=ActionType.DRIBBLE, target_position=Vector2(x=75, y=34)),
        AgentCommand(player_id="home-fwd1", action=ActionType.PASS, target_player_id="home-mid"),
        AgentCommand(player_id="home-fwd1", action=ActionType.SHOOT, target_position=Vector2(x=105, y=34)),
        AgentCommand(player_id="home-fwd1", action=ActionType.PRESS, target_position=Vector2(x=55, y=34)),
        AgentCommand(player_id="home-fwd1", action=ActionType.MARK, target_player_id="away-fwd1", target_position=Vector2(x=55, y=34)),
        AgentCommand(player_id="home-fwd1", action=ActionType.INTERCEPT, target_position=Vector2(x=55, y=34)),
        AgentCommand(player_id="home-fwd1", action=ActionType.TACKLE),
        AgentCommand(player_id="home-fwd1", action=ActionType.CLEAR, target_position=Vector2(x=105, y=34)),
        AgentCommand(player_id="home-fwd1", action=ActionType.HOLD),
    ]

    for command in examples:
        official = agent_command_to_official(command, team_id=0, fallback_player_index=3)
        assert official["commandType"] in OFFICIAL_COMMAND_TYPES
        assert official["playerId"] == 3
        assert isinstance(official["parameters"], dict)
