from __future__ import annotations

import json
import os
from typing import Any

from .invocation import build_agent, decide_with_timeout, fallback_command
from .schema import ActionType, AgentCommand, GameState, PlayerArchetype, PlayerRole, Score, StrategyConfig, Vector2


FIELD_X_MIN = -55.0
FIELD_X_MAX = 55.0
FIELD_Y_MIN = -35.0
FIELD_Y_MAX = 35.0
INTERNAL_FIELD_LENGTH = 105.0
INTERNAL_FIELD_WIDTH = 68.0
OFFICIAL_COMMAND_TYPES = {
    "MOVE_TO",
    "PASS",
    "SHOOT",
    "SLIDE_TACKLE",
    "PRESS_BALL",
    "INTERCEPT",
    "MARK",
    "FOLLOW_PLAYER",
    "GK_DISTRIBUTE",
    "SET_STANCE",
    "CLEAR_OVERRIDE",
    "RESET",
}


def handle_official_invocation(payload: dict[str, Any]) -> list[dict[str, Any]]:
    try:
        return _handle_official_invocation(payload)
    except Exception:
        return official_fallback_commands(payload)


def _handle_official_invocation(payload: dict[str, Any]) -> list[dict[str, Any]]:
    prompt_data = parse_official_prompt(payload)
    game_state_payload = prompt_data.get("gameState", {})
    team_id = official_team_id(prompt_data.get("teamId", 0))
    player_index = controlled_player_index(prompt_data)
    internal_state = official_state_to_game_state(game_state_payload, team_id=team_id, controlled_index=player_index)
    team_code = "home" if team_id == 0 else "away"
    player_id = internal_player_id(team_code, player_index)
    strategy = StrategyConfig.from_mapping(prompt_data.get("strategy"))
    engine = (prompt_data.get("engine") or os.getenv("AFC_AGENT_ENGINE") or "heuristic").lower()
    agent = build_agent(player_id, strategy, engine)
    result = decide_with_timeout(agent, internal_state, player_id)
    command = result.command if result.valid else fallback_command(internal_state, player_id, result.fallback_reason or "official fallback")
    return [agent_command_to_official(command, team_id, player_index)]


def official_fallback_commands(payload: dict[str, Any], reason: str = "official fallback") -> list[dict[str, Any]]:
    prompt_data = parse_official_prompt(payload)
    team_id = official_team_id(prompt_data.get("teamId", 0))
    player_index = controlled_player_index(prompt_data)
    try:
        internal_state = official_state_to_game_state(prompt_data.get("gameState", {}), team_id=team_id, controlled_index=player_index)
        team_code = "home" if team_id == 0 else "away"
        player_id = internal_player_id(team_code, player_index)
        command = fallback_command(internal_state, player_id, reason)
        return [agent_command_to_official(command, team_id, player_index)]
    except Exception:
        return [official_command("SET_STANCE", player_index, team_id, {"stance": 0})]


def parse_official_prompt(payload: dict[str, Any]) -> dict[str, Any]:
    prompt = payload.get("prompt", payload)
    if isinstance(prompt, str):
        try:
            parsed = json.loads(prompt)
        except json.JSONDecodeError:
            return {"gameState": {}, "teamId": 0, "myPlayers": [0]}
        return parsed if isinstance(parsed, dict) else {"gameState": {}, "teamId": 0, "myPlayers": [0]}
    return prompt if isinstance(prompt, dict) else {"gameState": {}, "teamId": 0, "myPlayers": [0]}


def controlled_player_index(prompt_data: dict[str, Any]) -> int:
    my_players = prompt_data.get("myPlayers") or prompt_data.get("my_players") or [0]
    if not isinstance(my_players, list) or not my_players:
        return 0
    try:
        return int(my_players[0])
    except (TypeError, ValueError):
        return 0


def official_state_to_game_state(payload: dict[str, Any], team_id: int = 0, controlled_index: int | None = None) -> GameState:
    payload = payload if isinstance(payload, dict) else {}
    team_id = official_team_id(team_id)
    ball = payload.get("ball", {})
    ball = ball if isinstance(ball, dict) else {}
    ball_position = official_position_to_internal(ball.get("position", {"x": 0.0, "y": 0.0}))
    ball_velocity = official_velocity_to_internal(ball.get("velocity", {}))
    players_payload = payload.get("players", [])
    players_payload = players_payload if isinstance(players_payload, list) else []
    owner_team, owner_index = possession_owner(ball, players_payload, team_id=team_id, controlled_index=controlled_index)
    players = []
    for player in players_payload:
        team = official_team_code(player)
        index = official_player_index(player)
        position = official_position_to_internal(player.get("position", {"x": 0.0, "y": 0.0}))
        velocity = official_velocity_to_internal(player.get("velocity", {}))
        stamina = normalize_stamina(player.get("stamina", 100.0))
        current_action = player.get("currentAction") if "currentAction" in player else player.get("current_action")
        player_id = internal_player_id(team, index)
        has_ball = owner_index == index and (owner_team is None or owner_team == team)
        players.append(
            {
                "id": player_id,
                "team": team,
                "role": official_player_role(index).value,
                "archetype": official_player_archetype(index).value,
                "x": position.x,
                "y": position.y,
                "vx": velocity["vx"],
                "vy": velocity["vy"],
                "stamina": stamina,
                "has_ball": has_ball,
                # The current sample emits numeric action enums; the local model
                # keeps this metadata textual for prompts and replay rendering.
                "current_action": str(current_action) if current_action is not None else None,
                "is_sprinting": player.get("isSprinting") if "isSprinting" in player else player.get("is_sprinting"),
            }
        )
    owner_id = internal_player_id(owner_team, owner_index) if owner_team is not None and owner_index is not None else None
    return GameState(
        tick=max(0, safe_int(payload.get("tick", payload.get("frame", 0)), 0)),
        time_seconds=max(0.0, safe_float(payload.get("gameTime", payload.get("time_seconds", 0.0)), 0.0)),
        score=Score.model_validate(payload.get("score", {}) if isinstance(payload.get("score", {}), dict) else {}),
        play_mode=payload.get("playMode", payload.get("play_mode")),
        ball={
            "x": ball_position.x,
            "y": ball_position.y,
            "vx": ball_velocity["vx"],
            "vy": ball_velocity["vy"],
            "owner_player_id": owner_id,
            "is_free": ball.get("isFree") if "isFree" in ball else ball.get("is_free"),
        },
        players=players or default_players(owner_team, owner_index, ball_position),
    )


def agent_command_to_official(command: AgentCommand, team_id: int, fallback_player_index: int) -> dict[str, Any]:
    player_index = official_index_from_internal_id(command.player_id)
    if player_index is None:
        player_index = fallback_player_index
    action = ActionType(command.action)
    if action in {ActionType.MOVE, ActionType.SUPPORT, ActionType.DRIBBLE}:
        target = internal_position_to_official(command.target_position or Vector2(x=52.5, y=34.0))
        return official_command(
            "MOVE_TO",
            player_index,
            team_id,
            {"target_x": target["x"], "target_y": target["y"], "sprint": command.power >= 0.62},
        )
    if action == ActionType.PASS:
        target_index = official_index_from_internal_id(command.target_player_id or "")
        if target_index is None:
            target_index = fallback_pass_target(player_index)
        return official_command("PASS", player_index, team_id, {"target_player_id": target_index, "type": "GROUND"})
    if action == ActionType.SHOOT:
        return official_command("SHOOT", player_index, team_id, {"aim_location": "CENTER", "power": round(command.power, 3)})
    if action == ActionType.PRESS:
        return official_command("PRESS_BALL", player_index, team_id, {"intensity": round(command.power, 3)}, duration=3)
    if action == ActionType.MARK:
        target_index = official_index_from_internal_id(command.target_player_id or "")
        if target_index is None:
            target_index = 0
        tightness = "TIGHT" if command.power >= 0.45 else "LOOSE"
        return official_command("MARK", player_index, team_id, {"target_player_id": target_index, "tightness": tightness}, duration=3)
    if action == ActionType.INTERCEPT:
        return official_command("INTERCEPT", player_index, team_id, {"aggressive": command.risk >= 0.25}, duration=2)
    if action == ActionType.TACKLE:
        target_index = official_index_from_internal_id(command.target_player_id or "")
        if target_index is None:
            target_index = -1
        return official_command(
            "SLIDE_TACKLE",
            player_index,
            team_id,
            {"target_player_id": target_index, "sprint": command.power >= 0.5, "distance": 3.0},
        )
    if action == ActionType.CLEAR:
        if player_index == 0:
            return official_command("GK_DISTRIBUTE", player_index, team_id, {"target_player_id": 1, "method": "KICK"})
        return official_command("SHOOT", player_index, team_id, {"aim_location": "CENTER", "power": max(0.85, round(command.power, 3))})
    return official_command("SET_STANCE", player_index, team_id, {"stance": 0}, duration=1)


def official_command(command_type: str, player_index: int, team_id: int, parameters: dict[str, Any], duration: int = 0) -> dict[str, Any]:
    if command_type not in OFFICIAL_COMMAND_TYPES:
        command_type = "SET_STANCE"
        parameters = {"stance": 0}
    return {
        "commandType": command_type,
        "playerId": player_index,
        "teamId": official_team_id(team_id),
        "parameters": parameters,
        "duration": duration,
    }


def official_position_to_internal(position: dict[str, Any]) -> Vector2:
    position = position if isinstance(position, dict) else {}
    x = safe_float(position.get("x", 0.0), 0.0)
    y = safe_float(position.get("y", 0.0), 0.0)
    return Vector2(
        x=(clamp(x, FIELD_X_MIN, FIELD_X_MAX) - FIELD_X_MIN) / (FIELD_X_MAX - FIELD_X_MIN) * INTERNAL_FIELD_LENGTH,
        y=(clamp(y, FIELD_Y_MIN, FIELD_Y_MAX) - FIELD_Y_MIN) / (FIELD_Y_MAX - FIELD_Y_MIN) * INTERNAL_FIELD_WIDTH,
    )


def official_velocity_to_internal(velocity: dict[str, Any]) -> dict[str, float]:
    velocity = velocity if isinstance(velocity, dict) else {}
    vx = safe_float(velocity.get("x", velocity.get("vx", 0.0)), 0.0)
    vy = safe_float(velocity.get("y", velocity.get("vy", 0.0)), 0.0)
    return {
        "vx": vx / (FIELD_X_MAX - FIELD_X_MIN) * INTERNAL_FIELD_LENGTH,
        "vy": vy / (FIELD_Y_MAX - FIELD_Y_MIN) * INTERNAL_FIELD_WIDTH,
    }


def internal_position_to_official(position: Vector2) -> dict[str, float]:
    return {
        "x": round(position.x / INTERNAL_FIELD_LENGTH * (FIELD_X_MAX - FIELD_X_MIN) + FIELD_X_MIN, 3),
        "y": round(position.y / INTERNAL_FIELD_WIDTH * (FIELD_Y_MAX - FIELD_Y_MIN) + FIELD_Y_MIN, 3),
    }


def official_team_code(player: dict[str, Any]) -> str:
    if "teamCode" in player:
        return "home" if player.get("teamCode") == "home" else "away"
    return "home" if official_team_id(player.get("teamId", 0)) == 0 else "away"


def official_player_index(player: dict[str, Any]) -> int:
    if "agentId" in player:
        try:
            return int(str(player["agentId"]).rsplit("_", 1)[-1])
        except (ValueError, IndexError):
            return 0
    return safe_int(player.get("playerId", 0), 0)


def possession_owner(
    ball: dict[str, Any],
    players: list[dict[str, Any]],
    team_id: int = 0,
    controlled_index: int | None = None,
) -> tuple[str | None, int | None]:
    agent_id = ball.get("possessionAgentId")
    if agent_id is not None:
        text = str(agent_id)
        team = "home" if text.startswith("home") else "away" if text.startswith("away") else None
        try:
            index = int(text.rsplit("_", 1)[-1])
        except (ValueError, IndexError):
            return team, None
        team = explicit_possession_team(ball) or team
        if team is None:
            team = infer_possession_team(index, ball, players, team_id, controlled_index)
        return team, index
    player_id = ball.get("possessionPlayerId")
    if player_id is None:
        return None, None
    index = safe_int(player_id, 0)
    team_code = ball.get("possessionTeamCode")
    if team_code in {"home", "away"}:
        return team_code, index
    possession_team_id = ball.get("possessionTeamId")
    if possession_team_id is not None:
        return ("home" if official_team_id(possession_team_id) == 0 else "away"), index
    return infer_possession_team(index, ball, players, team_id, controlled_index), index


def explicit_possession_team(ball: dict[str, Any]) -> str | None:
    team_code = ball.get("possessionTeamCode")
    if team_code in {"home", "away"}:
        return team_code
    team_id = ball.get("possessionTeamId")
    if team_id is not None:
        return "home" if official_team_id(team_id) == 0 else "away"
    return None


def infer_possession_team(
    index: int,
    ball: dict[str, Any],
    players: list[dict[str, Any]],
    team_id: int,
    controlled_index: int | None,
) -> str | None:
    candidates = [player for player in players if official_player_index(player) == index]
    if not candidates:
        return "home" if team_id == 0 else "away"
    if controlled_index == index:
        preferred = "home" if team_id == 0 else "away"
        if any(official_team_code(player) == preferred for player in candidates):
            return preferred
    ball_position = ball.get("position", {"x": 0.0, "y": 0.0})
    nearest = min(candidates, key=lambda player: official_distance(player.get("position", {}), ball_position))
    return official_team_code(nearest)


def official_distance(a: dict[str, Any], b: dict[str, Any]) -> float:
    a = a if isinstance(a, dict) else {}
    b = b if isinstance(b, dict) else {}
    ax = safe_float(a.get("x", 0.0), 0.0)
    ay = safe_float(a.get("y", 0.0), 0.0)
    bx = safe_float(b.get("x", 0.0), 0.0)
    by = safe_float(b.get("y", 0.0), 0.0)
    return ((ax - bx) ** 2 + (ay - by) ** 2) ** 0.5


def official_player_role(index: int) -> PlayerRole:
    if index == 0:
        return PlayerRole.GOALKEEPER
    if index == 1:
        return PlayerRole.DEFENDER
    if index == 2:
        return PlayerRole.MIDFIELDER
    return PlayerRole.STRIKER


def official_player_archetype(index: int) -> PlayerArchetype:
    if index == 0:
        return PlayerArchetype.SWEEPER_KEEPER
    if index == 1:
        return PlayerArchetype.FIXO_COVER
    if index == 2:
        return PlayerArchetype.TEMPO_ALA
    if index == 3:
        return PlayerArchetype.INSIDE_CREATOR
    return PlayerArchetype.FAR_POST_PIVO


def internal_player_id(team: str | None, index: int | None) -> str:
    team = team or "home"
    index = 0 if index is None else index
    labels = {0: "gk", 1: "def", 2: "mid", 3: "fwd1", 4: "fwd2"}
    return f"{team}-{labels.get(index, f'p{index}')}"


def official_index_from_internal_id(player_id: str) -> int | None:
    suffix = player_id.rsplit("-", 1)[-1]
    mapping = {
        "gk": 0,
        "def": 1,
        "d1": 1,
        "mid": 2,
        "m1": 2,
        "fwd1": 3,
        "f1": 3,
        "fwd2": 4,
        "d2": 4,
    }
    return mapping.get(suffix)


def fallback_pass_target(player_index: int) -> int:
    for candidate in (3, 4, 2, 1, 0):
        if candidate != player_index:
            return candidate
    return 0


def normalize_stamina(value: Any) -> float:
    stamina = safe_float(value, 0.0)
    if stamina > 1.0:
        stamina /= 100.0
    return clamp(stamina, 0.0, 1.0)


def official_team_id(value: Any) -> int:
    if isinstance(value, str):
        lowered = value.strip().lower()
        if lowered in {"home", "team0", "team_0"}:
            return 0
        if lowered in {"away", "team1", "team_1"}:
            return 1
    return 0 if safe_int(value, 0) == 0 else 1


def safe_int(value: Any, default: int = 0) -> int:
    try:
        return int(value)
    except (TypeError, ValueError):
        return default


def safe_float(value: Any, default: float = 0.0) -> float:
    try:
        return float(value if value is not None else default)
    except (TypeError, ValueError):
        return default


def default_players(owner_team: str | None, owner_index: int | None, ball_position: Vector2) -> list[dict[str, Any]]:
    players = []
    for team in ("home", "away"):
        for index in range(5):
            players.append(
                {
                    "id": internal_player_id(team, index),
                    "team": team,
                    "role": official_player_role(index).value,
                    "x": ball_position.x,
                    "y": ball_position.y,
                    "stamina": 1.0,
                    "has_ball": owner_team == team and owner_index == index,
                }
            )
    return players


def clamp(value: float, low: float, high: float) -> float:
    return max(low, min(high, value))
