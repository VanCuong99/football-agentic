from __future__ import annotations

import os
import time
from queue import Empty, Queue
from threading import Lock, Thread
from typing import Any

from pydantic import BaseModel, Field, ValidationError

from .agents import HeuristicFootballAgent
from .constants import TICK_SECONDS
from .geometry import clamp, opponent_goal_center
from .schema import ActionType, AgentCommand, DecisionResult, GameState, StrategyConfig
from .tactics import find_player, pressure_score


TARGET_INVOCATION_LATENCY_SECONDS = 0.50
INVOCATION_TIMEOUT_SECONDS = 1.00
MIN_INVOCATION_TIMEOUT_SECONDS = 0.05
MAX_INVOCATION_TIMEOUT_SECONDS = TICK_SECONDS * 0.85
_AGENT_CACHE: dict[tuple[str, str, str, str, str], Any] = {}
_PENDING_INVOCATIONS: dict[int, tuple[Queue[tuple[bool, DecisionResult | BaseException]], Thread]] = {}
_PENDING_INVOCATIONS_LOCK = Lock()


class InvocationPayload(BaseModel):
    player_id: str
    team: str | None = None
    strategy: StrategyConfig = Field(default_factory=StrategyConfig)
    coach_instruction: str | None = Field(default=None, max_length=500)
    engine: str | None = None
    response_mode: str | None = None
    game_state: GameState


def handle_invocation(payload: dict[str, Any]) -> dict[str, Any]:
    parsed = InvocationPayload.model_validate(payload)
    if parsed.coach_instruction and not parsed.game_state.coach_instruction:
        parsed.game_state.coach_instruction = parsed.coach_instruction
    engine = (parsed.engine or os.getenv("AFC_AGENT_ENGINE") or "heuristic").lower()
    agent = build_agent(parsed.player_id, parsed.strategy, engine)
    result = decide_with_timeout(agent, parsed.game_state, parsed.player_id)
    command = AgentCommand.model_validate(result.command.model_dump())
    response_mode = (parsed.response_mode or os.getenv("AFC_RESPONSE_MODE") or "debug").lower()
    if response_mode == "command":
        return command.model_dump(mode="json")
    return {
        "command": command.model_dump(mode="json"),
        "metadata": {
            "elapsed_ms": round(result.elapsed_ms, 3),
            "valid": result.valid,
            "fallback_reason": result.fallback_reason,
            "mode": engine,
        },
    }


def build_agent(player_id: str, strategy: StrategyConfig, engine: str):
    model_id = os.getenv("AFC_BEDROCK_MODEL_ID") or os.getenv("BEDROCK_MODEL_ID") or ""
    region_name = os.getenv("AWS_REGION") or os.getenv("AWS_DEFAULT_REGION") or ""
    cache_key = (engine, player_id, strategy.model_dump_json(), model_id, region_name)
    if cache_key in _AGENT_CACHE:
        return _AGENT_CACHE[cache_key]
    if engine in {"strands", "hybrid"}:
        try:
            from .strands_adapter import StrandsFootballAgent

            agent = StrandsFootballAgent(player_id=player_id, strategy=strategy)
            _AGENT_CACHE[cache_key] = agent
            return agent
        except RuntimeError:
            if engine == "strands":
                raise
    agent = HeuristicFootballAgent(player_id=player_id, strategy=strategy)
    _AGENT_CACHE[cache_key] = agent
    return agent


def decide_with_timeout(agent: Any, state: GameState, player_id: str, timeout_seconds: float | None = None) -> DecisionResult:
    timeout = clamp(timeout_seconds or configured_invocation_timeout_seconds(), MIN_INVOCATION_TIMEOUT_SECONDS, MAX_INVOCATION_TIMEOUT_SECONDS)
    result_queue: Queue[tuple[bool, DecisionResult | BaseException]] = Queue(maxsize=1)
    worker_key = id(agent)

    with _PENDING_INVOCATIONS_LOCK:
        previous = _PENDING_INVOCATIONS.get(worker_key)
        if previous and previous[1].is_alive():
            reason = "invocation timeout: previous call still running"
            return DecisionResult(
                command=fallback_command(state, player_id, reason),
                elapsed_ms=timeout * 1000,
                valid=False,
                fallback_reason=reason,
            )
        if previous:
            _PENDING_INVOCATIONS.pop(worker_key, None)

    def run_decision() -> None:
        try:
            result_queue.put_nowait((True, agent.decide(state.model_copy(deep=True))))
        except BaseException as exc:
            result_queue.put_nowait((False, exc))

    started = time.perf_counter()
    thread = Thread(target=run_decision, name=f"afc-invocation-{player_id}", daemon=True)
    with _PENDING_INVOCATIONS_LOCK:
        _PENDING_INVOCATIONS[worker_key] = (result_queue, thread)
        thread.start()
    thread.join(timeout)
    try:
        ok, payload = result_queue.get_nowait()
    except Empty:
        return DecisionResult(
            command=fallback_command(state, player_id, "invocation timeout"),
            elapsed_ms=timeout * 1000,
            valid=False,
            fallback_reason="invocation timeout",
        )
    with _PENDING_INVOCATIONS_LOCK:
        current = _PENDING_INVOCATIONS.get(worker_key)
        if current and current[1] is thread:
            _PENDING_INVOCATIONS.pop(worker_key, None)
    if ok and isinstance(payload, DecisionResult):
        if payload.valid:
            try:
                return DecisionResult(
                    command=command_for_player(payload.command, player_id),
                    elapsed_ms=payload.elapsed_ms,
                )
            except ValidationError:
                reason = "invalid decision"
        else:
            reason = payload.fallback_reason or "invalid decision"
        return DecisionResult(
            command=fallback_command(state, player_id, reason),
            elapsed_ms=payload.elapsed_ms,
            valid=False,
            fallback_reason=reason,
        )
    if ok:
        reason = "invalid invocation result"
    else:
        reason = f"invocation exception: {type(payload).__name__}"
    return DecisionResult(
        command=fallback_command(state, player_id, reason),
        elapsed_ms=(time.perf_counter() - started) * 1000,
        valid=False,
        fallback_reason=reason,
    )


def fallback_command(state: GameState, player_id: str, reason: str) -> AgentCommand:
    try:
        player = find_player(state, player_id)
    except KeyError:
        return AgentCommand.fallback_hold(player_id, reason=reason)
    if state.ball.owner_player_id == player.id and pressure_score(state, player) > 0.45:
        return AgentCommand(
            player_id=player.id,
            action=ActionType.CLEAR,
            target_position=opponent_goal_center(player.team),
            power=0.76,
            risk=0.22,
            rationale=reason,
        )
    return AgentCommand.fallback_hold(player_id, reason=reason)


def command_for_player(command: AgentCommand, player_id: str) -> AgentCommand:
    data = command.model_dump()
    data["player_id"] = player_id
    return AgentCommand.model_validate(data)


def configured_invocation_timeout_seconds() -> float:
    raw_timeout = os.getenv("AFC_INVOCATION_TIMEOUT_SECONDS") or os.getenv("AFC_DECISION_TIMEOUT_SECONDS")
    if raw_timeout is None:
        return INVOCATION_TIMEOUT_SECONDS
    try:
        return float(raw_timeout)
    except ValueError:
        return INVOCATION_TIMEOUT_SECONDS
