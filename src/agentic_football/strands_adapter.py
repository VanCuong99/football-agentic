from __future__ import annotations

import json
import os
import time
from dataclasses import dataclass
from typing import Any

from pydantic import BaseModel, ConfigDict, ValidationError

from .prompts import role_prompt
from .schema import ActionType, AgentCommand, DecisionResult, GameState, StrategyConfig, Vector2
from .tactics import compact_state_for_prompt, find_player, player_archetype, select_tactical_plan


class AgentCommandDraft(BaseModel):
    model_config = ConfigDict(extra="ignore", use_enum_values=True)

    player_id: str | None = None
    action: ActionType
    target_player_id: str | None = None
    target_position: Vector2 | None = None
    power: float = 0.5
    risk: float = 0.3
    rationale: str = ""


@dataclass
class StrandsFootballAgent:
    """Optional Strands adapter for workshop mode.

    Keep this adapter isolated so the local simulator remains runnable without
    AWS credentials or Strands installed.
    """

    player_id: str
    strategy: StrategyConfig
    model_id: str | None = None
    region_name: str | None = None

    def __post_init__(self) -> None:
        try:
            from strands import Agent
            from strands.models.bedrock import BedrockModel
        except ImportError:
            try:
                from strands import Agent
                from strands.models import BedrockModel
            except ImportError as exc:  # pragma: no cover - optional dependency
                raise RuntimeError("Install optional AWS deps with: python -m pip install -e '.[aws]'") from exc

        self._Agent = Agent
        self.model_id = self.model_id or os.getenv("AFC_BEDROCK_MODEL_ID") or os.getenv("BEDROCK_MODEL_ID")
        self.region_name = self.region_name or os.getenv("AWS_REGION") or os.getenv("AWS_DEFAULT_REGION")
        self._model = self._build_model(BedrockModel)
        self._agent = None
        self._system_prompt: str | None = None
        self._prepend_system_prompt = False

    def _build_model(self, bedrock_model: Any) -> Any:
        if not self.model_id:
            return None
        model_kwargs: dict[str, Any] = {"model_id": self.model_id}
        if self.region_name:
            model_kwargs["region_name"] = self.region_name
        if temperature := os.getenv("AFC_MODEL_TEMPERATURE"):
            try:
                model_kwargs["temperature"] = float(temperature)
            except ValueError:
                pass
        for candidate in _bedrock_model_kwargs_candidates(model_kwargs):
            try:
                return bedrock_model(**candidate)
            except TypeError:
                continue
        return bedrock_model(model_id=self.model_id)

    def _agent_for(self, system_prompt: str) -> Any:
        if self._agent is not None and self._system_prompt == system_prompt:
            return self._agent
        agent_kwargs: dict[str, Any] = {"system_prompt": system_prompt}
        if self._model is not None:
            agent_kwargs["model"] = self._model
        try:
            self._agent = self._Agent(**agent_kwargs)
            self._prepend_system_prompt = False
        except TypeError:
            agent_kwargs.pop("system_prompt", None)
            self._agent = self._Agent(**agent_kwargs)
            self._prepend_system_prompt = True
        self._system_prompt = system_prompt
        return self._agent

    def _structured_command(self, agent: Any, prompt: str) -> Any:
        if hasattr(agent, "structured_output"):
            return agent.structured_output(AgentCommandDraft, prompt)
        result = agent(prompt, structured_output_model=AgentCommandDraft)
        return result.structured_output

    def _command_for_this_player(self, payload: Any) -> AgentCommand:
        if isinstance(payload, BaseModel):
            data = payload.model_dump()
        elif isinstance(payload, dict):
            data = dict(payload)
        else:
            data = AgentCommandDraft.model_validate(payload).model_dump()
        data["player_id"] = self.player_id
        return AgentCommand.model_validate(data)

    def decide(self, state: GameState) -> DecisionResult:
        started = time.perf_counter()
        try:
            player = find_player(state, self.player_id)
            active_plan = select_tactical_plan(state, player.team, self.strategy)
            system_prompt = role_prompt(player.role, active_plan, self.strategy, player_archetype(player))
            agent = self._agent_for(system_prompt)
            prompt = json.dumps(compact_state_for_prompt(state, player, self.strategy), separators=(",", ":"))
            if self._prepend_system_prompt:
                prompt = f"{system_prompt}\nCurrent compact state JSON: {prompt}"
            command = self._command_for_this_player(self._structured_command(agent, prompt))
            return DecisionResult(command=command, elapsed_ms=(time.perf_counter() - started) * 1000)
        except (ValidationError, KeyError, RuntimeError, AttributeError, ValueError) as exc:
            return DecisionResult(
                command=AgentCommand.fallback_hold(self.player_id, reason=f"strands fallback: {type(exc).__name__}"),
                elapsed_ms=(time.perf_counter() - started) * 1000,
                valid=False,
                fallback_reason=str(exc),
            )


def _bedrock_model_kwargs_candidates(model_kwargs: dict[str, Any]) -> list[dict[str, Any]]:
    candidates = [dict(model_kwargs)]
    if "temperature" in model_kwargs:
        without_temperature = dict(model_kwargs)
        without_temperature.pop("temperature", None)
        candidates.append(without_temperature)
    if "region_name" in model_kwargs:
        with_region = dict(model_kwargs)
        with_region["region"] = with_region.pop("region_name")
        candidates.append(with_region)
        if "temperature" in with_region:
            with_region_without_temperature = dict(with_region)
            with_region_without_temperature.pop("temperature", None)
            candidates.append(with_region_without_temperature)
    return candidates
