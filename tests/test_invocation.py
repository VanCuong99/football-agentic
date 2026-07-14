import json
import sys
import time
import types

from agentic_football.agentcore_app import invoke
from agentic_football.invocation import configured_invocation_timeout_seconds, decide_with_timeout, handle_invocation
from agentic_football.schema import AgentCommand, DecisionResult, GameState, StrategyConfig


class SlowAgent:
    def __init__(self, player_id: str, sleep_seconds: float = 0.35) -> None:
        self.player_id = player_id
        self.sleep_seconds = sleep_seconds

    def decide(self, state: GameState) -> DecisionResult:
        self.calls = getattr(self, "calls", 0) + 1
        time.sleep(self.sleep_seconds)
        return DecisionResult(command=AgentCommand.fallback_hold(self.player_id, reason="slow done"), elapsed_ms=self.sleep_seconds * 1000)


class WrongPlayerAgent:
    player_id = "home-gk"

    def decide(self, state: GameState) -> DecisionResult:
        return DecisionResult(command=AgentCommand.fallback_hold("away-fwd1", reason="wrong player"), elapsed_ms=0.0)


class InvalidHoldAgent:
    player_id = "home-fwd1"

    def decide(self, state: GameState) -> DecisionResult:
        return DecisionResult(
            command=AgentCommand.fallback_hold("home-fwd1", reason="adapter exception"),
            elapsed_ms=1.0,
            valid=False,
            fallback_reason="adapter exception",
        )


def sample_state() -> GameState:
    return GameState.model_validate(
        {
            "tick": 0,
            "time_seconds": 0,
            "score": {"home": 0, "away": 0},
            "ball": {"x": 72, "y": 34, "owner_player_id": "home-fwd1"},
            "players": [
                {"id": "home-gk", "team": "home", "role": "goalkeeper", "x": 7, "y": 34},
                {"id": "home-def", "team": "home", "role": "defender", "x": 26, "y": 34, "archetype": "fixo_cover"},
                {"id": "home-mid", "team": "home", "role": "midfielder", "x": 54, "y": 24, "archetype": "tempo_ala"},
                {"id": "home-fwd1", "team": "home", "role": "striker", "x": 72, "y": 34, "archetype": "inside_creator", "has_ball": True},
                {"id": "home-fwd2", "team": "home", "role": "striker", "x": 80, "y": 46, "archetype": "far_post_pivo"},
                {"id": "away-gk", "team": "away", "role": "goalkeeper", "x": 98, "y": 34},
                {"id": "away-def", "team": "away", "role": "defender", "x": 80, "y": 34, "archetype": "fixo_cover"},
                {"id": "away-mid", "team": "away", "role": "midfielder", "x": 58, "y": 44, "archetype": "tempo_ala"},
                {"id": "away-fwd1", "team": "away", "role": "striker", "x": 38, "y": 34, "archetype": "inside_creator"},
                {"id": "away-fwd2", "team": "away", "role": "striker", "x": 30, "y": 22, "archetype": "far_post_pivo"},
            ],
        }
    )


def test_invocation_can_return_command_directly() -> None:
    response = handle_invocation(
        {
            "player_id": "home-fwd1",
            "response_mode": "command",
            "coach_instruction": "Protect the ball and avoid risky shots.",
            "game_state": sample_state().model_dump(mode="json"),
        }
    )

    assert "command" not in response
    assert response["player_id"] == "home-fwd1"
    assert response["action"] in {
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


def test_agentcore_invoke_forces_direct_command_response() -> None:
    response = invoke(
        {
            "player_id": "home-fwd1",
            "game_state": sample_state().model_dump(mode="json"),
        }
    )

    assert "command" not in response
    assert response["player_id"] == "home-fwd1"
    assert response["action"] in {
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


def test_invocation_timeout_returns_fallback_quickly() -> None:
    started = time.perf_counter()
    result = decide_with_timeout(SlowAgent("home-fwd1"), sample_state(), "home-fwd1", timeout_seconds=0.03)
    elapsed = time.perf_counter() - started

    assert elapsed < 0.20
    assert result.valid is False
    assert result.command.action == "hold"
    assert result.fallback_reason == "invocation timeout"
    assert result.elapsed_ms == 50.0


def test_invocation_timeout_does_not_spawn_duplicate_in_flight_call() -> None:
    agent = SlowAgent("home-fwd1", sleep_seconds=0.35)

    first = decide_with_timeout(agent, sample_state(), "home-fwd1", timeout_seconds=0.03)
    started = time.perf_counter()
    second = decide_with_timeout(agent, sample_state(), "home-fwd1", timeout_seconds=0.03)
    elapsed = time.perf_counter() - started

    assert first.fallback_reason == "invocation timeout"
    assert second.fallback_reason == "invocation timeout: previous call still running"
    assert agent.calls == 1
    assert elapsed < 0.05


def test_invocation_coerces_command_for_wrong_player_id() -> None:
    result = decide_with_timeout(WrongPlayerAgent(), sample_state(), "home-gk", timeout_seconds=0.1)

    assert result.valid is True
    assert result.command.player_id == "home-gk"
    assert result.command.action == "hold"


def test_invocation_invalid_result_under_pressure_uses_context_fallback() -> None:
    state = sample_state()
    holder = next(player for player in state.players if player.id == "home-fwd1")
    presser = next(player for player in state.players if player.id == "away-fwd1")
    holder.x = 72
    holder.y = 34
    presser.x = holder.x + 1
    presser.y = holder.y
    state.ball.owner_player_id = holder.id
    state.ball.x = holder.x
    state.ball.y = holder.y
    for player in state.players:
        player.has_ball = player.id == holder.id

    result = decide_with_timeout(InvalidHoldAgent(), state, "home-fwd1", timeout_seconds=0.1)

    assert result.valid is False
    assert result.command.action == "clear"
    assert result.fallback_reason == "adapter exception"


def test_invocation_timeout_can_be_configured_from_env(monkeypatch) -> None:
    monkeypatch.setenv("AFC_INVOCATION_TIMEOUT_SECONDS", "0.8")
    assert configured_invocation_timeout_seconds() == 0.8

    monkeypatch.setenv("AFC_INVOCATION_TIMEOUT_SECONDS", "not-a-float")
    assert configured_invocation_timeout_seconds() == 1.0


def test_strands_adapter_uses_bedrock_model_system_prompt_and_structured_output(monkeypatch) -> None:
    class FakeBedrockModel:
        instances = []

        def __init__(self, **kwargs):
            self.kwargs = kwargs
            self.__class__.instances.append(self)

    class FakeAgent:
        instances = []

        def __init__(self, model=None, system_prompt=None):
            self.model = model
            self.system_prompt = system_prompt
            self.prompts = []
            self.__class__.instances.append(self)

        def structured_output(self, schema, prompt):
            self.prompts.append(prompt)
            assert schema.__name__ == "AgentCommandDraft"
            return {"action": "hold", "power": 0.0, "risk": 0.0, "rationale": "keep shape"}

    strands_module = types.ModuleType("strands")
    strands_module.__path__ = []
    strands_module.Agent = FakeAgent
    models_module = types.ModuleType("strands.models")
    models_module.__path__ = []
    bedrock_module = types.ModuleType("strands.models.bedrock")
    bedrock_module.BedrockModel = FakeBedrockModel
    strands_module.models = models_module
    models_module.bedrock = bedrock_module
    monkeypatch.setitem(sys.modules, "strands", strands_module)
    monkeypatch.setitem(sys.modules, "strands.models", models_module)
    monkeypatch.setitem(sys.modules, "strands.models.bedrock", bedrock_module)
    monkeypatch.setenv("AFC_BEDROCK_MODEL_ID", "amazon.nova-micro-v1:0")
    monkeypatch.setenv("AWS_REGION", "us-east-1")

    from agentic_football.strands_adapter import StrandsFootballAgent

    agent = StrandsFootballAgent(player_id="home-fwd1", strategy=StrategyConfig())
    result = agent.decide(sample_state())

    assert result.valid is True
    assert result.command.player_id == "home-fwd1"
    assert FakeBedrockModel.instances[0].kwargs == {"model_id": "amazon.nova-micro-v1:0", "region_name": "us-east-1"}
    assert FakeAgent.instances[0].model is FakeBedrockModel.instances[0]
    assert "Active role: striker" in FakeAgent.instances[0].system_prompt
    prompt_state = json.loads(FakeAgent.instances[0].prompts[0])
    assert prompt_state["you"]["id"] == "home-fwd1"
    assert "team_avg_stamina" in prompt_state
