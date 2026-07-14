from __future__ import annotations

from enum import Enum
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator


TeamId = Literal["home", "away"]


class PlayerRole(str, Enum):
    GOALKEEPER = "goalkeeper"
    DEFENDER = "defender"
    MIDFIELDER = "midfielder"
    STRIKER = "striker"


class PlayerArchetype(str, Enum):
    SWEEPER_KEEPER = "sweeper_keeper"
    FIXO_COVER = "fixo_cover"
    LIBERO_DEFENDER = "libero_defender"
    TEMPO_ALA = "tempo_ala"
    INSIDE_CREATOR = "inside_creator"
    FAR_POST_PIVO = "far_post_pivo"


class TacticalPlan(str, Enum):
    CONTROL = "CONTROL"
    CHASE_GOAL = "CHASE_GOAL"
    PROTECT_LEAD = "PROTECT_LEAD"
    POWER_PLAY = "POWER_PLAY"


class ActionType(str, Enum):
    PASS = "pass"
    SHOOT = "shoot"
    DRIBBLE = "dribble"
    PRESS = "press"
    MARK = "mark"
    INTERCEPT = "intercept"
    TACKLE = "tackle"
    CLEAR = "clear"
    MOVE = "move"
    SUPPORT = "support"
    HOLD = "hold"


class Vector2(BaseModel):
    x: float = Field(ge=0.0, le=105.0)
    y: float = Field(ge=0.0, le=68.0)


class Score(BaseModel):
    home: int = Field(default=0, ge=0)
    away: int = Field(default=0, ge=0)


class BallState(BaseModel):
    x: float = Field(ge=0.0, le=105.0)
    y: float = Field(ge=0.0, le=68.0)
    vx: float = 0.0
    vy: float = 0.0
    owner_player_id: str | None = None
    is_free: bool | None = None

    @property
    def position(self) -> Vector2:
        return Vector2(x=self.x, y=self.y)


class PlayerState(BaseModel):
    id: str
    team: TeamId
    role: PlayerRole
    archetype: PlayerArchetype | None = None
    x: float = Field(ge=0.0, le=105.0)
    y: float = Field(ge=0.0, le=68.0)
    vx: float = 0.0
    vy: float = 0.0
    stamina: float = Field(default=1.0, ge=0.0, le=1.0)
    has_ball: bool = False
    current_action: str | None = None
    is_sprinting: bool | None = None

    @property
    def position(self) -> Vector2:
        return Vector2(x=self.x, y=self.y)


class GameState(BaseModel):
    model_config = ConfigDict(validate_assignment=True)

    tick: int = Field(ge=0)
    time_seconds: float = Field(ge=0.0)
    score: Score = Field(default_factory=Score)
    ball: BallState
    players: list[PlayerState] = Field(min_length=1)
    coach_instruction: str | None = Field(default=None, max_length=500)
    play_mode: int | str | None = None

    @model_validator(mode="after")
    def validate_ball_owner(self) -> "GameState":
        owners = [player for player in self.players if player.has_ball]
        if len(owners) > 1:
            raise ValueError("only one player can have possession")
        ids = {player.id for player in self.players}
        if self.ball.owner_player_id is not None:
            if self.ball.owner_player_id not in ids:
                raise ValueError("ball.owner_player_id must reference a player in players")
        if owners and self.ball.owner_player_id not in (None, owners[0].id):
            raise ValueError("ball owner and has_ball player disagree")
        if self.ball.owner_player_id is None and owners:
            self.ball.owner_player_id = owners[0].id
        owner_id = self.ball.owner_player_id
        for player in self.players:
            player.has_ball = player.id == owner_id
        self.ball.is_free = owner_id is None
        return self


class AgentCommand(BaseModel):
    """Command returned by a player agent for one tick."""

    model_config = ConfigDict(use_enum_values=True, extra="forbid")

    player_id: str
    action: ActionType
    target_player_id: str | None = None
    target_position: Vector2 | None = None
    power: float = Field(default=0.5, ge=0.0, le=1.0)
    risk: float = Field(default=0.3, ge=0.0, le=1.0)
    rationale: str = Field(default="", max_length=180)

    @field_validator("rationale")
    @classmethod
    def compact_rationale(cls, value: str) -> str:
        return " ".join(value.strip().split())

    @model_validator(mode="after")
    def validate_action_targets(self) -> "AgentCommand":
        action = ActionType(self.action)
        if action == ActionType.PASS and not self.target_player_id:
            raise ValueError("PASS requires target_player_id")
        if action in {ActionType.MOVE, ActionType.SUPPORT, ActionType.DRIBBLE, ActionType.MARK} and self.target_position is None:
            raise ValueError(f"{action.value} requires target_position")
        if action == ActionType.MARK and not self.target_player_id:
            raise ValueError("MARK requires target_player_id")
        return self

    @classmethod
    def fallback_hold(cls, player_id: str, reason: str = "fallback") -> "AgentCommand":
        return cls(player_id=player_id, action=ActionType.HOLD, rationale=reason, power=0.0, risk=0.0)


class StrategyConfig(BaseModel):
    press_radius: float = Field(default=16.0, ge=4.0, le=35.0)
    shoot_distance: float = Field(default=24.0, ge=8.0, le=45.0)
    shoot_score_threshold: float = Field(default=0.58, ge=0.0, le=1.0)
    pass_score_threshold: float = Field(default=0.46, ge=0.0, le=1.0)
    risk_tolerance: float = Field(default=0.52, ge=0.0, le=1.0)
    defensive_line: float = Field(default=31.0, ge=12.0, le=55.0)
    support_width: float = Field(default=17.0, ge=8.0, le=28.0)
    counter_attack_bias: float = Field(default=0.62, ge=0.0, le=1.0)
    match_duration_seconds: float = Field(default=180.0, ge=60.0, le=900.0)
    protect_lead_after_seconds: float = Field(default=70.0, ge=0.0, le=900.0)
    chase_after_seconds: float = Field(default=35.0, ge=0.0, le=900.0)
    power_play_after_seconds: float = Field(default=115.0, ge=0.0, le=900.0)
    power_play_goal_deficit: int = Field(default=1, ge=1, le=5)
    late_tie_push_after_seconds: float = Field(default=150.0, ge=0.0, le=900.0)
    fly_keeper_depth: float = Field(default=58.0, ge=52.5, le=82.0)
    protect_lead_line_drop: float = Field(default=7.0, ge=0.0, le=20.0)
    chase_line_push: float = Field(default=8.0, ge=0.0, le=25.0)

    @classmethod
    def from_mapping(cls, value: dict[str, Any] | None) -> "StrategyConfig":
        return cls(**(value or {}))


class DecisionResult(BaseModel):
    command: AgentCommand
    elapsed_ms: float
    valid: bool = True
    fallback_reason: str | None = None


class MatchMetrics(BaseModel):
    decisions: int = 0
    invalid_commands: int = 0
    fallbacks: int = 0
    timeout_fallbacks: int = 0
    goals: dict[str, int] = Field(default_factory=lambda: {"home": 0, "away": 0})
    shots: dict[str, int] = Field(default_factory=lambda: {"home": 0, "away": 0})
    passes_attempted: dict[str, int] = Field(default_factory=lambda: {"home": 0, "away": 0})
    passes_completed: dict[str, int] = Field(default_factory=lambda: {"home": 0, "away": 0})
    tackles_won: dict[str, int] = Field(default_factory=lambda: {"home": 0, "away": 0})
    duels_attempted: dict[str, int] = Field(default_factory=lambda: {"home": 0, "away": 0})
    duels_won: dict[str, int] = Field(default_factory=lambda: {"home": 0, "away": 0})
    turnovers: dict[str, int] = Field(default_factory=lambda: {"home": 0, "away": 0})
    action_counts: dict[str, dict[str, int]] = Field(default_factory=lambda: {"home": {}, "away": {}})
    plan_counts: dict[str, dict[str, int]] = Field(default_factory=lambda: {"home": {}, "away": {}})
    final_stamina: dict[str, dict[str, float]] = Field(default_factory=lambda: {"home": {"avg": 1.0, "min": 1.0}, "away": {"avg": 1.0, "min": 1.0}})
    final_player_stamina: dict[str, float] = Field(default_factory=dict)
    latency_ms: list[float] = Field(default_factory=list)
    tick_latency_ms: list[float] = Field(default_factory=list)
    wall_tick_latency_ms: list[float] = Field(default_factory=list)

    def record_action(self, team: str, action: ActionType | str) -> None:
        action_key = action.value if isinstance(action, ActionType) else str(action)
        counts = self.action_counts.setdefault(team, {})
        counts[action_key] = counts.get(action_key, 0) + 1

    def record_plan(self, team: str, plan: TacticalPlan | str) -> None:
        plan_key = plan.value if isinstance(plan, TacticalPlan) else str(plan)
        counts = self.plan_counts.setdefault(team, {})
        counts[plan_key] = counts.get(plan_key, 0) + 1


class MatchReport(BaseModel):
    seed: int
    ticks: int
    final_score: Score
    metrics: MatchMetrics
    winner: str | None

    def summary(self) -> dict[str, Any]:
        latencies = sorted(self.metrics.latency_ms)
        tick_latencies = sorted(self.metrics.tick_latency_ms)
        wall_tick_latencies = sorted(self.metrics.wall_tick_latency_ms)
        p50 = percentile(latencies, 0.50)
        p95 = percentile(latencies, 0.95)
        tick_p50 = percentile(tick_latencies, 0.50)
        tick_p95 = percentile(tick_latencies, 0.95)
        wall_tick_p95 = percentile(wall_tick_latencies, 0.95)
        return {
            "seed": self.seed,
            "ticks": self.ticks,
            "score": self.final_score.model_dump(),
            "winner": self.winner,
            "decisions": self.metrics.decisions,
            "invalid_commands": self.metrics.invalid_commands,
            "fallbacks": self.metrics.fallbacks,
            "timeout_fallbacks": self.metrics.timeout_fallbacks,
            "p50_latency_ms": round(p50, 3),
            "p95_latency_ms": round(p95, 3),
            "p50_tick_latency_ms": round(tick_p50, 3),
            "p95_tick_latency_ms": round(tick_p95, 3),
            "p95_wall_tick_latency_ms": round(wall_tick_p95, 3),
            "shots": self.metrics.shots,
            "duels": {
                team: {
                    "attempted": self.metrics.duels_attempted.get(team, 0),
                    "won": self.metrics.duels_won.get(team, 0),
                }
                for team in ("home", "away")
            },
            "passes": {
                team: {
                    "attempted": self.metrics.passes_attempted.get(team, 0),
                    "completed": self.metrics.passes_completed.get(team, 0),
                }
                for team in ("home", "away")
            },
            "action_counts": self.metrics.action_counts,
            "plan_counts": self.metrics.plan_counts,
            "final_stamina": self.metrics.final_stamina,
            "final_player_stamina": self.metrics.final_player_stamina,
        }


def percentile(sorted_values: list[float], q: float) -> float:
    if not sorted_values:
        return 0.0
    if len(sorted_values) == 1:
        return sorted_values[0]
    index = (len(sorted_values) - 1) * q
    lower = int(index)
    upper = min(lower + 1, len(sorted_values) - 1)
    fraction = index - lower
    return sorted_values[lower] * (1 - fraction) + sorted_values[upper] * fraction
