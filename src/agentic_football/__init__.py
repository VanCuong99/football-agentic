"""Base project for AWS Agentic Football Cup preparation."""

from .schema import ActionType, AgentCommand, GameState, PlayerArchetype, PlayerRole, StrategyConfig, TacticalPlan

__all__ = [
    "ActionType",
    "AgentCommand",
    "GameState",
    "PlayerArchetype",
    "PlayerRole",
    "StrategyConfig",
    "TacticalPlan",
]

__version__ = "0.1.0"
