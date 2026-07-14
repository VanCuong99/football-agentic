from __future__ import annotations

import math

from .constants import FIELD_LENGTH, FIELD_WIDTH
from .schema import Vector2


def clamp(value: float, lower: float, upper: float) -> float:
    return max(lower, min(upper, value))


def clip_point(point: Vector2) -> Vector2:
    return Vector2(x=clamp(point.x, 0.0, FIELD_LENGTH), y=clamp(point.y, 0.0, FIELD_WIDTH))


def distance(a: Vector2, b: Vector2) -> float:
    return math.hypot(a.x - b.x, a.y - b.y)


def move_toward(origin: Vector2, target: Vector2, max_distance: float) -> Vector2:
    dist = distance(origin, target)
    if dist <= max_distance or dist == 0:
        return clip_point(target)
    ratio = max_distance / dist
    return clip_point(Vector2(x=origin.x + (target.x - origin.x) * ratio, y=origin.y + (target.y - origin.y) * ratio))


def goal_center(team: str) -> Vector2:
    return Vector2(x=0.0 if team == "home" else FIELD_LENGTH, y=FIELD_WIDTH / 2)


def opponent_goal_center(team: str) -> Vector2:
    return Vector2(x=FIELD_LENGTH if team == "home" else 0.0, y=FIELD_WIDTH / 2)


def team_direction(team: str) -> float:
    return 1.0 if team == "home" else -1.0


def forward_x(team: str, x: float, meters: float) -> float:
    return clamp(x + team_direction(team) * meters, 0.0, FIELD_LENGTH)


def normalize(value: float, low: float, high: float) -> float:
    if high == low:
        return 0.0
    return clamp((value - low) / (high - low), 0.0, 1.0)
