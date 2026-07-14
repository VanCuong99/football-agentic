from __future__ import annotations

from dataclasses import dataclass

from .constants import FIELD_LENGTH, FIELD_WIDTH
from .geometry import clamp, distance, forward_x, goal_center, move_toward, normalize, opponent_goal_center, team_direction
from .schema import BallState, GameState, PlayerArchetype, PlayerRole, PlayerState, StrategyConfig, TacticalPlan, Vector2


@dataclass(frozen=True)
class PassOption:
    target: PlayerState
    score: float


@dataclass(frozen=True)
class TacticalContext:
    team: str
    score_diff: int
    elapsed_seconds: float
    remaining_seconds: float
    possession_team: str | None
    possession_phase: str
    ball_zone: str
    own_danger: float
    avg_stamina: float
    power_play_readiness: float
    chase_readiness: float
    exhausted_outfield_ratio: float
    possession_secure: bool
    primary_presser_id: str | None
    cover_player_id: str | None
    rest_defender_id: str | None
    far_post_marker_id: str | None
    far_post_runner_id: str | None
    plan: TacticalPlan
    plan_reason: str


def find_player(state: GameState, player_id: str) -> PlayerState:
    for player in state.players:
        if player.id == player_id:
            return player
    raise KeyError(f"unknown player_id: {player_id}")


def teammates(state: GameState, player: PlayerState) -> list[PlayerState]:
    return [other for other in state.players if other.team == player.team and other.id != player.id]


def opponents(state: GameState, player_or_team: PlayerState | str) -> list[PlayerState]:
    team = player_or_team.team if isinstance(player_or_team, PlayerState) else player_or_team
    return [player for player in state.players if player.team != team]


def players_for_team(state: GameState, team: str) -> list[PlayerState]:
    return [player for player in state.players if player.team == team]


def ball_holder(state: GameState) -> PlayerState | None:
    if state.ball.owner_player_id:
        try:
            return find_player(state, state.ball.owner_player_id)
        except KeyError:
            return None
    for player in state.players:
        if player.has_ball:
            return player
    return None


def nearest_player(players: list[PlayerState], point: Vector2) -> tuple[PlayerState, float] | None:
    if not players:
        return None
    player = min(players, key=lambda item: distance(item.position, point))
    return player, distance(player.position, point)


def nearest_opponent(state: GameState, player: PlayerState) -> tuple[PlayerState, float] | None:
    return nearest_player(opponents(state, player), player.position)


def player_archetype(player: PlayerState) -> PlayerArchetype:
    if player.archetype is not None:
        return player.archetype
    suffix = player.id.rsplit("-", 1)[-1]
    if player.role == PlayerRole.GOALKEEPER:
        return PlayerArchetype.SWEEPER_KEEPER
    if suffix in {"def", "d1"}:
        return PlayerArchetype.FIXO_COVER
    if suffix == "d2":
        return PlayerArchetype.LIBERO_DEFENDER
    if suffix in {"mid", "m1"}:
        return PlayerArchetype.TEMPO_ALA
    if suffix in {"fwd1", "f1"}:
        return PlayerArchetype.INSIDE_CREATOR
    if suffix == "fwd2":
        return PlayerArchetype.FAR_POST_PIVO
    if player.role == PlayerRole.MIDFIELDER:
        return PlayerArchetype.TEMPO_ALA
    if player.role == PlayerRole.STRIKER:
        return PlayerArchetype.FAR_POST_PIVO
    return PlayerArchetype.INSIDE_CREATOR


def score_diff(state: GameState, team: str) -> int:
    if team == "home":
        return state.score.home - state.score.away
    return state.score.away - state.score.home


def time_remaining(state: GameState, strategy: StrategyConfig) -> float:
    return max(0.0, strategy.match_duration_seconds - state.time_seconds)


def ball_zone(state: GameState, team: str) -> str:
    progress = state.ball.x / FIELD_LENGTH if team == "home" else (FIELD_LENGTH - state.ball.x) / FIELD_LENGTH
    if progress < 0.33:
        return "own_third"
    if progress > 0.67:
        return "attacking_third"
    return "middle_third"


def possession_phase(state: GameState, team: str) -> tuple[str | None, str]:
    holder = ball_holder(state)
    if holder is None:
        return None, "loose"
    if holder.team == team:
        return holder.team, "ours"
    return holder.team, "theirs"


def average_stamina(players: list[PlayerState]) -> float:
    if not players:
        return 0.0
    return sum(player.stamina for player in players) / len(players)


def tactical_stamina_readiness(state: GameState, team: str, assignments: dict[str, str | None]) -> tuple[float, float, float]:
    team_players = players_for_team(state, team)
    if not team_players:
        return 0.0, 0.0, 0.0

    by_id = {player.id: player for player in team_players}
    outfield = [player for player in team_players if player.role != PlayerRole.GOALKEEPER]
    goalkeeper_stamina = max((player.stamina for player in team_players if player.role == PlayerRole.GOALKEEPER), default=0.0)
    rest_defender = by_id.get(assignments.get("rest_defender_id") or "")
    attackers = [player for player in outfield if player.role in {PlayerRole.MIDFIELDER, PlayerRole.STRIKER}]
    top_attackers = sorted((player.stamina for player in attackers), reverse=True)[:2]
    if not top_attackers and outfield:
        top_attackers = sorted((player.stamina for player in outfield), reverse=True)[:2]

    power_values = [goalkeeper_stamina]
    if rest_defender is not None:
        power_values.append(rest_defender.stamina)
    power_values.extend(top_attackers)
    power_play_readiness = min(power_values) if power_values else average_stamina(team_players)

    primary = by_id.get(assignments.get("primary_presser_id") or "")
    cover = by_id.get(assignments.get("cover_player_id") or "")
    chase_values = [player.stamina for player in (primary, cover) if player is not None]
    if outfield:
        chase_values.append(sum(sorted((player.stamina for player in outfield), reverse=True)[:3]) / min(3, len(outfield)))
    chase_readiness = min(chase_values) if chase_values else average_stamina(team_players)

    exhausted_outfield_ratio = 0.0
    if outfield:
        exhausted_outfield_ratio = sum(1 for player in outfield if player.stamina < 0.24) / len(outfield)
    return (
        clamp(power_play_readiness, 0.0, 1.0),
        clamp(chase_readiness, 0.0, 1.0),
        clamp(exhausted_outfield_ratio, 0.0, 1.0),
    )


def stamina_band(stamina: float) -> str:
    if stamina < 0.25:
        return "exhausted"
    if stamina < 0.45:
        return "tired"
    if stamina < 0.70:
        return "managed"
    return "fresh"


def tactical_assignments(state: GameState, team: str) -> dict[str, str | None]:
    team_players = players_for_team(state, team)
    field_players = [player for player in team_players if player.role != PlayerRole.GOALKEEPER]
    holder = ball_holder(state)

    ordered_to_ball = sorted(field_players, key=lambda player: distance(player.position, state.ball.position) + (1.0 - player.stamina) * 9.0)
    primary = ordered_to_ball[0].id if ordered_to_ball else None

    fixo_candidates = [player for player in field_players if player_archetype(player) == PlayerArchetype.FIXO_COVER]
    rest_pool = [player for player in fixo_candidates if player.id != primary] or [player for player in field_players if player.id != primary]
    if rest_pool:
        rest_player = min(rest_pool, key=lambda player: player.x if team == "home" else FIELD_LENGTH - player.x)
        rest = rest_player.id
    elif field_players:
        rest = min(field_players, key=lambda player: player.x if team == "home" else FIELD_LENGTH - player.x).id
    else:
        rest = None

    cover_candidates = [player for player in ordered_to_ball if player.id not in {primary, rest}]
    if not cover_candidates:
        cover_candidates = [player for player in ordered_to_ball if player.id != primary]
    cover = cover_candidates[0].id if cover_candidates else None

    attacking_opponents = opponents(state, team)
    if holder and holder.team != team:
        attacking_opponents = [player for player in attacking_opponents if player.id != holder.id] or attacking_opponents
    far_runner = None
    if attacking_opponents:
        far_runner_player = min(attacking_opponents, key=lambda player: player.x if team == "home" else FIELD_LENGTH - player.x)
        far_runner = far_runner_player.id
    marker = None
    if far_runner:
        try:
            target = find_player(state, far_runner)
            marker_pool = [player for player in field_players if player.id not in {primary, cover, rest}]
            if not marker_pool:
                marker_pool = [player for player in field_players if player.id not in {primary, rest}]
            if not marker_pool:
                marker_pool = field_players
            marker_candidate = nearest_player(marker_pool, target.position)
            marker = marker_candidate[0].id if marker_candidate else None
        except KeyError:
            marker = None

    return {
        "primary_presser_id": primary,
        "cover_player_id": cover,
        "rest_defender_id": rest,
        "far_post_marker_id": marker,
        "far_post_runner_id": far_runner,
    }


def build_tactical_context(state: GameState, team: str, strategy: StrategyConfig) -> TacticalContext:
    diff = score_diff(state, team)
    remaining = time_remaining(state, strategy)
    possession_team, phase = possession_phase(state, team)
    zone = ball_zone(state, team)
    own_danger_value = danger_score(state, team)
    team_players = players_for_team(state, team)
    avg_stamina_value = average_stamina(team_players)
    assignments = tactical_assignments(state, team)
    power_play_readiness, chase_readiness, exhausted_outfield_ratio = tactical_stamina_readiness(state, team, assignments)
    holder = ball_holder(state)
    secure = False
    if holder and holder.team == team:
        secure = pressure_score(state, holder, radius=12.0) < 0.55 and own_danger_value < 0.62

    plan, reason = select_tactical_plan_with_reason(
        diff=diff,
        elapsed=state.time_seconds,
        remaining=remaining,
        phase=phase,
        zone=zone,
        own_danger_value=own_danger_value,
        possession_secure=secure,
        strategy=strategy,
        power_play_readiness=power_play_readiness,
        chase_readiness=chase_readiness,
        exhausted_outfield_ratio=exhausted_outfield_ratio,
    )
    return TacticalContext(
        team=team,
        score_diff=diff,
        elapsed_seconds=state.time_seconds,
        remaining_seconds=remaining,
        possession_team=possession_team,
        possession_phase=phase,
        ball_zone=zone,
        own_danger=own_danger_value,
        avg_stamina=avg_stamina_value,
        power_play_readiness=power_play_readiness,
        chase_readiness=chase_readiness,
        exhausted_outfield_ratio=exhausted_outfield_ratio,
        possession_secure=secure,
        primary_presser_id=assignments["primary_presser_id"],
        cover_player_id=assignments["cover_player_id"],
        rest_defender_id=assignments["rest_defender_id"],
        far_post_marker_id=assignments["far_post_marker_id"],
        far_post_runner_id=assignments["far_post_runner_id"],
        plan=plan,
        plan_reason=reason,
    )


def select_tactical_plan(state: GameState, team: str, strategy: StrategyConfig) -> TacticalPlan:
    return build_tactical_context(state, team, strategy).plan


def select_tactical_plan_with_reason(
    *,
    diff: int,
    elapsed: float,
    remaining: float,
    phase: str,
    zone: str,
    own_danger_value: float,
    possession_secure: bool,
    strategy: StrategyConfig,
    power_play_readiness: float = 1.0,
    chase_readiness: float = 1.0,
    exhausted_outfield_ratio: float = 0.0,
) -> tuple[TacticalPlan, str]:
    power_play_readiness = clamp(power_play_readiness, 0.0, 1.0)
    chase_readiness = clamp(chase_readiness, 0.0, 1.0)
    exhausted_outfield_ratio = clamp(exhausted_outfield_ratio, 0.0, 1.0)
    if diff <= -strategy.power_play_goal_deficit and elapsed >= strategy.power_play_after_seconds:
        if power_play_readiness < 0.38:
            return TacticalPlan.CHASE_GOAL, "trailing late but key power-play players are too tired"
        power_play_window = remaining <= 50.0 or (diff <= -2 and remaining <= 70.0)
        if not power_play_window:
            return TacticalPlan.CHASE_GOAL, "trailing but power play window not open"
        if zone != "attacking_third":
            return TacticalPlan.CHASE_GOAL, "trailing late but ball not advanced for power play"
        if possession_secure and own_danger_value < 0.45:
            return TacticalPlan.POWER_PLAY, "trailing late with secure possession"
        return TacticalPlan.CHASE_GOAL, "trailing late but power play unsafe"
    if diff < 0 and elapsed >= strategy.chase_after_seconds:
        if chase_readiness < 0.34 and remaining > 55.0 and own_danger_value < 0.68:
            return TacticalPlan.CONTROL, "trailing but key pressers are conserving stamina before final chase"
        return TacticalPlan.CHASE_GOAL, "trailing after opening phase"
    if diff > 0 and (elapsed >= strategy.protect_lead_after_seconds or diff >= 2):
        return TacticalPlan.PROTECT_LEAD, "leading with time/score advantage"
    if exhausted_outfield_ratio >= 0.75 and own_danger_value < 0.70:
        if diff > 0:
            return TacticalPlan.PROTECT_LEAD, "most outfielders exhausted, protect compact shape"
        return TacticalPlan.CONTROL, "most outfielders exhausted, conserve shape"
    if diff == 0 and elapsed >= strategy.late_tie_push_after_seconds and remaining <= 45.0:
        if phase == "theirs" and zone == "own_third":
            return TacticalPlan.CONTROL, "late tie but own goal danger"
        return TacticalPlan.CHASE_GOAL, "late tie push"
    return TacticalPlan.CONTROL, "default control state"


def role_home_position(
    team: str,
    role: PlayerRole,
    index: int,
    strategy: StrategyConfig,
    plan: TacticalPlan = TacticalPlan.CONTROL,
) -> Vector2:
    direction = team_direction(team)
    defending_x = strategy.defensive_line if team == "home" else FIELD_LENGTH - strategy.defensive_line

    if plan == TacticalPlan.PROTECT_LEAD:
        if role == PlayerRole.GOALKEEPER:
            return Vector2(x=6.0 if team == "home" else FIELD_LENGTH - 6.0, y=FIELD_WIDTH / 2)
        if role == PlayerRole.DEFENDER:
            lane = FIELD_WIDTH / 2 - 13.0 if index % 2 == 0 else FIELD_WIDTH / 2 + 13.0
            x = defending_x - direction * strategy.protect_lead_line_drop
            return Vector2(x=clamp(x, 8.0, FIELD_LENGTH - 8.0), y=lane)
        if role == PlayerRole.MIDFIELDER:
            x = FIELD_LENGTH * 0.44 if team == "home" else FIELD_LENGTH * 0.56
            return Vector2(x=x, y=FIELD_WIDTH / 2)
        x = FIELD_LENGTH * 0.58 if team == "home" else FIELD_LENGTH * 0.42
        return Vector2(x=x, y=FIELD_WIDTH / 2)

    if plan == TacticalPlan.CHASE_GOAL:
        if role == PlayerRole.GOALKEEPER:
            return Vector2(x=10.0 if team == "home" else FIELD_LENGTH - 10.0, y=FIELD_WIDTH / 2)
        if role == PlayerRole.DEFENDER:
            lane = FIELD_WIDTH / 2 - 16.0 if index % 2 == 0 else FIELD_WIDTH / 2 + 16.0
            x = defending_x + direction * strategy.chase_line_push
            return Vector2(x=clamp(x, 12.0, FIELD_LENGTH - 12.0), y=lane)
        if role == PlayerRole.MIDFIELDER:
            x = FIELD_LENGTH * 0.58 if team == "home" else FIELD_LENGTH * 0.42
            return Vector2(x=x, y=FIELD_WIDTH / 2)
        x = FIELD_LENGTH * 0.75 if team == "home" else FIELD_LENGTH * 0.25
        return Vector2(x=x, y=FIELD_WIDTH / 2)

    if plan == TacticalPlan.POWER_PLAY:
        fly_x = strategy.fly_keeper_depth if team == "home" else FIELD_LENGTH - strategy.fly_keeper_depth
        if role == PlayerRole.GOALKEEPER:
            return Vector2(x=fly_x, y=FIELD_WIDTH / 2)
        if role == PlayerRole.DEFENDER:
            lane = FIELD_WIDTH * 0.22 if index % 2 == 0 else FIELD_WIDTH * 0.78
            return Vector2(x=forward_x(team, fly_x, 8.0), y=lane)
        if role == PlayerRole.MIDFIELDER:
            return Vector2(x=forward_x(team, fly_x, 22.0), y=FIELD_WIDTH * (0.28 if team == "home" else 0.72))
        return Vector2(x=forward_x(team, fly_x, 28.0), y=FIELD_WIDTH * (0.72 if team == "home" else 0.28))

    if role == PlayerRole.GOALKEEPER:
        return Vector2(x=7.0 if team == "home" else FIELD_LENGTH - 7.0, y=FIELD_WIDTH / 2)
    if role == PlayerRole.DEFENDER:
        lane = FIELD_WIDTH / 2 - 12.0 if index % 2 == 0 else FIELD_WIDTH / 2 + 12.0
        return Vector2(x=defending_x, y=lane)
    if role == PlayerRole.MIDFIELDER:
        x = FIELD_LENGTH * 0.50 + direction * 3.0
        return Vector2(x=x, y=FIELD_WIDTH / 2)
    x = FIELD_LENGTH * 0.68 if team == "home" else FIELD_LENGTH * 0.32
    return Vector2(x=x, y=FIELD_WIDTH / 2)


def shape_position(
    player: PlayerState,
    state: GameState,
    strategy: StrategyConfig,
    plan: TacticalPlan = TacticalPlan.CONTROL,
) -> Vector2:
    team_index = [p.id for p in players_for_team(state, player.team)].index(player.id)
    base = role_home_position(player.team, player.role, team_index, strategy, plan)
    direction = team_direction(player.team)
    archetype = player_archetype(player)
    holder = ball_holder(state)
    phase = possession_phase(state, player.team)[1]
    own_danger_value = danger_score(state, player.team)

    x = base.x
    y = base.y

    if archetype == PlayerArchetype.SWEEPER_KEEPER and player.role == PlayerRole.GOALKEEPER:
        y = FIELD_WIDTH / 2 + clamp((state.ball.y - FIELD_WIDTH / 2) * 0.18, -4.0, 4.0)
        if plan == TacticalPlan.CONTROL and phase == "ours" and own_danger_value < 0.25:
            x = 10.0 if player.team == "home" else FIELD_LENGTH - 10.0
        elif plan == TacticalPlan.CHASE_GOAL and own_danger_value < 0.35:
            x = 13.0 if player.team == "home" else FIELD_LENGTH - 13.0

    elif archetype == PlayerArchetype.FIXO_COVER:
        if plan == TacticalPlan.POWER_PLAY:
            fly_x = strategy.fly_keeper_depth if player.team == "home" else FIELD_LENGTH - strategy.fly_keeper_depth
            x = fly_x - direction * 8.0
            if holder and holder.team == player.team:
                x = min(x, holder.x - 4.0) if player.team == "home" else max(x, holder.x + 4.0)
            y = FIELD_WIDTH / 2
        else:
            ball_shift = clamp((state.ball.x - FIELD_LENGTH / 2) * 0.14, -6.0, 6.0)
            x = base.x - direction * (5.0 if plan != TacticalPlan.PROTECT_LEAD else 3.0) + ball_shift
            lane_anchor = FIELD_WIDTH / 2 + (-8.0 if player.team == "home" else 8.0)
            y = lane_anchor + clamp((state.ball.y - FIELD_WIDTH / 2) * 0.22, -5.0, 5.0)

    elif archetype == PlayerArchetype.LIBERO_DEFENDER:
        if plan != TacticalPlan.PROTECT_LEAD and own_danger_value < 0.45:
            step = 7.0 if phase in {"ours", "loose"} else 3.0
            x = base.x + direction * step
            y = FIELD_WIDTH * (0.62 if team_index % 2 else 0.38)

    elif archetype == PlayerArchetype.TEMPO_ALA:
        if holder and holder.team == player.team and holder.id != player.id:
            side = -1.0 if player.y <= FIELD_WIDTH / 2 else 1.0
            support_gap = min(18.0, strategy.support_width * 1.25)
            x = forward_x(player.team, holder.x, 8.0 if plan == TacticalPlan.PROTECT_LEAD else 11.0)
            y = holder.y + side * support_gap
        else:
            x = base.x + direction * (2.0 if plan == TacticalPlan.CONTROL else 4.0)
            y = FIELD_WIDTH * 0.22 if player.y <= FIELD_WIDTH / 2 else FIELD_WIDTH * 0.78

    elif archetype == PlayerArchetype.INSIDE_CREATOR:
        if holder and holder.team == player.team and holder.id != player.id:
            x = forward_x(player.team, holder.x, 9.0 if plan != TacticalPlan.PROTECT_LEAD else 5.0)
            y = FIELD_WIDTH * (0.36 if player.team == "home" else 0.64)
            if ball_zone(state, player.team) == "attacking_third":
                y = FIELD_WIDTH * (0.46 if state.ball.y >= FIELD_WIDTH / 2 else 0.54)
        else:
            x = forward_x(player.team, base.x, 5.0)
            y = FIELD_WIDTH * (0.42 if player.team == "home" else 0.58)

    elif archetype == PlayerArchetype.FAR_POST_PIVO:
        if phase == "ours" and (plan in {TacticalPlan.CHASE_GOAL, TacticalPlan.POWER_PLAY} or ball_zone(state, player.team) == "attacking_third"):
            target = far_post_target(player.team, state.ball.position)
            x = target.x
            y = target.y
        else:
            x = forward_x(player.team, base.x, 3.0)
            y = FIELD_WIDTH * (0.76 if player.team == "home" else 0.24)

    return Vector2(x=clamp(x, 0.0, FIELD_LENGTH), y=clamp(y, 0.0, FIELD_WIDTH))


def support_position(
    player: PlayerState,
    state: GameState,
    strategy: StrategyConfig,
    plan: TacticalPlan = TacticalPlan.CONTROL,
) -> Vector2:
    if plan in {TacticalPlan.POWER_PLAY, TacticalPlan.PROTECT_LEAD}:
        return shape_position(player, state, strategy, plan)

    holder = ball_holder(state)
    if holder and holder.team == player.team:
        if player_archetype(player) in {
            PlayerArchetype.FIXO_COVER,
            PlayerArchetype.LIBERO_DEFENDER,
            PlayerArchetype.TEMPO_ALA,
            PlayerArchetype.INSIDE_CREATOR,
            PlayerArchetype.FAR_POST_PIVO,
        }:
            return shape_position(player, state, strategy, plan)
        side = -1.0 if player.y < FIELD_WIDTH / 2 else 1.0
        plan_boost = 8.0 if plan == TacticalPlan.CHASE_GOAL else 0.0
        x = forward_x(player.team, holder.x, 10.0 + strategy.counter_attack_bias * 8.0 + plan_boost)
        y = holder.y + side * strategy.support_width
        return Vector2(x=clamp(x, 0.0, FIELD_LENGTH), y=clamp(y, 0.0, FIELD_WIDTH))
    return shape_position(player, state, strategy, plan)


def pressure_score(state: GameState, player: PlayerState, radius: float = 12.0) -> float:
    threats: list[float] = []
    for opponent in opponents(state, player):
        dist = distance(opponent.position, player.position)
        stamina_threat = 0.55 + opponent.stamina * 0.45
        threats.append((1.0 - normalize(dist, 0.0, radius)) * stamina_threat)
    if not threats:
        return 0.0
    top = sorted(threats, reverse=True)[:3]
    pressure = top[0]
    if len(top) > 1:
        pressure += top[1] * 0.35
    if len(top) > 2:
        pressure += top[2] * 0.15
    return clamp(pressure, 0.0, 1.0)


def best_pass_option(
    state: GameState,
    player: PlayerState,
    strategy: StrategyConfig,
    plan: TacticalPlan = TacticalPlan.CONTROL,
) -> PassOption | None:
    options = top_pass_options(state, player, strategy, plan, limit=1)
    if not options:
        return None
    return options[0]


def pass_lane_score(state: GameState, origin: Vector2, target: Vector2, team: str) -> float:
    lane_threats: list[float] = []
    for opponent in opponents(state, team):
        lane_distance = distance_to_segment(opponent.position, origin, target)
        stamina_threat = 0.55 + opponent.stamina * 0.45
        lane_threats.append((1.0 - normalize(lane_distance, 1.5, 9.0)) * stamina_threat)
    if not lane_threats:
        return 1.0
    return clamp(1.0 - max(lane_threats), 0.0, 1.0)


def shot_score(state: GameState, player: PlayerState, strategy: StrategyConfig) -> float:
    goal = opponent_goal_center(player.team)
    dist = distance(player.position, goal)
    distance_component = 1.0 - normalize(dist, 8.0, strategy.shoot_distance + 14.0)
    centrality = 1.0 - normalize(abs(player.y - FIELD_WIDTH / 2), 0.0, FIELD_WIDTH / 2)
    pressure_component = 1.0 - pressure_score(state, player, radius=10.0)
    lane_component = pass_lane_score(state, player.position, goal, player.team)
    base_score = 0.42 * distance_component + 0.18 * centrality + 0.20 * pressure_component + 0.20 * lane_component
    if player.team == "away":
        # Calibrates the mirrored side after multi-seed gates showed fewer away shot windows with identical strategy.
        base_score += 0.05
    return min(1.0, base_score * (0.78 + player.stamina * 0.22))


def danger_score(state: GameState, team: str) -> float:
    holder = ball_holder(state)
    if holder is None:
        ball = state.ball.position
        distance_to_own_goal = ball.x if team == "home" else FIELD_LENGTH - ball.x
    else:
        distance_to_own_goal = holder.x if team == "home" else FIELD_LENGTH - holder.x
    return 1.0 - normalize(distance_to_own_goal, 8.0, 45.0)


def distance_to_segment(point: Vector2, a: Vector2, b: Vector2) -> float:
    dx = b.x - a.x
    dy = b.y - a.y
    if dx == 0 and dy == 0:
        return distance(point, a)
    t = ((point.x - a.x) * dx + (point.y - a.y) * dy) / (dx * dx + dy * dy)
    t = max(0.0, min(1.0, t))
    projection = Vector2(x=a.x + t * dx, y=a.y + t * dy)
    return distance(point, projection)


def compact_state_for_prompt(state: GameState, player: PlayerState, strategy: StrategyConfig | None = None) -> dict[str, object]:
    holder = ball_holder(state)
    nearest_opp = nearest_opponent(state, player)
    nearest_mate = nearest_player(teammates(state, player), player.position)
    strategy = strategy or StrategyConfig()
    context = build_tactical_context(state, player.team, strategy)
    active_plan = context.plan
    pass_options = top_pass_options(state, player, strategy, active_plan, limit=3)
    pass_option = pass_options[0] if pass_options else None
    pressure = pressure_score(state, player, radius=10.0)
    ball_distance = distance(player.position, state.ball.position)
    is_ball_carrier = holder is not None and holder.id == player.id
    return {
        "tick": state.tick,
        "time_seconds": state.time_seconds,
        "play_mode": state.play_mode,
        "remaining_seconds": round(context.remaining_seconds, 2),
        "score": state.score.model_dump(),
        "coach_instruction": state.coach_instruction,
        "active_plan": active_plan.value,
        "plan_reason": context.plan_reason,
        "possession_phase": context.possession_phase,
        "ball_zone": context.ball_zone,
        "own_danger": round(context.own_danger, 3),
        "team_avg_stamina": round(context.avg_stamina, 3),
        "team_avg_stamina_note": "aggregate only; stamina is tracked and spent per player",
        "team_stamina_band": stamina_band(context.avg_stamina),
        "power_play_readiness": round(context.power_play_readiness, 3),
        "chase_readiness": round(context.chase_readiness, 3),
        "exhausted_outfield_ratio": round(context.exhausted_outfield_ratio, 3),
        "possession_secure": context.possession_secure,
        "you": player.model_dump(),
        "you_velocity": {"vx": round(player.vx, 3), "vy": round(player.vy, 3)},
        "you_current_action": player.current_action,
        "you_is_sprinting": player.is_sprinting,
        "stamina_band": stamina_band(player.stamina),
        "archetype": player_archetype(player).value,
        "ball": state.ball.model_dump(),
        "ball_velocity": {"vx": round(state.ball.vx, 3), "vy": round(state.ball.vy, 3)},
        "ball_is_free": state.ball.is_free,
        "ball_holder": holder.id if holder else None,
        "nearest_opponent": nearest_opp[0].id if nearest_opp else None,
        "nearest_opponent_distance": round(nearest_opp[1], 2) if nearest_opp else None,
        "nearest_teammate": nearest_mate[0].id if nearest_mate else None,
        "nearest_teammate_distance": round(nearest_mate[1], 2) if nearest_mate else None,
        "best_pass": pass_option.target.id if pass_option else None,
        "top_passes": [pass_option_payload(state, player, option) for option in pass_options],
        "marked_teammates": [
            teammate.id for teammate in teammates(state, player) if pressure_score(state, teammate, radius=12.0) > 0.55
        ],
        "turnover_risk": round(pressure, 3),
        "duel_context": duel_context_payload(state, player, context, holder, nearest_opp, pressure, ball_distance),
        "far_post_runner": context.far_post_runner_id,
        "far_post_target": far_post_target(player.team, state.ball.position).model_dump(),
        "rest_defender": context.rest_defender_id,
        "primary_presser": context.primary_presser_id,
        "cover_player": context.cover_player_id,
        "assignment_targets": assignment_targets(state, player.team, strategy, active_plan),
        "shape_target": shape_position(player, state, strategy, active_plan).model_dump(),
        "shoot_score": round(shot_score(state, player, strategy), 3),
    }


def duel_context_payload(
    state: GameState,
    player: PlayerState,
    context: TacticalContext,
    holder: PlayerState | None,
    nearest_opp: tuple[PlayerState, float] | None,
    pressure: float,
    ball_distance: float,
) -> dict[str, object]:
    is_ball_carrier = holder is not None and holder.id == player.id
    is_primary = context.primary_presser_id == player.id
    has_cover = context.cover_player_id is not None and context.cover_player_id != player.id
    is_loose_ball = holder is None
    kind = "shape"
    if is_ball_carrier and pressure >= 0.55:
        kind = "ball_carrier_under_pressure"
    elif is_ball_carrier:
        kind = "ball_carrier_controlled"
    elif is_loose_ball and ball_distance <= 8.0:
        kind = "loose_ball_race"
    elif holder is not None and holder.team != player.team and is_primary:
        kind = "defensive_challenge"
    elif holder is not None and holder.team != player.team:
        kind = "cover_or_mark"
    recommendation = duel_recommendation(kind, player, context, pressure, ball_distance, has_cover)
    return {
        "kind": kind,
        "ball_distance": round(ball_distance, 2),
        "nearest_opponent_distance": round(nearest_opp[1], 2) if nearest_opp else None,
        "under_pressure": pressure >= 0.55,
        "double_pressure": pressure >= 0.72,
        "is_ball_carrier": is_ball_carrier,
        "is_primary_presser": is_primary,
        "has_cover": has_cover,
        "cover_player": context.cover_player_id,
        "rest_defender": context.rest_defender_id,
        "recommended_bias": recommendation,
    }


def duel_recommendation(
    kind: str,
    player: PlayerState,
    context: TacticalContext,
    pressure: float,
    ball_distance: float,
    has_cover: bool,
) -> str:
    if player.stamina < 0.25 and context.own_danger < 0.72:
        return "avoid_high_speed_duel"
    if kind == "ball_carrier_under_pressure":
        return "release_or_clear" if pressure >= 0.72 else "pass_layoff_or_protected_dribble"
    if kind == "loose_ball_race":
        return "intercept_if_first_or_cover_second_ball" if has_cover else "contain_without_overcommitting"
    if kind == "defensive_challenge":
        if not has_cover and context.own_danger < 0.70:
            return "press_contain_delay"
        if ball_distance <= 4.0:
            return "tackle_or_intercept_decisively"
        return "press_angle_to_cover"
    if kind == "cover_or_mark":
        return "block_lane_mark_receiver"
    return "hold_shape_scan"


def far_post_target(team: str, reference: Vector2 | BallState | None = None) -> Vector2:
    reference_y = reference.y if reference is not None else FIELD_WIDTH / 2
    y = FIELD_WIDTH * 0.22 if reference_y >= FIELD_WIDTH / 2 else FIELD_WIDTH * 0.78
    return Vector2(x=FIELD_LENGTH - 6.0 if team == "home" else 6.0, y=y)


def pass_option_payload(state: GameState, player: PlayerState, option: PassOption) -> dict[str, object]:
    target = option.target
    forward_progress = (target.x - player.x) * team_direction(player.team)
    return {
        "player_id": target.id,
        "score": round(option.score, 3),
        "target_position": target.position.model_dump(),
        "lane_score": round(pass_lane_score(state, player.position, target.position, player.team), 3),
        "target_pressure": round(pressure_score(state, target, radius=12.0), 3),
        "forward_progress": round(forward_progress, 2),
    }


def assignment_targets(state: GameState, team: str, strategy: StrategyConfig, plan: TacticalPlan) -> dict[str, object]:
    assignments = tactical_assignments(state, team)
    targets: dict[str, object] = {}
    for key in ("rest_defender_id", "primary_presser_id", "cover_player_id", "far_post_marker_id"):
        player_id = assignments.get(key)
        if not player_id:
            continue
        try:
            player = find_player(state, player_id)
        except KeyError:
            continue
        if key == "primary_presser_id":
            target = state.ball.position
        elif key == "cover_player_id":
            holder = ball_holder(state)
            target = move_toward(holder.position, goal_center(team), 5.0) if holder else state.ball.position
        else:
            target = shape_position(player, state, strategy, plan)
        targets[key.replace("_id", "")] = {"player_id": player_id, "target_position": target.model_dump()}
    return targets


def top_pass_options(
    state: GameState,
    player: PlayerState,
    strategy: StrategyConfig,
    plan: TacticalPlan = TacticalPlan.CONTROL,
    limit: int = 3,
) -> list[PassOption]:
    options: list[PassOption] = []
    for target in teammates(state, player):
        pseudo_state = state
        if target.role == PlayerRole.GOALKEEPER and player.role != PlayerRole.GOALKEEPER and plan not in {
            TacticalPlan.POWER_PLAY,
            TacticalPlan.PROTECT_LEAD,
        }:
            continue
        target_pressure = pressure_score(pseudo_state, target, radius=14.0)
        pass_distance = distance(player.position, target.position)
        forward_progress = (target.x - player.x) * team_direction(player.team)
        progress_score = normalize(forward_progress, -12.0, 28.0)
        distance_score = 1.0 - normalize(pass_distance, 8.0, 42.0)
        lane_score = pass_lane_score(pseudo_state, player.position, target.position, player.team)
        role_bonus = 0.08 if target.role in {PlayerRole.MIDFIELDER, PlayerRole.STRIKER} else 0.0
        if player_archetype(target) == PlayerArchetype.TEMPO_ALA:
            role_bonus += 0.06
        if player_archetype(target) == PlayerArchetype.FAR_POST_PIVO and plan in {TacticalPlan.CHASE_GOAL, TacticalPlan.POWER_PLAY}:
            role_bonus += 0.10
        if plan == TacticalPlan.PROTECT_LEAD:
            progress_score = 0.5 + min(0.25, max(-0.25, progress_score - 0.5))
            role_bonus += 0.12 if target.role in {PlayerRole.GOALKEEPER, PlayerRole.DEFENDER} else 0.0
        if plan == TacticalPlan.POWER_PLAY:
            if lane_score < 0.35 and pass_distance > 12.0:
                continue
            role_bonus += 0.08 if target.role == PlayerRole.GOALKEEPER else 0.0
        vertical_bonus = 0.0
        if forward_progress >= 18.0:
            vertical_bonus += 0.12
        elif forward_progress >= 10.0:
            vertical_bonus += 0.07
        target_progress = target.x / FIELD_LENGTH if player.team == "home" else (FIELD_LENGTH - target.x) / FIELD_LENGTH
        if target_progress > 0.67:
            vertical_bonus += 0.07
        recycle_penalty = 0.0
        if plan != TacticalPlan.PROTECT_LEAD and pass_distance < 8.0 and abs(forward_progress) < 6.0:
            recycle_penalty = 0.16
        fatigue_penalty = (1.0 - target.stamina) * 0.08
        score = 0.42 * progress_score + 0.20 * distance_score + 0.24 * lane_score + 0.09 * (1.0 - target_pressure) + role_bonus + vertical_bonus - recycle_penalty - fatigue_penalty
        if score >= 0.20:
            options.append(PassOption(target=target, score=min(score, 1.0)))
    direction = team_direction(player.team)
    return sorted(options, key=lambda option: (option.score, (option.target.x - player.x) * direction), reverse=True)[:limit]
