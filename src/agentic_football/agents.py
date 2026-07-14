from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Protocol

from pydantic import ValidationError

from .constants import FIELD_LENGTH, FIELD_WIDTH, GOAL_WIDTH, PLAYER_CONTROL_RADIUS
from .geometry import clamp, distance, forward_x, move_toward, opponent_goal_center, team_direction
from .schema import ActionType, AgentCommand, DecisionResult, GameState, PlayerArchetype, PlayerRole, PlayerState, StrategyConfig, TacticalPlan, Vector2
from .tactics import (
    TacticalContext,
    ball_holder,
    best_pass_option,
    build_tactical_context,
    danger_score,
    find_player,
    nearest_player,
    opponents,
    player_archetype,
    pressure_score,
    shape_position,
    shot_score,
    support_position,
)


class FootballAgent(Protocol):
    player_id: str

    def decide(self, state: GameState) -> DecisionResult:
        ...


@dataclass
class HeuristicFootballAgent:
    player_id: str
    strategy: StrategyConfig

    def decide(self, state: GameState) -> DecisionResult:
        started = time.perf_counter()
        try:
            player = find_player(state, self.player_id)
            command = self._decide_command(state, player)
            AgentCommand.model_validate(command.model_dump())
            return DecisionResult(command=command, elapsed_ms=(time.perf_counter() - started) * 1000)
        except (KeyError, ValidationError, ValueError) as exc:
            fallback = AgentCommand.fallback_hold(self.player_id, reason=f"fallback: {type(exc).__name__}")
            return DecisionResult(
                command=fallback,
                elapsed_ms=(time.perf_counter() - started) * 1000,
                valid=False,
                fallback_reason=str(exc),
            )

    def _decide_command(self, state: GameState, player: PlayerState) -> AgentCommand:
        if state.play_mode in {"kickoff", "goal_kick", "corner", "throw_in"}:
            return self._restart_command(state, player)
        holder = ball_holder(state)
        context = build_tactical_context(state, player.team, self.strategy)
        plan = context.plan
        if holder and holder.id == player.id:
            return self._with_ball(state, player, context)
        if holder and holder.team != player.team:
            return self._defend(state, player, holder, context)
        if holder and holder.team == player.team:
            return self._support_attack(state, player, holder, context)
        return self._chase_or_shape(state, player, context)

    def _restart_command(self, state: GameState, player: PlayerState) -> AgentCommand:
        taker_id = state.ball.owner_player_id
        if player.id != taker_id:
            context = build_tactical_context(state, player.team, self.strategy)
            if taker_id and taker_id.startswith(player.team):
                target = shape_position(player, state, self.strategy, context.plan)
                return AgentCommand(
                    player_id=player.id,
                    action=ActionType.SUPPORT,
                    target_position=target,
                    power=self._fatigue_power(player, 0.34),
                    risk=0.08,
                    rationale=f"{state.play_mode} support shape",
                )
            return AgentCommand(player_id=player.id, action=ActionType.HOLD, power=0.0, risk=0.08, rationale=f"{state.play_mode} hold restart distance")
        option = best_pass_option(state, player, self.strategy, build_tactical_context(state, player.team, self.strategy).plan)
        if option:
            return self._pass(player, option.target.id, option.score, f"{state.play_mode} restart pass")
        return self._clear(player, f"{state.play_mode} pressure clear")

    def _with_ball(self, state: GameState, player: PlayerState, context: TacticalContext) -> AgentCommand:
        plan = context.plan
        nearest_threat = nearest_player(opponents(state, player), player.position)
        pressure = pressure_score(state, player)
        shot = shot_score(state, player, self.strategy)
        option = best_pass_option(state, player, self.strategy, plan)
        pass_threshold = self._pass_threshold(plan)
        archetype = player_archetype(player)

        if player.role == PlayerRole.GOALKEEPER:
            if plan == TacticalPlan.POWER_PLAY:
                return self._keeper_power_play_command(state, player, pressure, shot)
            if plan == TacticalPlan.PROTECT_LEAD and pressure < 0.35:
                option = best_pass_option(state, player, self.strategy, plan)
                if option and option.score >= self._pass_threshold(plan):
                    return self._pass(player, option.target.id, option.score, "protect lead outlet")
            if danger_score(state, player.team) > 0.45 or pressure > 0.45:
                return self._clear(player, "keeper clears pressure")
            option = best_pass_option(state, player, self.strategy, plan)
            if option:
                return self._pass(player, option.target.id, option.score, "keeper safe outlet")
            return self._clear(player, "keeper no safe outlet")

        if self._direct_shot_window(player, context, shot, pressure, option, pass_threshold):
            return self._shoot(player, shot, pressure, "direct finishing window")

        if archetype == PlayerArchetype.FAR_POST_PIVO and pressure > 0.42 and option and option.score >= max(0.25, pass_threshold - 0.08):
            return self._pass(player, option.target.id, option.score, "pivo layoff")

        if archetype == PlayerArchetype.TEMPO_ALA and option and option.score >= max(0.25, pass_threshold - 0.05):
            if shot < self._shot_threshold(plan) + 0.12 or pressure > 0.30:
                return self._pass(player, option.target.id, option.score, "tempo third-man pass")

        if archetype == PlayerArchetype.FIXO_COVER and pressure > 0.48:
            if option and option.score >= max(0.30, pass_threshold - 0.04):
                return self._pass(player, option.target.id, option.score, "fixo calm outlet")
            return self._clear(player, "fixo clears central danger")

        if plan == TacticalPlan.PROTECT_LEAD and pressure < 0.25:
            if option and option.score >= pass_threshold:
                return self._pass(player, option.target.id, option.score, "protect lead recycle")
            return self._corner_keepaway(player, "protect lead corner")

        if player.stamina < 0.30 and option and option.score >= max(0.25, pass_threshold - 0.06):
            return self._pass(player, option.target.id, option.score, "fatigue outlet")

        if self._should_progressive_carry(state, player, context, pressure, option):
            return self._progressive_carry(state, player, context, pressure)

        if shot >= self._shot_threshold(plan):
            return self._shoot(player, shot, pressure, f"shot score {shot:.2f}")

        if option and option.score >= pass_threshold:
            reason = "power play circulate" if plan == TacticalPlan.POWER_PLAY else "best outlet"
            return self._pass(player, option.target.id, option.score, reason)

        if pressure >= 0.72:
            if option and option.score >= 0.20:
                return self._pass(player, option.target.id, option.score, "double pressure release")
            return self._clear(player, "double pressure emergency release")

        if player.role == PlayerRole.DEFENDER and pressure > (0.45 if plan == TacticalPlan.PROTECT_LEAD else 0.60):
            return self._clear(player, "defender clears pressure")

        if archetype == PlayerArchetype.LIBERO_DEFENDER and player.role == PlayerRole.DEFENDER and pressure < 0.28 and danger_score(state, player.team) < 0.35:
            return self._libero_carry(state, player, plan)

        if plan == TacticalPlan.PROTECT_LEAD and pressure < 0.35:
            return self._corner_keepaway(player, "protect lead keepaway")

        dribble_step = 8.0 if plan != TacticalPlan.PROTECT_LEAD else 3.0
        if plan == TacticalPlan.CHASE_GOAL:
            dribble_step += 5.0
        if plan == TacticalPlan.POWER_PLAY:
            dribble_step = 5.0
        dribble_step *= self._fatigue_effort_multiplier(player)
        target = Vector2(
            x=forward_x(player.team, player.x, dribble_step + self.strategy.counter_attack_bias * 6.0),
            y=min(max(player.y + self._lane_nudge(player), 8.0), FIELD_WIDTH - 8.0),
        )
        if nearest_threat and nearest_threat[1] < PLAYER_CONTROL_RADIUS * 1.5 and pressure > 0.70:
            target = move_toward(player.position, target, 5.0)
        return AgentCommand(
            player_id=player.id,
            action=ActionType.DRIBBLE,
            target_position=target,
            power=self._fatigue_power(player, 0.50 if plan == TacticalPlan.PROTECT_LEAD else 0.58),
            risk=min(1.0, 0.35 + pressure * 0.45),
            rationale=f"{plan.value.lower()} carry",
        )

    def _should_progressive_carry(self, state: GameState, player: PlayerState, context: TacticalContext, pressure: float, option) -> bool:
        if player.role == PlayerRole.GOALKEEPER:
            return False
        if context.plan == TacticalPlan.PROTECT_LEAD:
            return False
        if pressure > 0.55 or player.stamina < 0.34 or context.own_danger > 0.58:
            return False
        if player.role == PlayerRole.DEFENDER and context.ball_zone != "own_third":
            return False
        option_progress = 0.0
        if option is not None:
            option_progress = (option.target.x - player.x) * team_direction(player.team)
        if context.ball_zone == "middle_third" and option_progress < 10.0:
            return True
        if context.ball_zone == "own_third" and player.role in {PlayerRole.DEFENDER, PlayerRole.MIDFIELDER} and option_progress < 8.0:
            return True
        return False

    def _progressive_carry(self, state: GameState, player: PlayerState, context: TacticalContext, pressure: float) -> AgentCommand:
        step = 11.0 if context.plan == TacticalPlan.CONTROL else 14.0
        if player_archetype(player) == PlayerArchetype.INSIDE_CREATOR:
            step += 2.0
        if player_archetype(player) == PlayerArchetype.FAR_POST_PIVO:
            step = max(8.0, step - 2.0)
        if context.ball_zone == "own_third":
            step = min(step, 9.0)
        step *= self._fatigue_effort_multiplier(player)
        lane = player.y
        if abs(lane - FIELD_WIDTH / 2) < 5.0:
            lane += FIELD_WIDTH * (0.16 if player_archetype(player) == PlayerArchetype.FAR_POST_PIVO else -0.16)
        lane += self._lane_nudge(player) * 0.45
        target = Vector2(
            x=forward_x(player.team, player.x, step),
            y=clamp(lane, 8.0, FIELD_WIDTH - 8.0),
        )
        return AgentCommand(
            player_id=player.id,
            action=ActionType.DRIBBLE,
            target_position=target,
            power=self._fatigue_power(player, 0.62 if context.plan == TacticalPlan.CHASE_GOAL else 0.54),
            risk=clamp(0.20 + pressure * 0.35, 0.16, 0.48),
            rationale="progressive carry out of midfield",
        )

    def _defend(self, state: GameState, player: PlayerState, holder: PlayerState, context: TacticalContext) -> AgentCommand:
        plan = context.plan
        ball_distance = distance(player.position, state.ball.position)
        own_danger = danger_score(state, player.team)

        if player.role == PlayerRole.GOALKEEPER:
            if plan == TacticalPlan.POWER_PLAY and context.possession_phase == "theirs":
                return self._keeper_goal_recovery(player, "fly keeper recovery")
            if context.possession_phase == "theirs" and self._keeper_is_stranded(player):
                return self._keeper_goal_recovery(player, "keeper recovery")
            if own_danger > 0.60:
                return AgentCommand(
                    player_id=player.id,
                    action=ActionType.INTERCEPT,
                    target_position=state.ball.position,
                    power=self._fatigue_power(player, 0.82),
                    risk=0.42,
                    rationale="protect goalmouth",
                )
            return self._move_to_shape(state, player, "keeper holds line", plan)

        nearest_to_ball = nearest_player([p for p in state.players if p.team == player.team], state.ball.position)
        is_nearest = nearest_to_ball is not None and nearest_to_ball[0].id == player.id
        press_radius = self._press_radius(plan) * self._press_stamina_modifier(player, context)
        if (
            player.id == context.rest_defender_id
            and player.id != context.primary_presser_id
            and plan in {TacticalPlan.CHASE_GOAL, TacticalPlan.POWER_PLAY}
            and own_danger < 0.70
        ):
            return self._move_to_shape(state, player, "rest defender cover", plan)
        if player_archetype(player) == PlayerArchetype.FIXO_COVER and player.id != context.primary_presser_id and own_danger < 0.65:
            return self._move_to_shape(state, player, "fixo protects central counter", plan)
        if ball_distance < 2.8 and (is_nearest or own_danger > 0.55):
            has_cover = context.cover_player_id is not None and context.cover_player_id != player.id
            if not has_cover and own_danger < 0.70:
                return AgentCommand(
                    player_id=player.id,
                    action=ActionType.PRESS,
                    target_position=state.ball.position,
                    power=self._fatigue_power(player, 0.54),
                    risk=0.24,
                    rationale="contain until cover arrives",
                )
            return AgentCommand(player_id=player.id, action=ActionType.TACKLE, power=self._fatigue_power(player, 0.72), risk=0.55, rationale="close tackle")
        can_press = (player.id == context.primary_presser_id or (own_danger > 0.58 and is_nearest)) and (player.stamina >= 0.24 or own_danger > 0.72)
        if ball_distance <= press_radius and can_press:
            contain_power = 0.48 if plan == TacticalPlan.PROTECT_LEAD and player.role == PlayerRole.STRIKER else 0.62
            return AgentCommand(
                player_id=player.id,
                action=ActionType.PRESS,
                target_position=state.ball.position,
                power=self._fatigue_power(player, 0.76 if plan in {TacticalPlan.CHASE_GOAL, TacticalPlan.POWER_PLAY} else contain_power),
                risk=0.52 if plan in {TacticalPlan.CHASE_GOAL, TacticalPlan.POWER_PLAY} else 0.30,
                rationale=f"{plan.value.lower()} pressure",
            )

        if player.id == context.cover_player_id and plan in {TacticalPlan.CHASE_GOAL, TacticalPlan.POWER_PLAY}:
            cover_target = move_toward(holder.position, self._own_goal(player.team), 5.0)
            return AgentCommand(
                player_id=player.id,
                action=ActionType.INTERCEPT,
                target_position=cover_target,
                power=self._fatigue_power(player, 0.58),
                risk=0.28,
                rationale="cover passing lane",
            )

        mark_target = self._mark_target(state, player, holder)
        if context.far_post_marker_id == player.id and context.far_post_runner_id:
            try:
                mark_target = find_player(state, context.far_post_runner_id)
            except KeyError:
                mark_target = mark_target
        if mark_target:
            mark_point = move_toward(mark_target.position, state.ball.position, 3.0)
            return AgentCommand(
                player_id=player.id,
                action=ActionType.MARK,
                target_player_id=mark_target.id,
                target_position=mark_point,
                power=self._fatigue_power(player, 0.45),
                risk=0.24,
                rationale=f"mark {mark_target.id}",
            )
        return self._move_to_shape(state, player, "recover shape", plan)

    def _support_attack(self, state: GameState, player: PlayerState, holder: PlayerState, context: TacticalContext) -> AgentCommand:
        plan = context.plan
        if player.role == PlayerRole.GOALKEEPER:
            if plan == TacticalPlan.POWER_PLAY and holder.x * (1 if player.team == "home" else -1) < player.x * (1 if player.team == "home" else -1):
                return self._keeper_goal_recovery(player, "keeper behind ball")
            return self._move_to_shape(state, player, "fly keeper support" if plan == TacticalPlan.POWER_PLAY else "keeper support shape", plan)
        if player.role == PlayerRole.DEFENDER and danger_score(state, player.team) < 0.20 and plan == TacticalPlan.CONTROL:
            if player_archetype(player) != PlayerArchetype.LIBERO_DEFENDER:
                return self._move_to_shape(state, player, "defender holds rest defense", plan)
        if player.id == context.rest_defender_id and plan in {TacticalPlan.CHASE_GOAL, TacticalPlan.POWER_PLAY}:
            return self._move_to_shape(state, player, "rest defense support", plan)
        target = support_position(player, state, self.strategy, plan)
        if player_archetype(player) == PlayerArchetype.FAR_POST_PIVO and plan in {TacticalPlan.CHASE_GOAL, TacticalPlan.POWER_PLAY}:
            target = self._far_post_target(player.team, state.ball.position.y)
        support_distance = distance(player.position, target)
        if plan == TacticalPlan.PROTECT_LEAD and player.role == PlayerRole.STRIKER and support_distance < 12.0:
            return AgentCommand(player_id=player.id, action=ActionType.HOLD, power=0.0, risk=0.0, rationale="protect lead first defender slot")
        if support_distance < 2.0 or (player.stamina < 0.22 and plan != TacticalPlan.POWER_PLAY and support_distance < 8.0):
            return AgentCommand(player_id=player.id, action=ActionType.HOLD, power=0.0, risk=0.0, rationale="good support slot")
        support_power = 0.34 if plan == TacticalPlan.PROTECT_LEAD else 0.62 if plan in {TacticalPlan.CHASE_GOAL, TacticalPlan.POWER_PLAY} else 0.42
        return AgentCommand(
            player_id=player.id,
            action=ActionType.SUPPORT,
            target_position=target,
            power=self._fatigue_power(player, support_power),
            risk=0.28 if plan in {TacticalPlan.CHASE_GOAL, TacticalPlan.POWER_PLAY} else 0.14,
            rationale=f"{plan.value.lower()} support",
        )

    def _chase_or_shape(self, state: GameState, player: PlayerState, context: TacticalContext) -> AgentCommand:
        plan = context.plan
        ball_distance = distance(player.position, state.ball.position)
        if player.role == PlayerRole.GOALKEEPER and self._keeper_should_claim_loose_ball(state, player, ball_distance):
            return AgentCommand(
                player_id=player.id,
                action=ActionType.INTERCEPT,
                target_position=state.ball.position,
                power=self._fatigue_power(player, 0.78),
                risk=0.24,
                rationale="keeper claims loose ball",
            )
        if player.role == PlayerRole.GOALKEEPER and context.possession_phase != "ours" and self._keeper_is_stranded(player):
            if ball_distance <= 12.0:
                return AgentCommand(
                    player_id=player.id,
                    action=ActionType.INTERCEPT,
                    target_position=state.ball.position,
                    power=self._fatigue_power(player, 0.82),
                    risk=0.38,
                    rationale="sweep loose ball",
                )
            return self._keeper_recovery(state, player, "keeper loose-ball recovery")
        nearest = nearest_player([p for p in state.players if p.team == player.team], state.ball.position)
        if nearest and nearest[0].id == player.id and ball_distance <= self._press_radius(plan):
            return AgentCommand(
                player_id=player.id,
                action=ActionType.INTERCEPT,
                target_position=state.ball.position,
                power=self._fatigue_power(player, 0.66),
                risk=0.32,
                rationale="claim loose ball",
            )
        return self._move_to_shape(state, player, "loose ball shape", plan)

    def _move_to_shape(self, state: GameState, player: PlayerState, reason: str, plan: TacticalPlan) -> AgentCommand:
        target = shape_position(player, state, self.strategy, plan)
        power = 0.62 if plan in {TacticalPlan.CHASE_GOAL, TacticalPlan.POWER_PLAY} else 0.42 if plan == TacticalPlan.PROTECT_LEAD else 0.44
        power = self._fatigue_power(player, power)
        return AgentCommand(player_id=player.id, action=ActionType.MOVE, target_position=target, power=power, risk=0.12, rationale=reason)

    def _libero_carry(self, state: GameState, player: PlayerState, plan: TacticalPlan) -> AgentCommand:
        target = shape_position(player, state, self.strategy, plan)
        if distance(player.position, target) < 2.0:
            target = Vector2(x=forward_x(player.team, player.x, 7.0), y=clamp(player.y, FIELD_WIDTH * 0.28, FIELD_WIDTH * 0.72))
        return AgentCommand(
            player_id=player.id,
            action=ActionType.DRIBBLE,
            target_position=target,
            power=self._fatigue_power(player, 0.46),
            risk=0.22,
            rationale="libero carries into midfield",
        )

    def _pass(self, player: PlayerState, target_id: str, score: float, reason: str) -> AgentCommand:
        return AgentCommand(
            player_id=player.id,
            action=ActionType.PASS,
            target_player_id=target_id,
            power=min(1.0, 0.44 + score * 0.35),
            risk=max(0.05, 1.0 - score),
            rationale=reason,
        )

    def _shoot(self, player: PlayerState, shot: float, pressure: float, reason: str) -> AgentCommand:
        return AgentCommand(
            player_id=player.id,
            action=ActionType.SHOOT,
            target_position=self._finish_target(player),
            power=min(1.0, 0.66 + shot * 0.30),
            risk=min(1.0, 0.34 + pressure),
            rationale=reason,
        )

    def _finish_target(self, player: PlayerState) -> Vector2:
        goal = opponent_goal_center(player.team)
        offset = GOAL_WIDTH * 0.34
        y = FIELD_WIDTH / 2 + (offset if player.y < FIELD_WIDTH / 2 else -offset)
        return Vector2(x=goal.x, y=clamp(y, FIELD_WIDTH / 2 - GOAL_WIDTH / 2, FIELD_WIDTH / 2 + GOAL_WIDTH / 2))

    def _clear(self, player: PlayerState, reason: str) -> AgentCommand:
        return AgentCommand(
            player_id=player.id,
            action=ActionType.CLEAR,
            target_position=Vector2(x=FIELD_LENGTH if player.team == "home" else 0.0, y=FIELD_WIDTH / 2),
            power=0.86,
            risk=0.28,
            rationale=reason,
        )

    def _corner_keepaway(self, player: PlayerState, reason: str) -> AgentCommand:
        x = FIELD_LENGTH - 3.0 if player.team == "home" else 3.0
        y = 6.0 if player.y < FIELD_WIDTH / 2 else FIELD_WIDTH - 6.0
        return AgentCommand(
            player_id=player.id,
            action=ActionType.DRIBBLE,
            target_position=Vector2(x=x, y=y),
            power=0.42,
            risk=0.18,
            rationale=reason,
        )

    def _keeper_recovery(self, state: GameState, player: PlayerState, reason: str) -> AgentCommand:
        near_ball = distance(player.position, state.ball.position) <= 18.0
        target = state.ball.position if near_ball else self._own_goal(player.team)
        action = ActionType.INTERCEPT if near_ball else ActionType.MOVE
        return AgentCommand(
            player_id=player.id,
            action=action,
            target_position=target,
            power=self._fatigue_power(player, 0.86),
            risk=0.30,
            rationale=reason,
        )

    def _keeper_goal_recovery(self, player: PlayerState, reason: str) -> AgentCommand:
        return AgentCommand(
            player_id=player.id,
            action=ActionType.MOVE,
            target_position=self._own_goal(player.team),
            power=self._fatigue_power(player, 0.86),
            risk=0.24,
            rationale=reason,
        )

    def _keeper_is_stranded(self, player: PlayerState) -> bool:
        return player.x > 20.0 if player.team == "home" else player.x < FIELD_LENGTH - 20.0

    def _keeper_should_claim_loose_ball(self, state: GameState, player: PlayerState, ball_distance: float) -> bool:
        if state.ball.owner_player_id is not None or ball_distance > 8.0:
            return False
        if player.team == "home":
            return state.ball.x <= 18.0
        return state.ball.x >= FIELD_LENGTH - 18.0

    def _own_goal(self, team: str) -> Vector2:
        return Vector2(x=5.0 if team == "home" else FIELD_LENGTH - 5.0, y=FIELD_WIDTH / 2)

    def _far_post_target(self, team: str, reference_y: float | None = None) -> Vector2:
        x = FIELD_LENGTH - 6.0 if team == "home" else 6.0
        y = FIELD_WIDTH * 0.22 if (reference_y or FIELD_WIDTH / 2) >= FIELD_WIDTH / 2 else FIELD_WIDTH * 0.78
        return Vector2(x=x, y=y)

    def _keeper_power_play_command(self, state: GameState, player: PlayerState, pressure: float, shot: float) -> AgentCommand:
        own_danger = danger_score(state, player.team)
        if own_danger > 0.65 or pressure > 0.78:
            return self._clear(player, "fly keeper emergency clear")
        if shot >= self._shot_threshold(TacticalPlan.POWER_PLAY) + 0.12:
            return AgentCommand(
                player_id=player.id,
                action=ActionType.SHOOT,
                target_position=opponent_goal_center(player.team),
                power=0.82,
                risk=0.58,
                rationale="fly keeper shot",
            )
        option = best_pass_option(state, player, self.strategy, TacticalPlan.POWER_PLAY)
        if option and option.score >= self._pass_threshold(TacticalPlan.POWER_PLAY):
            return self._pass(player, option.target.id, option.score, "fly keeper circulate")
        target = shape_position(player, state, self.strategy, TacticalPlan.POWER_PLAY)
        if distance(player.position, target) > 2.0:
            return AgentCommand(
                player_id=player.id,
                action=ActionType.DRIBBLE,
                target_position=target,
                power=self._fatigue_power(player, 0.45),
                risk=0.42,
                rationale="enter fly keeper lane",
            )
        return AgentCommand(player_id=player.id, action=ActionType.HOLD, power=0.0, risk=0.18, rationale="fly keeper hub")

    def _shot_threshold(self, plan: TacticalPlan) -> float:
        adjustment = {
            TacticalPlan.CONTROL: 0.0,
            TacticalPlan.CHASE_GOAL: -0.07,
            TacticalPlan.PROTECT_LEAD: 0.15,
            TacticalPlan.POWER_PLAY: -0.05,
        }[plan]
        return clamp(self.strategy.shoot_score_threshold + adjustment, 0.30, 0.90)

    def _direct_shot_window(self, player: PlayerState, context: TacticalContext, shot: float, pressure: float, option, pass_threshold: float) -> bool:
        plan = context.plan
        goal_distance = distance(player.position, opponent_goal_center(player.team))
        if plan == TacticalPlan.PROTECT_LEAD:
            if player.role == PlayerRole.GOALKEEPER:
                return False
            counter_window = context.ball_zone == "attacking_third" and context.own_danger < 0.45
            if not counter_window:
                return False
            return goal_distance <= 39.0 and pressure <= 0.58 and shot >= max(0.32, self.strategy.shoot_score_threshold - 0.18)
        if option and option.score >= max(0.72, pass_threshold + 0.12):
            if goal_distance > 42.0 and shot < self._shot_threshold(plan) + 0.12:
                return False
        archetype = player_archetype(player)
        if plan == TacticalPlan.CHASE_GOAL and context.remaining_seconds <= 45.0:
            if player.role == PlayerRole.STRIKER:
                return goal_distance <= 42.0 and pressure <= 0.66 and shot >= 0.23
            if player.role == PlayerRole.MIDFIELDER:
                return goal_distance <= 38.0 and pressure <= 0.62 and shot >= 0.27
        if archetype == PlayerArchetype.FAR_POST_PIVO:
            return goal_distance <= 39.0 and pressure <= 0.72 and shot >= 0.24
        if player.role == PlayerRole.STRIKER:
            return goal_distance <= 37.0 and pressure <= 0.68 and shot >= 0.25
        if plan in {TacticalPlan.CHASE_GOAL, TacticalPlan.POWER_PLAY} and player.role == PlayerRole.MIDFIELDER:
            return goal_distance <= 32.0 and pressure <= 0.58 and shot >= 0.27
        return False

    def _pass_threshold(self, plan: TacticalPlan) -> float:
        adjustment = {
            TacticalPlan.CONTROL: -(self.strategy.risk_tolerance * 0.10),
            TacticalPlan.CHASE_GOAL: -0.08,
            TacticalPlan.PROTECT_LEAD: 0.06,
            TacticalPlan.POWER_PLAY: -0.10,
        }[plan]
        return clamp(self.strategy.pass_score_threshold + adjustment, 0.25, 0.85)

    def _press_radius(self, plan: TacticalPlan) -> float:
        adjustment = {
            TacticalPlan.CONTROL: 0.0,
            TacticalPlan.CHASE_GOAL: 6.0,
            TacticalPlan.PROTECT_LEAD: -4.0,
            TacticalPlan.POWER_PLAY: 8.0,
        }[plan]
        return clamp(self.strategy.press_radius + adjustment, 6.0, 34.0)

    def _fatigue_effort_multiplier(self, player: PlayerState) -> float:
        return clamp(0.62 + player.stamina * 0.38, 0.45, 1.0)

    def _fatigue_power(self, player: PlayerState, power: float) -> float:
        if player.stamina >= 0.55:
            return power
        return clamp(power * (0.65 + player.stamina * 0.55), 0.18, power)

    def _press_stamina_modifier(self, player: PlayerState, context: TacticalContext) -> float:
        individual = 0.60 + player.stamina * 0.40
        unit_readiness = 0.88 + context.chase_readiness * 0.12
        if context.plan == TacticalPlan.CHASE_GOAL and player.stamina < 0.35:
            individual *= 0.52
        if context.exhausted_outfield_ratio >= 0.75 and player.stamina < 0.45:
            individual *= 0.88
        return clamp(individual * unit_readiness, 0.34, 1.0)

    def _mark_target(self, state: GameState, player: PlayerState, holder: PlayerState) -> PlayerState | None:
        candidates = [
            opponent
            for opponent in opponents(state, player)
            if opponent.id != holder.id and opponent.role in {PlayerRole.STRIKER, PlayerRole.MIDFIELDER}
        ]
        nearest = nearest_player(candidates, player.position)
        return nearest[0] if nearest else None

    def _lane_nudge(self, player: PlayerState) -> float:
        if player.role == PlayerRole.STRIKER:
            return 0.0
        if player.y < FIELD_WIDTH / 2:
            return 5.0
        return -5.0


class TeamController:
    def __init__(self, team: str, player_ids: list[str], strategy: StrategyConfig | None = None) -> None:
        self.team = team
        self.strategy = strategy or StrategyConfig()
        self.agents = {player_id: HeuristicFootballAgent(player_id=player_id, strategy=self.strategy) for player_id in player_ids}

    def decide_all(self, state: GameState) -> list[DecisionResult]:
        return [agent.decide(state) for agent in self.agents.values()]
