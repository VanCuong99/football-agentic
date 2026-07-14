from __future__ import annotations

import random
import time
from dataclasses import dataclass
from queue import Empty, Queue
from threading import Thread

from pydantic import ValidationError

from .agents import TeamController
from .constants import AWAY_TEAM, CENTER_MARK_X, CENTER_MARK_Y, DEFAULT_TICKS, FIELD_LENGTH, FIELD_WIDTH, GOAL_WIDTH, HOME_TEAM, KICKOFF_OPPONENT_DISTANCE, PENALTY_AREA_LENGTH, PLAYER_CONTROL_RADIUS, TICK_SECONDS
from .geometry import clamp, distance, move_toward, opponent_goal_center
from .schema import ActionType, AgentCommand, DecisionResult, GameState, MatchMetrics, MatchReport, PlayerArchetype, PlayerRole, PlayerState, Score, StrategyConfig, Vector2
from .tactics import build_tactical_context, find_player, nearest_player, opponents, pass_lane_score, pressure_score


TARGET_DECISION_LATENCY_SECONDS = 0.50
DECISION_TIMEOUT_SECONDS = 1.00
MIN_DECISION_TIMEOUT_SECONDS = 0.05
MAX_DECISION_TIMEOUT_SECONDS = TICK_SECONDS * 0.85
GOALKEEPER_LOOSE_BALL_CONTROL_RADIUS = 4.0
MOVEMENT_STAMINA_PER_METER = 0.0021
STAMINA_FULL_SPEED_AT = 0.72
STAMINA_MIN_SPEED_MULTIPLIER = 0.42
HOLD_STAMINA_RECOVERY = 0.010
OFF_BALL_HOLD_RECOVERY = 0.010
LOW_ACTIVITY_RECOVERY_METERS = 1.5
LOW_ACTIVITY_RECOVERY_BY_ACTION: dict[ActionType, float] = {
    ActionType.MOVE: 0.002,
    ActionType.SUPPORT: 0.0025,
    ActionType.MARK: 0.002,
    ActionType.PASS: 0.002,
}

MOVEMENT_STAMINA_LOAD: dict[ActionType, float] = {
    ActionType.MOVE: 0.90,
    ActionType.SUPPORT: 0.78,
    ActionType.MARK: 0.82,
    ActionType.DRIBBLE: 1.15,
    ActionType.INTERCEPT: 1.25,
    ActionType.PRESS: 1.35,
}

ACTION_STAMINA_COST: dict[ActionType, float] = {
    ActionType.PASS: 0.006,
    ActionType.SHOOT: 0.018,
    ActionType.CLEAR: 0.016,
    ActionType.TACKLE: 0.030,
}
KICKOFF_DISTANCE_BUFFER = 0.50
PASS_RECEIVE_MIN_LEAD_METERS = 2.0
PASS_RECEIVE_MAX_LEAD_METERS = 7.5
DEAD_BALL_RESTART_MODES = {"goal_kick", "corner", "throw_in"}
DEAD_BALL_OPPONENT_DISTANCE = 5.0


@dataclass
class MatchConfig:
    ticks: int = DEFAULT_TICKS
    seed: int = 7
    home_strategy: StrategyConfig | None = None
    away_strategy: StrategyConfig | None = None
    home_archetypes: dict[str, PlayerArchetype] | None = None
    away_archetypes: dict[str, PlayerArchetype] | None = None
    kickoff_team: str = "random"
    decision_timeout_seconds: float = DECISION_TIMEOUT_SECONDS


@dataclass
class PendingDecision:
    result_queue: Queue[tuple[bool, DecisionResult | BaseException]]
    thread: Thread


class FootballMatch:
    def __init__(self, config: MatchConfig | None = None) -> None:
        self.config = config or MatchConfig()
        if self.config.kickoff_team not in {"random", HOME_TEAM, AWAY_TEAM}:
            raise ValueError("kickoff_team must be one of: random, home, away")
        self.rng = random.Random(self.config.seed)
        self.metrics = MatchMetrics()
        self.hold_ticks: dict[str, int] = {}
        self.last_decisions: list[DecisionResult] = []
        self.last_commands: list[AgentCommand] = []
        self.last_events: list[dict[str, object]] = []
        self.last_resolutions: list[dict[str, object]] = []
        self.last_frame_state: GameState | None = None
        self._decision_workers: dict[str, PendingDecision] = {}
        self._goal_reset_this_tick = False
        self._dead_ball_restart_this_tick = False
        self._duel_protected_owner_id: str | None = None
        self._duel_protected_until_tick = -1
        self.state = self._initial_state()
        self.home = TeamController(HOME_TEAM, [p.id for p in self.state.players if p.team == HOME_TEAM], self.config.home_strategy)
        self.away = TeamController(AWAY_TEAM, [p.id for p in self.state.players if p.team == AWAY_TEAM], self.config.away_strategy)

    def run(self) -> MatchReport:
        for _ in range(self.config.ticks):
            self.step()
        self.metrics.final_stamina = self._team_stamina_summary()
        self.metrics.final_player_stamina = self._player_stamina_summary()
        winner = None
        if self.state.score.home > self.state.score.away:
            winner = HOME_TEAM
        elif self.state.score.away > self.state.score.home:
            winner = AWAY_TEAM
        return MatchReport(
            seed=self.config.seed,
            ticks=self.config.ticks,
            final_score=self.state.score,
            metrics=self.metrics,
            winner=winner,
        )

    def step(self) -> None:
        started = time.perf_counter()
        decisions = self._decide_parallel()
        self.last_decisions = decisions
        self.metrics.wall_tick_latency_ms.append((time.perf_counter() - started) * 1000)
        self.metrics.tick_latency_ms.append(max((result.elapsed_ms for result in decisions), default=0.0))
        commands: list[AgentCommand] = []
        for result in decisions:
            self.metrics.decisions += 1
            self.metrics.latency_ms.append(result.elapsed_ms)
            if not result.valid:
                self.metrics.fallbacks += 1
                if result.fallback_reason and "timeout" in result.fallback_reason:
                    self.metrics.timeout_fallbacks += 1
            try:
                command = AgentCommand.model_validate(result.command.model_dump())
            except ValidationError:
                self.metrics.invalid_commands += 1
                command = self._fallback_command(result.command.player_id, reason="invalid command")
            commands.append(command)
            try:
                player = find_player(self.state, command.player_id)
                team = player.team
                self.metrics.record_action(team, command.action)
                strategy = self.config.home_strategy if team == HOME_TEAM else self.config.away_strategy
                context = build_tactical_context(self.state, team, strategy or StrategyConfig())
                self.metrics.record_plan(team, context.plan)
            except KeyError:
                self.metrics.invalid_commands += 1

        self.last_commands = commands
        self._apply_commands(commands)
        self._sync_ball_to_owner()
        self._assert_state_invariants()
        self.state.tick += 1
        self.state.time_seconds += TICK_SECONDS

    def _decide_parallel(self) -> list[DecisionResult]:
        agents = list(self.home.agents.values()) + list(self.away.agents.values())
        timeout_seconds = self._decision_timeout_seconds()
        pending: list[tuple[str, PendingDecision | None]] = []
        started = time.perf_counter()
        for agent in agents:
            previous = self._decision_workers.get(agent.player_id)
            if previous and previous.thread.is_alive():
                pending.append((agent.player_id, None))
                continue
            if previous:
                self._decision_workers.pop(agent.player_id, None)
            result_queue: Queue[tuple[bool, DecisionResult | BaseException]] = Queue(maxsize=1)
            state_snapshot = self.state.model_copy(deep=True)

            def run_decision(agent=agent, result_queue=result_queue, state_snapshot=state_snapshot) -> None:
                try:
                    result_queue.put_nowait((True, agent.decide(state_snapshot)))
                except BaseException as exc:
                    result_queue.put_nowait((False, exc))

            thread = Thread(target=run_decision, name=f"afc-decision-{agent.player_id}", daemon=True)
            thread.start()
            worker = PendingDecision(result_queue=result_queue, thread=thread)
            self._decision_workers[agent.player_id] = worker
            pending.append((agent.player_id, worker))

        deadline = started + timeout_seconds
        for _, worker in pending:
            if worker is None:
                continue
            remaining = deadline - time.perf_counter()
            if remaining > 0:
                worker.thread.join(remaining)

        decisions: list[DecisionResult] = []
        for player_id, worker in pending:
            if worker is None:
                decisions.append(self._timeout_decision(player_id, timeout_seconds, "decision timeout: previous call still running"))
                continue
            try:
                ok, payload = worker.result_queue.get_nowait()
            except Empty:
                decisions.append(self._timeout_decision(player_id, timeout_seconds, "decision timeout"))
                continue
            self._decision_workers.pop(player_id, None)
            if ok and isinstance(payload, DecisionResult):
                if payload.valid:
                    try:
                        decisions.append(DecisionResult(command=self._command_for_player(payload.command, player_id), elapsed_ms=payload.elapsed_ms))
                    except ValidationError:
                        decisions.append(self._fallback_decision(player_id, payload.elapsed_ms, "invalid decision"))
                else:
                    decisions.append(self._fallback_decision(player_id, payload.elapsed_ms, payload.fallback_reason or "invalid decision"))
            elif ok:
                decisions.append(self._fallback_decision(player_id, timeout_seconds * 1000, "invalid decision result"))
            else:
                decisions.append(self._fallback_decision(player_id, timeout_seconds * 1000, f"decision exception: {type(payload).__name__}"))
        return decisions

    def _decision_timeout_seconds(self) -> float:
        return clamp(self.config.decision_timeout_seconds, MIN_DECISION_TIMEOUT_SECONDS, MAX_DECISION_TIMEOUT_SECONDS)

    def _timeout_decision(self, player_id: str, timeout_seconds: float, reason: str) -> DecisionResult:
        return self._fallback_decision(player_id, timeout_seconds * 1000, reason)

    def _fallback_decision(self, player_id: str, elapsed_ms: float, reason: str) -> DecisionResult:
        return DecisionResult(
            command=self._fallback_command(player_id, reason=reason),
            elapsed_ms=elapsed_ms,
            valid=False,
            fallback_reason=reason,
        )

    def _fallback_command(self, player_id: str, reason: str) -> AgentCommand:
        try:
            player = find_player(self.state, player_id)
        except KeyError:
            return AgentCommand.fallback_hold(player_id, reason=reason)
        if self.state.ball.owner_player_id == player.id:
            if pressure_score(self.state, player) > 0.45:
                return AgentCommand(
                    player_id=player.id,
                    action=ActionType.CLEAR,
                    target_position=opponent_goal_center(player.team),
                    power=0.76,
                    risk=0.22,
                    rationale=reason,
                )
        return AgentCommand.fallback_hold(player_id, reason=reason)

    def _command_for_player(self, command: AgentCommand, player_id: str) -> AgentCommand:
        data = command.model_dump()
        data["player_id"] = player_id
        return AgentCommand.model_validate(data)

    def _initial_state(self) -> GameState:
        kickoff_team = self.config.kickoff_team
        if kickoff_team == "random":
            kickoff_team = HOME_TEAM if self.rng.random() < 0.5 else AWAY_TEAM
        return self._kickoff_state(kickoff_team=kickoff_team, tick=0, time_seconds=0.0, score=Score())

    def _kickoff_state(self, kickoff_team: str, tick: int, time_seconds: float, score: Score, stamina_by_player: dict[str, float] | None = None) -> GameState:
        if kickoff_team not in {HOME_TEAM, AWAY_TEAM}:
            raise ValueError("kickoff_team must be one of: home, away")
        kickoff_player_id = "home-fwd1" if kickoff_team == HOME_TEAM else "away-fwd1"
        home_outside_circle_x = CENTER_MARK_X - KICKOFF_OPPONENT_DISTANCE - KICKOFF_DISTANCE_BUFFER
        away_outside_circle_x = CENTER_MARK_X + KICKOFF_OPPONENT_DISTANCE + KICKOFF_DISTANCE_BUFFER
        home_support_x = CENTER_MARK_X - 4.0
        away_support_x = CENTER_MARK_X + 4.0
        home_players = [
            PlayerState(id="home-gk", team=HOME_TEAM, role=PlayerRole.GOALKEEPER, archetype=PlayerArchetype.SWEEPER_KEEPER, x=7, y=34),
            PlayerState(id="home-def", team=HOME_TEAM, role=PlayerRole.DEFENDER, archetype=PlayerArchetype.FIXO_COVER, x=26, y=34),
            PlayerState(id="home-mid", team=HOME_TEAM, role=PlayerRole.MIDFIELDER, archetype=PlayerArchetype.TEMPO_ALA, x=home_support_x if kickoff_team == HOME_TEAM else 37, y=22),
            PlayerState(id="home-fwd1", team=HOME_TEAM, role=PlayerRole.STRIKER, archetype=PlayerArchetype.INSIDE_CREATOR, x=CENTER_MARK_X if kickoff_team == HOME_TEAM else home_outside_circle_x, y=CENTER_MARK_Y if kickoff_team == HOME_TEAM else 22, has_ball=kickoff_player_id == "home-fwd1"),
            PlayerState(id="home-fwd2", team=HOME_TEAM, role=PlayerRole.STRIKER, archetype=PlayerArchetype.FAR_POST_PIVO, x=home_support_x if kickoff_team == HOME_TEAM else home_outside_circle_x, y=46),
        ]
        away_players = [
            PlayerState(id="away-gk", team=AWAY_TEAM, role=PlayerRole.GOALKEEPER, archetype=PlayerArchetype.SWEEPER_KEEPER, x=98, y=34),
            PlayerState(id="away-def", team=AWAY_TEAM, role=PlayerRole.DEFENDER, archetype=PlayerArchetype.FIXO_COVER, x=79, y=34),
            PlayerState(id="away-mid", team=AWAY_TEAM, role=PlayerRole.MIDFIELDER, archetype=PlayerArchetype.TEMPO_ALA, x=68 if kickoff_team == HOME_TEAM else away_support_x, y=46),
            PlayerState(id="away-fwd1", team=AWAY_TEAM, role=PlayerRole.STRIKER, archetype=PlayerArchetype.INSIDE_CREATOR, x=away_outside_circle_x if kickoff_team == HOME_TEAM else CENTER_MARK_X, y=46 if kickoff_team == HOME_TEAM else CENTER_MARK_Y, has_ball=kickoff_player_id == "away-fwd1"),
            PlayerState(id="away-fwd2", team=AWAY_TEAM, role=PlayerRole.STRIKER, archetype=PlayerArchetype.FAR_POST_PIVO, x=away_outside_circle_x if kickoff_team == HOME_TEAM else away_support_x, y=22),
        ]
        self._apply_archetypes(home_players, self.config.home_archetypes)
        self._apply_archetypes(away_players, self.config.away_archetypes)
        if stamina_by_player:
            for player in home_players + away_players:
                player.stamina = stamina_by_player.get(player.id, player.stamina)
        state = GameState(
            tick=tick,
            time_seconds=time_seconds,
            score=score,
            ball={"x": CENTER_MARK_X, "y": CENTER_MARK_Y, "vx": 0.0, "vy": 0.0, "owner_player_id": kickoff_player_id, "is_free": False},
            players=home_players + away_players,
            play_mode="kickoff",
        )
        self._enforce_kickoff_law(state, kickoff_team)
        return state

    def _apply_archetypes(self, players: list[PlayerState], archetypes: dict[str, PlayerArchetype] | None) -> None:
        if not archetypes:
            return
        for player in players:
            if player.id in archetypes:
                player.archetype = archetypes[player.id]

    def _apply_commands(self, commands: list[AgentCommand]) -> None:
        self._goal_reset_this_tick = False
        self._dead_ball_restart_this_tick = False
        self.last_frame_state = None
        self.last_events = []
        self.last_resolutions = [
            {
                "player_id": command.player_id,
                "intent": ActionType(command.action).value,
                "status": "pending",
                "resolved_action": None,
                "reason": "",
            }
            for command in commands
        ]
        for player in self.state.players:
            player.current_action = None
            player.is_sprinting = False
        if self.state.play_mode == "kickoff":
            kickoff_player_id = self.state.ball.owner_player_id
            self._apply_kickoff_commands(commands)
            for command in commands:
                try:
                    player = find_player(self.state, command.player_id)
                except KeyError:
                    self._set_resolution(command.player_id, "ignored", reason="unknown player ignored during kickoff")
                    continue
                if command.player_id == kickoff_player_id:
                    self._set_resolution(command.player_id, "executed", resolved_action=player.current_action)
                elif command.player_id == self.state.ball.owner_player_id and player.current_action:
                    self._set_resolution(command.player_id, "superseded", resolved_action=player.current_action, reason="received the kickoff before off-ball intent")
                else:
                    self._set_resolution(command.player_id, "ignored", reason="kickoff resolved by the designated taker")
            return
        if self.state.play_mode in DEAD_BALL_RESTART_MODES:
            restart_kind = str(self.state.play_mode)
            restart_player_id = self.state.ball.owner_player_id
            self._apply_dead_ball_restart_commands(commands, restart_kind)
            for command in commands:
                try:
                    player = find_player(self.state, command.player_id)
                except KeyError:
                    self._set_resolution(command.player_id, "ignored", reason=f"unknown player ignored during {restart_kind}")
                    continue
                if command.player_id == restart_player_id:
                    if self._resolution_status(command.player_id) == "pending":
                        self._set_resolution(command.player_id, "executed", resolved_action=player.current_action)
                elif command.player_id == self.state.ball.owner_player_id and player.current_action:
                    self._set_resolution(command.player_id, "superseded", resolved_action=player.current_action, reason=f"received the {restart_kind} before off-ball intent")
                else:
                    self._set_resolution(command.player_id, "ignored", reason=f"{restart_kind} resolved by the designated taker")
            self._finalize_pending_resolutions(f"{restart_kind} restart discarded stale commands")
            return
        by_player = {command.player_id: command for command in commands}
        owner_id = self.state.ball.owner_player_id
        attempted_duels: set[str] = set()
        if owner_id:
            self._resolve_owned_ball_contest(commands, owner_id, attempted_duels, phase="initial")
        if owner_id and owner_id in by_player:
            if self.state.ball.owner_player_id != owner_id:
                self._set_resolution(owner_id, "superseded", resolved_action="dispossessed", reason="lost the opening duel")
            else:
                self._apply_possession_command(by_player[owner_id])
                if self._resolution_status(owner_id) == "pending":
                    self._set_resolution(owner_id, "executed", resolved_action=find_player(self.state, owner_id).current_action)
            if self._goal_reset_this_tick or self._dead_ball_restart_this_tick:
                self._finalize_pending_resolutions("restart discarded stale commands")
                return
        original_owner_id = owner_id
        current_owner_id = self.state.ball.owner_player_id
        for command in commands:
            if command.player_id == original_owner_id:
                continue
            if command.player_id == current_owner_id:
                self._set_resolution(command.player_id, "superseded", resolved_action=find_player(self.state, command.player_id).current_action, reason="became ball owner before off-ball intent")
                continue
            self._apply_off_ball_movement(command)
        current_owner_id = self.state.ball.owner_player_id
        if current_owner_id:
            self._resolve_owned_ball_contest(commands, current_owner_id, attempted_duels, phase="after_movement")
        self._resolve_loose_ball()
        self._finalize_pending_resolutions("intent had no applicable effect")

    def _apply_kickoff_commands(self, commands: list[AgentCommand]) -> None:
        kickoff_player_id = self.state.ball.owner_player_id
        if not kickoff_player_id:
            return
        try:
            kickoff_player = find_player(self.state, kickoff_player_id)
        except KeyError:
            return
        self._enforce_kickoff_law(self.state, kickoff_player.team)
        command = next((candidate for candidate in commands if candidate.player_id == kickoff_player_id), None)
        if command is None or ActionType(command.action) == ActionType.HOLD:
            self.state.play_mode = "live"
            self._complete_kickoff_pass(kickoff_player, self._kickoff_default_pass(kickoff_player, "kickoff hold converted to first pass"))
            return

        action = ActionType(command.action)
        if action == ActionType.PASS:
            safe_command = command
            if command.target_player_id == kickoff_player.id:
                safe_command = self._kickoff_default_pass(kickoff_player, "kickoff cannot self-pass")
            self.state.play_mode = "live"
            self._complete_kickoff_pass(kickoff_player, safe_command)
            return
        if action in {ActionType.SHOOT, ActionType.CLEAR}:
            self.state.play_mode = "live"
            self._apply_possession_command(command)
            return
        if action in {ActionType.DRIBBLE, ActionType.MOVE, ActionType.SUPPORT}:
            self.state.play_mode = "live"
            self._complete_kickoff_pass(kickoff_player, self._kickoff_default_pass(kickoff_player, "kickoff carry converted to first pass"))
            return

        self.state.play_mode = "live"
        self._complete_kickoff_pass(kickoff_player, self._kickoff_default_pass(kickoff_player, "invalid kickoff action converted to first pass"))

    def _apply_dead_ball_restart_commands(self, commands: list[AgentCommand], kind: str) -> None:
        restart_player_id = self.state.ball.owner_player_id
        if not restart_player_id:
            return
        try:
            restart_player = find_player(self.state, restart_player_id)
        except KeyError:
            return
        self._enforce_dead_ball_restart_distance(restart_player.team, restart_player.position)
        command = next((candidate for candidate in commands if candidate.player_id == restart_player_id), None)
        if command is None or ActionType(command.action) == ActionType.HOLD:
            self.state.play_mode = "live"
            self._complete_stationary_pass(kind, restart_player, self._restart_default_pass(restart_player, f"{kind} hold converted to restart pass"))
            return

        action = ActionType(command.action)
        if action == ActionType.PASS:
            safe_command = command
            if command.target_player_id == restart_player.id:
                safe_command = self._restart_default_pass(restart_player, f"{kind} cannot self-pass")
            self.state.play_mode = "live"
            self._complete_stationary_pass(kind, restart_player, safe_command)
            return
        if action in {ActionType.SHOOT, ActionType.CLEAR}:
            self.state.play_mode = "live"
            self.last_events.append(
                {
                    "type": "restart_taken",
                    "kind": kind,
                    "team": restart_player.team,
                    "player": restart_player.id,
                    "action": action.value,
                    "position": restart_player.position.model_dump(),
                }
            )
            self._apply_possession_command(command)
            return
        if action in {ActionType.DRIBBLE, ActionType.MOVE, ActionType.SUPPORT}:
            self.state.play_mode = "live"
            self._complete_stationary_pass(kind, restart_player, self._restart_default_pass(restart_player, f"{kind} carry converted to restart pass"))
            return

        self.state.play_mode = "live"
        self._complete_stationary_pass(kind, restart_player, self._restart_default_pass(restart_player, f"invalid {kind} action converted to restart pass"))

    def _kickoff_default_pass(self, player: PlayerState, reason: str) -> AgentCommand:
        return self._restart_default_pass(player, reason)

    def _restart_default_pass(self, player: PlayerState, reason: str) -> AgentCommand:
        teammates = [candidate for candidate in self.state.players if candidate.team == player.team and candidate.id != player.id]
        target = nearest_player(teammates, player.position)
        if target is None:
            return AgentCommand(player_id=player.id, action=ActionType.CLEAR, target_position=opponent_goal_center(player.team), power=0.45, risk=0.05, rationale=reason)
        return AgentCommand(player_id=player.id, action=ActionType.PASS, target_player_id=target[0].id, power=0.45, risk=0.05, rationale=reason)

    def _complete_kickoff_pass(self, player: PlayerState, command: AgentCommand) -> None:
        self._complete_stationary_pass("kickoff", player, command)

    def _complete_stationary_pass(self, kind: str, player: PlayerState, command: AgentCommand) -> None:
        if ActionType(command.action) != ActionType.PASS or not command.target_player_id:
            self._apply_possession_command(command)
            return
        pass_origin = player.position
        self._mark_player_action(player, command)
        self.metrics.passes_attempted[player.team] += 1
        self._spend_action_stamina(player, ActionType.PASS, command.power)
        self.last_events.append(
            {
                "type": "restart_taken",
                "kind": kind,
                "team": player.team,
                "player": player.id,
                "action": ActionType.PASS.value,
                "position": pass_origin.model_dump(),
            }
        )
        try:
            target = find_player(self.state, command.target_player_id)
        except KeyError:
            self._drop_ball(player.position)
            self._record_pass_event("pass_incomplete", player, None, pass_origin, player.position, reason="unknown restart target", restart_kind=kind)
            return
        if target.team != player.team or target.id == player.id:
            self.metrics.turnovers[player.team] += 1
            self._drop_ball(player.position)
            self._record_pass_event("pass_incomplete", player, target, pass_origin, player.position, reason="illegal restart target", restart_kind=kind)
            return
        self.metrics.passes_completed[player.team] += 1
        self._lead_receiver_for_completed_pass(player, target, command)
        self._set_possession(target.id)
        self._record_pass_event("pass_completed", player, target, pass_origin, target.position, reason=f"{kind} pass", restart_kind=kind)

    def _enforce_kickoff_law(self, state: GameState, kickoff_team: str) -> None:
        center = Vector2(x=CENTER_MARK_X, y=CENTER_MARK_Y)
        kickoff_player_id = state.ball.owner_player_id
        for player in state.players:
            if player.id == kickoff_player_id:
                continue
            if player.team == HOME_TEAM and player.x > CENTER_MARK_X:
                player.x = CENTER_MARK_X
            elif player.team == AWAY_TEAM and player.x < CENTER_MARK_X:
                player.x = CENTER_MARK_X
            if player.team != kickoff_team:
                current_distance = distance(player.position, center)
                if current_distance < KICKOFF_OPPONENT_DISTANCE:
                    if current_distance == 0:
                        direction = -1.0 if player.team == HOME_TEAM else 1.0
                        player.x = CENTER_MARK_X + direction * (KICKOFF_OPPONENT_DISTANCE + 0.01)
                        player.y = CENTER_MARK_Y
                    else:
                        ratio = (KICKOFF_OPPONENT_DISTANCE + 0.01) / current_distance
                        player.x = CENTER_MARK_X + (player.x - CENTER_MARK_X) * ratio
                        player.y = CENTER_MARK_Y + (player.y - CENTER_MARK_Y) * ratio
            player.vx = 0.0
            player.vy = 0.0

    def _enforce_dead_ball_restart_distance(self, restart_team: str, restart_position: Vector2) -> None:
        for player in self.state.players:
            if player.team == restart_team:
                continue
            current_distance = distance(player.position, restart_position)
            if current_distance >= DEAD_BALL_OPPONENT_DISTANCE:
                continue
            if current_distance == 0:
                dx = CENTER_MARK_X - restart_position.x
                dy = CENTER_MARK_Y - restart_position.y
                length = max((dx * dx + dy * dy) ** 0.5, 0.01)
                player.x = clamp(restart_position.x + (dx / length) * (DEAD_BALL_OPPONENT_DISTANCE + 0.01), 1.0, FIELD_LENGTH - 1.0)
                player.y = clamp(restart_position.y + (dy / length) * (DEAD_BALL_OPPONENT_DISTANCE + 0.01), 1.0, FIELD_WIDTH - 1.0)
            else:
                ratio = (DEAD_BALL_OPPONENT_DISTANCE + 0.01) / current_distance
                player.x = clamp(restart_position.x + (player.x - restart_position.x) * ratio, 1.0, FIELD_LENGTH - 1.0)
                player.y = clamp(restart_position.y + (player.y - restart_position.y) * ratio, 1.0, FIELD_WIDTH - 1.0)
            player.vx = 0.0
            player.vy = 0.0

    def _apply_possession_command(self, command: AgentCommand) -> None:
        try:
            player = find_player(self.state, command.player_id)
        except KeyError:
            return
        action = ActionType(command.action)
        valid_actions = {ActionType.PASS, ActionType.SHOOT, ActionType.DRIBBLE, ActionType.CLEAR, ActionType.HOLD, ActionType.MOVE, ActionType.SUPPORT}
        if action not in valid_actions:
            self._apply_invalid_possession_action(player, action)
            return
        self._mark_player_action(player, command)
        if action != ActionType.HOLD:
            self.hold_ticks[player.id] = 0
        if action == ActionType.PASS and command.target_player_id:
            self._attempt_pass(player, command)
        elif action == ActionType.SHOOT:
            self._attempt_shot(player, command)
        elif action == ActionType.DRIBBLE and command.target_position:
            self._move_player(player, command.target_position, meters=8.0 * max(command.power, 0.35), action=action)
            self._handle_carry(player, command)
        elif action == ActionType.CLEAR:
            self._clear_ball(player, command)
        elif action == ActionType.HOLD:
            self._handle_hold(player)
        elif action in {ActionType.MOVE, ActionType.SUPPORT} and command.target_position:
            self._move_player(player, command.target_position, meters=5.0 * max(command.power, 0.25), action=action)
            self._handle_carry(player, command)
        elif action == ActionType.MOVE:
            self._set_possession(player.id)
        else:
            self._handle_hold(player)

    def _apply_off_ball_command(self, command: AgentCommand) -> None:
        self._apply_off_ball_movement(command)
        owner_id = self.state.ball.owner_player_id
        if owner_id:
            self._resolve_owned_ball_contest([command], owner_id, set(), phase="direct")
        self._resolve_loose_ball()

    def _apply_off_ball_movement(self, command: AgentCommand) -> None:
        try:
            player = find_player(self.state, command.player_id)
        except KeyError:
            return
        action = ActionType(command.action)
        self._mark_player_action(player, command)
        if action in {ActionType.MOVE, ActionType.SUPPORT, ActionType.MARK, ActionType.INTERCEPT, ActionType.PRESS} and command.target_position:
            speed = 7.5 if action in {ActionType.PRESS, ActionType.INTERCEPT} else 6.0
            self._move_player(player, command.target_position, meters=speed * max(command.power, 0.35), action=action)
        elif action == ActionType.HOLD:
            recovery = OFF_BALL_HOLD_RECOVERY * (1.35 if player.role == PlayerRole.STRIKER else 1.0)
            self._recover_under_pressure(player, recovery)
        if self._resolution_status(player.id) == "pending":
            if action == ActionType.TACKLE:
                self._set_resolution(player.id, "failed", resolved_action="tackle", reason="outside contest range")
            else:
                self._set_resolution(player.id, "executed", resolved_action=player.current_action)

    def _apply_invalid_possession_action(self, player: PlayerState, action: ActionType) -> None:
        player.current_action = "hold"
        player.is_sprinting = False
        self._set_resolution(player.id, "superseded", resolved_action="hold", reason=f"{action.value} is invalid while in possession")
        self._handle_hold(player)

    def _resolve_owned_ball_contest(self, commands: list[AgentCommand], owner_id: str, attempted: set[str], phase: str) -> None:
        if self.state.ball.owner_player_id != owner_id:
            return
        if phase == "initial" and owner_id == self._duel_protected_owner_id and self.state.tick <= self._duel_protected_until_tick:
            return
        try:
            owner = find_player(self.state, owner_id)
        except KeyError:
            return
        candidates: list[tuple[AgentCommand, PlayerState, float]] = []
        for command in commands:
            if command.player_id in attempted or command.player_id == owner_id:
                continue
            action = ActionType(command.action)
            if action not in {ActionType.TACKLE, ActionType.PRESS, ActionType.INTERCEPT}:
                continue
            try:
                challenger = find_player(self.state, command.player_id)
            except KeyError:
                continue
            if challenger.team == owner.team:
                continue
            separation = distance(challenger.position, owner.position)
            contest_range = 3.0 if action == ActionType.TACKLE else PLAYER_CONTROL_RADIUS
            if separation <= contest_range:
                candidates.append((command, challenger, separation))
                attempted.add(challenger.id)
        if not candidates:
            return

        ranked: list[tuple[float, AgentCommand, PlayerState, float]] = []
        for command, challenger, separation in sorted(candidates, key=lambda item: item[1].id):
            proximity = 1.0 - clamp(separation / 3.0, 0.0, 1.0)
            quality = self._stamina_quality(challenger) * 0.40 + command.power * 0.30 + proximity * 0.20 + self.rng.random() * 0.10
            ranked.append((quality, command, challenger, proximity))
            self.metrics.duels_attempted[challenger.team] += 1
            self._spend_action_stamina(challenger, ActionType.TACKLE, command.power)

        _, best_command, winner, proximity = max(ranked, key=lambda item: (item[0], item[2].id))
        action = ActionType(best_command.action)
        action_adjustment = {ActionType.TACKLE: 0.05, ActionType.PRESS: 0.0, ActionType.INTERCEPT: -0.05}[action]
        success_chance = clamp(
            0.08
            + self._stamina_quality(winner) * 0.18
            + best_command.power * 0.13
            + proximity * 0.10
            - self._stamina_quality(owner) * 0.15
            + action_adjustment * 0.8,
            0.10,
            0.52,
        )
        success = self.rng.random() < success_chance
        for _, command, challenger, _ in ranked:
            if success and challenger.id == winner.id:
                self._set_resolution(challenger.id, "executed", resolved_action="duel_won", reason=f"won {phase} contest")
            else:
                self._set_resolution(challenger.id, "failed", resolved_action=ActionType(command.action).value, reason=f"lost {phase} contest")
        if not success:
            return

        self.metrics.duels_won[winner.team] += 1
        if action in {ActionType.TACKLE, ActionType.PRESS}:
            self.metrics.tackles_won[winner.team] += 1
        self.metrics.turnovers[owner.team] += 1
        contest_position = owner.position
        winner_old_x = winner.x
        owner_old_x = owner.x
        escape_x = clamp(winner.x + (0.9 if winner.team == HOME_TEAM else -0.9), 1.0, FIELD_LENGTH - 1.0)
        owner.x = clamp(owner.x + (-0.6 if winner.team == HOME_TEAM else 0.6), 1.0, FIELD_LENGTH - 1.0)
        winner.x = escape_x
        winner.vx = (winner.x - winner_old_x) / TICK_SECONDS
        owner.vx = (owner.x - owner_old_x) / TICK_SECONDS
        self._set_possession(winner.id)
        self._duel_protected_owner_id = winner.id
        self._duel_protected_until_tick = self.state.tick + 1
        winner.current_action = "duel_won"
        winner.is_sprinting = False
        self.last_events.append(
            {
                "type": "duel_won",
                "team": winner.team,
                "winner": winner.id,
                "dispossessed": owner.id,
                "action": action.value,
                "phase": phase,
                "position": contest_position.model_dump(),
            }
        )

    def _set_resolution(self, player_id: str, status: str, resolved_action: str | None = None, reason: str = "") -> None:
        for resolution in self.last_resolutions:
            if resolution["player_id"] != player_id:
                continue
            resolution["status"] = status
            if resolved_action is not None:
                resolution["resolved_action"] = resolved_action
            if reason:
                resolution["reason"] = reason
            return

    def _resolution_status(self, player_id: str) -> str | None:
        for resolution in self.last_resolutions:
            if resolution["player_id"] == player_id:
                return str(resolution["status"])
        return None

    def _finalize_pending_resolutions(self, reason: str) -> None:
        for resolution in self.last_resolutions:
            if resolution["status"] == "pending":
                resolution["status"] = "ignored"
                resolution["reason"] = reason

    def _handle_hold(self, player: PlayerState) -> None:
        streak = self.hold_ticks.get(player.id, 0) + 1
        self.hold_ticks[player.id] = streak
        pressure = pressure_score(self.state, player)
        turnover_chance = max(0.0, pressure - 0.25) * 0.35 + max(0, streak - 1) * 0.12
        if self.rng.random() < turnover_chance:
            nearest = nearest_player(opponents(self.state, player), player.position)
            turnover_position = player.position
            if nearest and nearest[1] < 5.0:
                self.metrics.turnovers[player.team] += 1
                self._set_possession(nearest[0].id)
                self._record_turnover_event(player, turnover_position, won_by=nearest[0].id, reason="held under pressure")
            else:
                self.metrics.turnovers[player.team] += 1
                self._drop_ball(turnover_position)
                self._record_turnover_event(player, turnover_position, won_by=None, reason="held under pressure")
            self.hold_ticks[player.id] = 0
            return
        self._recover_stamina(player, HOLD_STAMINA_RECOVERY * (1.0 - pressure * 0.55))
        self._set_possession(player.id)

    def _handle_carry(self, player: PlayerState, command: AgentCommand) -> None:
        pressure = pressure_score(self.state, player)
        stamina_quality = self._stamina_quality(player)
        turnover_chance = max(0.0, pressure - 0.30) * 0.26 + command.risk * 0.06
        if command.action == ActionType.DRIBBLE:
            turnover_chance += max(0.0, command.power - 0.65) * 0.08
        turnover_chance += (1.0 - stamina_quality) * 0.14
        if self.rng.random() < turnover_chance:
            nearest = nearest_player(opponents(self.state, player), player.position)
            self.metrics.turnovers[player.team] += 1
            turnover_position = player.position
            if nearest and nearest[1] <= 4.0:
                self._set_possession(nearest[0].id)
                self._record_turnover_event(player, turnover_position, won_by=nearest[0].id, reason="carry under pressure")
            else:
                self._drop_ball(turnover_position)
                self._record_turnover_event(player, turnover_position, won_by=None, reason="carry under pressure")
            return
        self._set_possession(player.id)

    def _attempt_pass(self, player: PlayerState, command: AgentCommand) -> None:
        pass_origin = player.position
        self.metrics.passes_attempted[player.team] += 1
        stamina_quality = self._stamina_quality(player)
        self._spend_action_stamina(player, ActionType.PASS, command.power)
        self._recover_low_activity(player, ActionType.PASS, moved_meters=0.0)
        try:
            target = find_player(self.state, command.target_player_id or "")
        except KeyError:
            self._drop_ball(pass_origin)
            self._record_pass_event("pass_incomplete", player, None, pass_origin, pass_origin, reason="unknown target")
            return
        if target.team != player.team:
            self.metrics.turnovers[player.team] += 1
            self._set_possession(target.id)
            self._record_pass_event("pass_intercepted", player, target, pass_origin, target.position, reason="targeted opponent")
            return
        lane = pass_lane_score(self.state, player.position, target.position, player.team)
        pressure = pressure_score(self.state, player)
        success_chance = 0.53 + lane * 0.32 + command.power * 0.12 - (1.0 - stamina_quality) * 0.10 - pressure * 0.18
        if self.rng.random() < success_chance:
            self.metrics.passes_completed[player.team] += 1
            self._lead_receiver_for_completed_pass(player, target, command)
            self._set_possession(target.id)
            self._record_pass_event("pass_completed", player, target, pass_origin, target.position, reason="completed from open lane")
        else:
            self.metrics.turnovers[player.team] += 1
            interceptors = opponents(self.state, player)
            nearest = nearest_player(interceptors, target.position)
            if nearest and self.rng.random() < 0.65:
                self._set_possession(nearest[0].id)
                self._record_pass_event("pass_intercepted", player, nearest[0], pass_origin, nearest[0].position, reason=f"intended for {target.id}")
            else:
                self._drop_ball(target.position)
                self._record_pass_event("pass_incomplete", player, target, pass_origin, target.position, reason="pass ran loose")

    def _lead_receiver_for_completed_pass(self, passer: PlayerState, target: PlayerState, command: AgentCommand) -> None:
        if target.role == PlayerRole.GOALKEEPER:
            target.current_action = "receive"
            target.is_sprinting = False
            return
        pass_distance = distance(passer.position, target.position)
        forward_progress = (target.x - passer.x) * (1.0 if passer.team == HOME_TEAM else -1.0)
        if forward_progress < -4.0 and pass_distance > 10.0:
            return
        target_pressure = pressure_score(self.state, target)
        lead = clamp(PASS_RECEIVE_MIN_LEAD_METERS + command.power * 5.0, PASS_RECEIVE_MIN_LEAD_METERS, PASS_RECEIVE_MAX_LEAD_METERS)
        if forward_progress < 2.0:
            lead *= 0.55
        if target_pressure > 0.55:
            lead *= 0.55
        receive_y = target.y
        if pass_distance > 12.0:
            receive_y += clamp((target.y - passer.y) * 0.18, -3.0, 3.0)
        receive_target = Vector2(
            x=clamp(target.x + (lead if target.team == HOME_TEAM else -lead), 1.0, FIELD_LENGTH - 1.0),
            y=clamp(receive_y, 4.0, FIELD_WIDTH - 4.0),
        )
        target.current_action = "receive"
        target.is_sprinting = lead >= 5.0
        self._move_player(target, receive_target, meters=lead, action=ActionType.SUPPORT)

    def _shot_target(self, attacking_team: str, requested_target: Vector2 | None) -> Vector2:
        goal_x = FIELD_LENGTH if attacking_team == HOME_TEAM else 0.0
        requested_y = requested_target.y if requested_target else CENTER_MARK_Y
        half_goal = GOAL_WIDTH / 2
        return Vector2(x=goal_x, y=clamp(requested_y, CENTER_MARK_Y - half_goal, CENTER_MARK_Y + half_goal))

    def _shot_miss_target(self, attacking_team: str, shot_origin: Vector2, requested_target: Vector2 | None) -> Vector2:
        goal_x = FIELD_LENGTH if attacking_team == HOME_TEAM else 0.0
        half_goal = GOAL_WIDTH / 2
        lower_post_y = CENTER_MARK_Y - half_goal
        upper_post_y = CENTER_MARK_Y + half_goal
        post_margin = 1.4
        if requested_target and requested_target.y < lower_post_y:
            miss_y = requested_target.y
        elif requested_target and requested_target.y > upper_post_y:
            miss_y = requested_target.y
        else:
            side = -1.0 if shot_origin.y <= CENTER_MARK_Y else 1.0
            miss_y = CENTER_MARK_Y + side * (half_goal + post_margin)
        return Vector2(x=goal_x, y=clamp(miss_y, 0.5, FIELD_WIDTH - 0.5))

    def _attempt_shot(self, player: PlayerState, command: AgentCommand) -> None:
        self.metrics.shots[player.team] += 1
        stamina_quality = self._stamina_quality(player)
        self._spend_action_stamina(player, ActionType.SHOOT, command.power)
        goal = self._shot_target(player.team, command.target_position)
        defending_team = AWAY_TEAM if player.team == HOME_TEAM else HOME_TEAM
        goalkeeper = next(p for p in self.state.players if p.team == defending_team and p.role == PlayerRole.GOALKEEPER)
        shot_distance = distance(player.position, goal)
        lane = pass_lane_score(self.state, player.position, goal, player.team)
        pressure = pressure_score(self.state, player)
        distance_component = max(0.0, 1.0 - shot_distance / 45.0)
        keeper_position_quality = 1.0 - clamp(distance(goalkeeper.position, goal) / 30.0, 0.0, 1.0)
        success_chance = clamp(
            0.05
            + distance_component * 0.38
            + lane * 0.18
            + command.power * 0.08
            + (1.0 - keeper_position_quality) * 0.24
            - (1.0 - stamina_quality) * 0.12
            - pressure * 0.18,
            0.03,
            0.72,
        )
        if self.rng.random() < success_chance:
            shot_origin = player.position
            self._award_goal(player.team, scorer_id=player.id, shot_origin=shot_origin, goal_target=goal)
        else:
            on_target_chance = clamp(
                0.42 + distance_component * 0.28 + stamina_quality * 0.12 + command.power * 0.10 + lane * 0.08 - pressure * 0.16,
                0.28,
                0.86,
            )
            save_share = clamp(0.38 + keeper_position_quality * 0.45, 0.30, 0.82)
            outcome_roll = self.rng.random()
            if outcome_roll < on_target_chance * save_share:
                self._set_possession(goalkeeper.id)
                goalkeeper.current_action = "save"
                goalkeeper.is_sprinting = False
                self.last_events.append(
                    {
                        "type": "save",
                        "team": defending_team,
                        "goalkeeper": goalkeeper.id,
                        "shot_by": player.id,
                        "shot_origin": player.position.model_dump(),
                        "shot_target": goal.model_dump(),
                        "save_position": goalkeeper.position.model_dump(),
                    }
                )
            elif outcome_roll >= on_target_chance:
                shot_origin = player.position
                miss_target = self._shot_miss_target(player.team, shot_origin, command.target_position)
                self.last_events.append(
                    {
                        "type": "shot_wide",
                        "team": player.team,
                        "shot_by": player.id,
                        "shot_origin": shot_origin.model_dump(),
                        "shot_target": miss_target.model_dump(),
                        "goal_target": goal.model_dump(),
                    }
                )
                self._restart_dead_ball("goal_kick", defending_team, miss_target, caused_by=player.id)
            else:
                rebound = move_toward(goal, player.position, 8.0)
                self._drop_ball(rebound)
                self.last_events.append(
                    {
                        "type": "shot_rebound",
                        "team": player.team,
                        "shot_by": player.id,
                        "shot_origin": player.position.model_dump(),
                        "shot_target": goal.model_dump(),
                        "rebound_position": rebound.model_dump(),
                    }
                )

    def _award_goal(self, scoring_team: str, scorer_id: str, shot_origin: Vector2, goal_target: Vector2, own_goal_by: str | None = None) -> None:
        if scoring_team == HOME_TEAM:
            self.state.score.home += 1
        else:
            self.state.score.away += 1
        self.metrics.goals[scoring_team] += 1
        if self._resolution_status(scorer_id) == "pending":
            resolved_action = None
            try:
                resolved_action = find_player(self.state, scorer_id).current_action
            except KeyError:
                resolved_action = ActionType.CLEAR.value if own_goal_by else ActionType.SHOOT.value
            self._set_resolution(scorer_id, "executed", resolved_action=resolved_action or ActionType.SHOOT.value)
        self.last_frame_state = self._goal_frame_state(goal_target)
        self._reset_after_goal(scoring_team=scoring_team)
        event = {
            "type": "goal",
            "team": scoring_team,
            "scorer": scorer_id,
            "shot_origin": shot_origin.model_dump(),
            "goal_target": goal_target.model_dump(),
            "restart_team": self.state.ball.owner_player_id.split("-", 1)[0] if self.state.ball.owner_player_id else None,
            "score": self.state.score.model_dump(),
        }
        if own_goal_by:
            event["own_goal_by"] = own_goal_by
        self.last_events.append(event)

    def _goal_frame_state(self, goal_target: Vector2) -> GameState:
        frame_state = self.state.model_copy(deep=True)
        frame_state.play_mode = "goal"
        frame_state.ball.x = goal_target.x
        frame_state.ball.y = goal_target.y
        frame_state.ball.vx = 0.0
        frame_state.ball.vy = 0.0
        frame_state.ball.owner_player_id = None
        frame_state.ball.is_free = True
        for player in frame_state.players:
            player.has_ball = False
        return frame_state

    def _clear_ball(self, player: PlayerState, command: AgentCommand) -> None:
        stamina_quality = self._stamina_quality(player)
        self._spend_action_stamina(player, ActionType.CLEAR, command.power)
        target = command.target_position or opponent_goal_center(player.team)
        clear_origin = player.position
        clear_target = move_toward(player.position, target, (28.0 + command.power * 18.0) * stamina_quality)
        if self._is_boundary_position(clear_target):
            self._record_clearance_event(player, clear_origin, clear_target, outcome="out")
            self._restart_from_boundary(player.team, clear_target, caused_by=player.id, origin=clear_origin)
            return
        nearest_any = nearest_player(self.state.players, clear_target)
        if nearest_any and nearest_any[1] > 9.0:
            clear_target = move_toward(clear_target, nearest_any[0].position, nearest_any[1] - 9.0)
        nearest = nearest_player([p for p in self.state.players if p.team == player.team and p.id != player.id], clear_target)
        if nearest and self.rng.random() < 0.28:
            self._set_possession(nearest[0].id)
            self._record_clearance_event(player, clear_origin, nearest[0].position, outcome="retained", receiver=nearest[0].id)
        else:
            self._drop_ball(clear_target)
            self._record_clearance_event(player, clear_origin, clear_target, outcome="loose")

    def _record_pass_event(
        self,
        event_type: str,
        passer: PlayerState,
        target: PlayerState | None,
        origin: Vector2,
        destination: Vector2,
        *,
        reason: str,
        restart_kind: str | None = None,
    ) -> None:
        event: dict[str, object] = {
            "type": event_type,
            "team": passer.team,
            "passer": passer.id,
            "origin": origin.model_dump(),
            "destination": destination.model_dump(),
            "reason": reason,
        }
        if target is not None:
            key = "receiver" if event_type == "pass_completed" else "target"
            if event_type == "pass_intercepted":
                key = "interceptor"
            event[key] = target.id
            event["target_team"] = target.team
        if restart_kind:
            event["restart_kind"] = restart_kind
        self.last_events.append(event)

    def _record_turnover_event(self, player: PlayerState, position: Vector2, *, won_by: str | None, reason: str) -> None:
        event: dict[str, object] = {
            "type": "turnover",
            "team": player.team,
            "lost_by": player.id,
            "position": position.model_dump(),
            "reason": reason,
        }
        if won_by:
            event["won_by"] = won_by
        self.last_events.append(event)

    def _record_clearance_event(self, player: PlayerState, origin: Vector2, destination: Vector2, *, outcome: str, receiver: str | None = None) -> None:
        event: dict[str, object] = {
            "type": "clearance",
            "team": player.team,
            "player": player.id,
            "origin": origin.model_dump(),
            "destination": destination.model_dump(),
            "outcome": outcome,
        }
        if receiver:
            event["receiver"] = receiver
        self.last_events.append(event)

    def _resolve_loose_ball(self) -> None:
        if self.state.ball.owner_player_id:
            return
        eligible: list[tuple[float, PlayerState]] = []
        for player in sorted(self.state.players, key=lambda candidate: candidate.id):
            player_distance = distance(player.position, self.state.ball.position)
            radius = self._loose_ball_control_radius(player)
            if player_distance > radius:
                continue
            normalized_distance = player_distance / max(radius, 0.01)
            contest_score = normalized_distance - player.stamina * 0.16 + self.rng.random() * 0.05
            eligible.append((contest_score, player))
        if not eligible:
            return
        _, player = min(eligible, key=lambda item: (item[0], item[1].id))
        claim_position = self.state.ball.position
        self._set_possession(player.id)
        player.current_action = "claim"
        player.is_sprinting = False
        self._set_resolution(player.id, "executed", resolved_action="claim", reason="won loose-ball race")
        self.last_events.append(
            {
                "type": "loose_claim",
                "team": player.team,
                "player": player.id,
                "role": player.role.value,
                "position": claim_position.model_dump(),
                "contested": len(eligible) > 1,
            }
        )

    def _loose_ball_control_radius(self, player: PlayerState) -> float:
        if player.role == PlayerRole.GOALKEEPER and self._is_in_own_penalty_area(player, self.state.ball.position):
            return GOALKEEPER_LOOSE_BALL_CONTROL_RADIUS
        return PLAYER_CONTROL_RADIUS

    def _is_in_own_penalty_area(self, player: PlayerState, position: Vector2) -> bool:
        if player.team == HOME_TEAM:
            return position.x <= PENALTY_AREA_LENGTH
        return position.x >= FIELD_LENGTH - PENALTY_AREA_LENGTH

    def _is_boundary_position(self, position: Vector2) -> bool:
        margin = 0.01
        return position.x <= margin or position.x >= FIELD_LENGTH - margin or position.y <= margin or position.y >= FIELD_WIDTH - margin

    def _restart_from_boundary(self, last_touch_team: str, position: Vector2, caused_by: str, origin: Vector2 | None = None) -> None:
        if position.x <= 0.01 or position.x >= FIELD_LENGTH - 0.01:
            if self._is_goal_mouth_y(position.y):
                scoring_team = AWAY_TEAM if position.x <= 0.01 else HOME_TEAM
                own_goal_by = caused_by if last_touch_team != scoring_team else None
                self._award_goal(
                    scoring_team,
                    scorer_id=caused_by,
                    shot_origin=origin or position,
                    goal_target=Vector2(x=0.0 if scoring_team == AWAY_TEAM else FIELD_LENGTH, y=position.y),
                    own_goal_by=own_goal_by,
                )
                return
            defending_team = HOME_TEAM if position.x <= 0.01 else AWAY_TEAM
            if last_touch_team == defending_team:
                restart_team = AWAY_TEAM if defending_team == HOME_TEAM else HOME_TEAM
                self._restart_dead_ball("corner", restart_team, position, caused_by=caused_by)
            else:
                self._restart_dead_ball("goal_kick", defending_team, position, caused_by=caused_by)
            return
        restart_team = AWAY_TEAM if last_touch_team == HOME_TEAM else HOME_TEAM
        self._restart_dead_ball("throw_in", restart_team, position, caused_by=caused_by)

    def _is_goal_mouth_y(self, y: float) -> bool:
        half_goal = GOAL_WIDTH / 2
        return CENTER_MARK_Y - half_goal <= y <= CENTER_MARK_Y + half_goal

    def _restart_dead_ball(self, kind: str, team: str, boundary_position: Vector2, caused_by: str) -> None:
        if kind == "goal_kick":
            player = next(candidate for candidate in self.state.players if candidate.team == team and candidate.role == PlayerRole.GOALKEEPER)
            restart_position = Vector2(x=6.0 if team == HOME_TEAM else FIELD_LENGTH - 6.0, y=CENTER_MARK_Y)
        else:
            candidates = [candidate for candidate in self.state.players if candidate.team == team and candidate.role != PlayerRole.GOALKEEPER]
            player = min(candidates, key=lambda candidate: (distance(candidate.position, boundary_position), candidate.id))
            if kind == "corner":
                restart_position = Vector2(
                    x=1.0 if boundary_position.x <= FIELD_LENGTH / 2 else FIELD_LENGTH - 1.0,
                    y=1.0 if boundary_position.y <= FIELD_WIDTH / 2 else FIELD_WIDTH - 1.0,
                )
            else:
                restart_position = Vector2(x=clamp(boundary_position.x, 4.0, FIELD_LENGTH - 4.0), y=1.0 if boundary_position.y <= FIELD_WIDTH / 2 else FIELD_WIDTH - 1.0)
        player.x = restart_position.x
        player.y = restart_position.y
        player.vx = 0.0
        player.vy = 0.0
        player.current_action = "restart"
        player.is_sprinting = False
        self._set_possession(player.id)
        self.state.play_mode = kind
        self._enforce_dead_ball_restart_distance(team, restart_position)
        self._set_resolution(player.id, "superseded", resolved_action="restart", reason=f"{kind} restart replaced stale intent")
        self._dead_ball_restart_this_tick = True
        self.last_events.append(
            {
                "type": "restart",
                "kind": kind,
                "team": team,
                "player": player.id,
                "caused_by": caused_by,
                "boundary_position": boundary_position.model_dump(),
                "restart_position": restart_position.model_dump(),
            }
        )

    def _move_player(self, player: PlayerState, target: Vector2, meters: float, action: ActionType) -> float:
        old = player.position
        speed_multiplier = self._stamina_speed_multiplier(player)
        requested_meters = max(0.0, meters)
        new = move_toward(old, target, requested_meters * speed_multiplier)
        moved_meters = distance(old, new)
        player.x = new.x
        player.y = new.y
        player.vx = (new.x - old.x) / TICK_SECONDS
        player.vy = (new.y - old.y) / TICK_SECONDS
        load = MOVEMENT_STAMINA_LOAD.get(action, 1.0)
        effort_meters = max(moved_meters, requested_meters * 0.25 if moved_meters > 0.0 else 0.0)
        self._spend_stamina(player, effort_meters * MOVEMENT_STAMINA_PER_METER * load)
        self._recover_low_activity(player, action, moved_meters)
        return moved_meters

    def _stamina_speed_multiplier(self, player: PlayerState) -> float:
        if player.stamina >= STAMINA_FULL_SPEED_AT:
            return 1.0
        return clamp(
            STAMINA_MIN_SPEED_MULTIPLIER + (player.stamina / STAMINA_FULL_SPEED_AT) * (1.0 - STAMINA_MIN_SPEED_MULTIPLIER),
            STAMINA_MIN_SPEED_MULTIPLIER,
            1.0,
        )

    def _stamina_quality(self, player: PlayerState) -> float:
        return clamp(0.35 + player.stamina * 0.65, 0.35, 1.0)

    def _spend_action_stamina(self, player: PlayerState, action: ActionType, power: float) -> None:
        base_cost = ACTION_STAMINA_COST.get(action, 0.0)
        self._spend_stamina(player, base_cost * (0.70 + power * 0.60))

    def _spend_stamina(self, player: PlayerState, cost: float) -> None:
        player.stamina = clamp(player.stamina - max(0.0, cost), 0.0, 1.0)

    def _mark_player_action(self, player: PlayerState, command: AgentCommand) -> None:
        player.current_action = ActionType(command.action).value
        player.is_sprinting = command.power >= 0.62 or ActionType(command.action) in {ActionType.PRESS, ActionType.INTERCEPT, ActionType.TACKLE}

    def _recover_stamina(self, player: PlayerState, amount: float) -> None:
        recovery_factor = clamp(0.45 + (1.0 - player.stamina) * 0.75, 0.45, 1.20)
        player.stamina = clamp(player.stamina + max(0.0, amount) * recovery_factor, 0.0, 1.0)

    def _recover_under_pressure(self, player: PlayerState, amount: float) -> None:
        pressure = pressure_score(self.state, player)
        self._recover_stamina(player, amount * (1.0 - pressure * 0.60))

    def _recover_low_activity(self, player: PlayerState, action: ActionType, moved_meters: float) -> None:
        base_recovery = LOW_ACTIVITY_RECOVERY_BY_ACTION.get(action)
        if base_recovery is None or moved_meters >= LOW_ACTIVITY_RECOVERY_METERS:
            return
        low_activity_ratio = 1.0 - (moved_meters / LOW_ACTIVITY_RECOVERY_METERS)
        self._recover_under_pressure(player, base_recovery * low_activity_ratio)

    def _set_possession(self, player_id: str) -> None:
        for player in self.state.players:
            player.has_ball = player.id == player_id
        self.state.ball.owner_player_id = player_id
        self.state.ball.is_free = False
        self.hold_ticks.setdefault(player_id, 0)
        self._sync_ball_to_owner()

    def _drop_ball(self, position: Vector2) -> None:
        for player in self.state.players:
            player.has_ball = False
        self.state.ball.owner_player_id = None
        self.state.ball.x = max(0.0, min(FIELD_LENGTH, position.x))
        self.state.ball.y = max(0.0, min(FIELD_WIDTH, position.y))
        self.state.ball.vx = 0.0
        self.state.ball.vy = 0.0
        self.state.ball.is_free = True

    def _sync_ball_to_owner(self) -> None:
        if not self.state.ball.owner_player_id:
            return
        owner = find_player(self.state, self.state.ball.owner_player_id)
        self.state.ball.x = owner.x
        self.state.ball.y = owner.y
        self.state.ball.vx = owner.vx
        self.state.ball.vy = owner.vy

    def _assert_state_invariants(self) -> None:
        owner_id = self.state.ball.owner_player_id
        holders = [player.id for player in self.state.players if player.has_ball]
        if owner_id is None:
            if holders or self.state.ball.is_free is not True:
                raise RuntimeError("ownerless ball must be free and no player may have possession")
            return
        if holders != [owner_id] or self.state.ball.is_free is not False:
            raise RuntimeError("owned ball must match exactly one has_ball player and cannot be free")

    def _reset_after_goal(self, scoring_team: str) -> None:
        conceding_team = AWAY_TEAM if scoring_team == HOME_TEAM else HOME_TEAM
        current_tick = self.state.tick
        current_time = self.state.time_seconds
        current_score = self.state.score.model_copy()
        stamina_by_player = {player.id: player.stamina for player in self.state.players}
        self.state = self._kickoff_state(
            kickoff_team=conceding_team,
            tick=current_tick,
            time_seconds=current_time,
            score=current_score,
            stamina_by_player=stamina_by_player,
        )
        self.hold_ticks.clear()
        self._duel_protected_owner_id = None
        self._duel_protected_until_tick = -1
        if self.state.ball.owner_player_id:
            self.hold_ticks[self.state.ball.owner_player_id] = 0
        self._goal_reset_this_tick = True

    def _team_stamina_summary(self) -> dict[str, dict[str, float]]:
        summary: dict[str, dict[str, float]] = {}
        for team in (HOME_TEAM, AWAY_TEAM):
            values = [player.stamina for player in self.state.players if player.team == team]
            if not values:
                summary[team] = {"avg": 0.0, "min": 0.0}
                continue
            summary[team] = {
                "avg": round(sum(values) / len(values), 3),
                "min": round(min(values), 3),
            }
        return summary

    def _player_stamina_summary(self) -> dict[str, float]:
        return {player.id: round(player.stamina, 3) for player in sorted(self.state.players, key=lambda item: item.id)}


def simulate(
    ticks: int = DEFAULT_TICKS,
    seed: int = 7,
    home_strategy: StrategyConfig | None = None,
    away_strategy: StrategyConfig | None = None,
    home_archetypes: dict[str, PlayerArchetype] | None = None,
    away_archetypes: dict[str, PlayerArchetype] | None = None,
    kickoff_team: str = "random",
) -> MatchReport:
    return FootballMatch(
        MatchConfig(
            ticks=ticks,
            seed=seed,
            home_strategy=home_strategy,
            away_strategy=away_strategy,
            home_archetypes=home_archetypes,
            away_archetypes=away_archetypes,
            kickoff_team=kickoff_team,
        )
    ).run()
