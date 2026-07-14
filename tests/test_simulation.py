import time

from agentic_football.constants import AWAY_TEAM, CENTER_MARK_X, CENTER_MARK_Y, GOAL_WIDTH, HOME_TEAM, KICKOFF_OPPONENT_DISTANCE
from agentic_football.schema import ActionType, AgentCommand, DecisionResult, GameState, Vector2
from agentic_football.optimizer import optimize
from agentic_football.tactics import find_player
from agentic_football.simulator import FootballMatch, MatchConfig, simulate


class SlowAgent:
    def __init__(self, player_id: str, sleep_seconds: float = 0.35) -> None:
        self.player_id = player_id
        self.sleep_seconds = sleep_seconds

    def decide(self, state: GameState) -> DecisionResult:
        time.sleep(self.sleep_seconds)
        return DecisionResult(command=AgentCommand.fallback_hold(self.player_id, reason="slow done"), elapsed_ms=self.sleep_seconds * 1000)


class WrongPlayerAgent:
    def __init__(self, player_id: str, wrong_player_id: str) -> None:
        self.player_id = player_id
        self.wrong_player_id = wrong_player_id

    def decide(self, state: GameState) -> DecisionResult:
        return DecisionResult(command=AgentCommand.fallback_hold(self.wrong_player_id, reason="wrong player"), elapsed_ms=0.0)


class InvalidHoldAgent:
    def __init__(self, player_id: str) -> None:
        self.player_id = player_id

    def decide(self, state: GameState) -> DecisionResult:
        return DecisionResult(
            command=AgentCommand.fallback_hold(self.player_id, reason="adapter exception"),
            elapsed_ms=1.0,
            valid=False,
            fallback_reason="adapter exception",
        )


class HoldAgent:
    def __init__(self, player_id: str) -> None:
        self.player_id = player_id

    def decide(self, state: GameState) -> DecisionResult:
        return DecisionResult(command=AgentCommand.fallback_hold(self.player_id, reason="hold"), elapsed_ms=0.0)


class MutatingAgent:
    def __init__(self, player_id: str) -> None:
        self.player_id = player_id

    def decide(self, state: GameState) -> DecisionResult:
        state.play_mode = "live"
        state.ball.owner_player_id = self.player_id
        for player in state.players:
            if player.id == self.player_id:
                player.x = CENTER_MARK_X
                player.y = CENTER_MARK_Y
                player.has_ball = True
        return DecisionResult(command=AgentCommand.fallback_hold(self.player_id, reason="mutated snapshot"), elapsed_ms=0.0)


def test_simulation_runs_all_agents_each_tick() -> None:
    report = simulate(ticks=12, seed=11)
    summary = report.summary()
    assert summary["decisions"] == 12 * 10
    assert summary["invalid_commands"] == 0
    assert summary["timeout_fallbacks"] == 0
    assert summary["p95_latency_ms"] < 20
    assert summary["p95_tick_latency_ms"] < 50
    assert summary["p95_wall_tick_latency_ms"] < 200
    canonical_actions = {action.value for action in ActionType}
    for counts in summary["action_counts"].values():
        assert set(counts).issubset(canonical_actions)


def test_match_exposes_last_commands_for_replay() -> None:
    match = FootballMatch(MatchConfig(kickoff_team="home"))
    assert match.last_commands == []
    assert match.last_decisions == []

    match.step()

    assert len(match.last_commands) == 10
    assert len(match.last_decisions) == 10
    assert {command.player_id for command in match.last_commands} == {player.id for player in match.state.players}


def test_match_uses_official_five_player_roster() -> None:
    match = FootballMatch(MatchConfig(kickoff_team="home"))

    assert [player.id for player in match.state.players if player.team == "home"] == [
        "home-gk",
        "home-def",
        "home-mid",
        "home-fwd1",
        "home-fwd2",
    ]
    assert find_player(match.state, "home-fwd1").archetype == "inside_creator"
    assert find_player(match.state, "home-fwd2").archetype == "far_post_pivo"


def test_optimizer_returns_ranked_presets() -> None:
    results = optimize(trials=2, ticks=12, seed=3)
    assert len(results) >= 3
    assert results[0].score >= results[-1].score


def test_goal_reset_preserves_match_clock() -> None:
    match = FootballMatch()
    match.state.tick = 21
    match.state.time_seconds = 42.0
    match._reset_after_goal(scoring_team="home")
    assert match.state.tick == 21
    assert match.state.time_seconds == 42.0
    assert match.state.score.home == 0


def assert_kickoff_restart_shape(match: FootballMatch, kickoff_team: str) -> None:
    center = Vector2(x=CENTER_MARK_X, y=CENTER_MARK_Y)
    kickoff_player_id = "home-fwd1" if kickoff_team == HOME_TEAM else "away-fwd1"
    assert match.state.play_mode == "kickoff"
    assert match.state.ball.owner_player_id == kickoff_player_id
    assert match.state.ball.x == CENTER_MARK_X
    assert match.state.ball.y == CENTER_MARK_Y
    assert match.state.ball.vx == 0.0
    assert match.state.ball.vy == 0.0

    for player in match.state.players:
        if player.id == kickoff_player_id:
            assert player.x == CENTER_MARK_X
            assert player.y == CENTER_MARK_Y
            assert player.has_ball is True
            continue

        assert player.has_ball is False
        if player.team == HOME_TEAM:
            assert player.x <= CENTER_MARK_X
        else:
            assert player.x >= CENTER_MARK_X

        if player.team != kickoff_team:
            assert ((player.x - center.x) ** 2 + (player.y - center.y) ** 2) ** 0.5 >= KICKOFF_OPPONENT_DISTANCE


def test_initial_kickoff_starts_from_center_mark_with_legal_shape() -> None:
    home_match = FootballMatch(MatchConfig(kickoff_team=HOME_TEAM))
    away_match = FootballMatch(MatchConfig(kickoff_team=AWAY_TEAM))

    assert_kickoff_restart_shape(home_match, HOME_TEAM)
    assert_kickoff_restart_shape(away_match, AWAY_TEAM)


def test_goal_restart_uses_conceding_team_kickoff_from_center_mark() -> None:
    cases = [(HOME_TEAM, AWAY_TEAM), (AWAY_TEAM, HOME_TEAM)]
    for scoring_team, expected_kickoff_team in cases:
        match = FootballMatch(MatchConfig(kickoff_team=HOME_TEAM))
        find_player(match.state, "home-fwd1").stamina = 0.42
        find_player(match.state, "away-fwd1").stamina = 0.37
        match.state.score.home = 2
        match.state.score.away = 1
        match.metrics.goals[HOME_TEAM] = 99
        match.metrics.goals[AWAY_TEAM] = 99

        match._reset_after_goal(scoring_team=scoring_team)

        assert match.state.score.home == 2
        assert match.state.score.away == 1
        assert find_player(match.state, "home-fwd1").stamina == 0.42
        assert find_player(match.state, "away-fwd1").stamina == 0.37
        assert_kickoff_restart_shape(match, expected_kickoff_team)


def test_goal_restart_discards_stale_off_ball_commands_from_scoring_tick(monkeypatch) -> None:
    match = FootballMatch(MatchConfig(kickoff_team=HOME_TEAM))
    monkeypatch.setattr(match.rng, "random", lambda: 0.0)
    shooter = find_player(match.state, "home-fwd1")
    shooter.x = 95.0
    shooter.y = CENTER_MARK_Y
    match._set_possession(shooter.id)

    match._apply_commands(
        [
            AgentCommand(player_id="home-fwd1", action=ActionType.SHOOT, target_position=Vector2(x=105.0, y=CENTER_MARK_Y), power=1.0, risk=0.2),
            AgentCommand(player_id="away-def", action=ActionType.MOVE, target_position=Vector2(x=100.0, y=10.0), power=1.0, risk=0.0),
            AgentCommand(player_id="home-mid", action=ActionType.MOVE, target_position=Vector2(x=5.0, y=10.0), power=1.0, risk=0.0),
        ]
    )

    assert match.state.score.home == 1
    assert match.metrics.goals[HOME_TEAM] == 1
    expected_restart = FootballMatch(MatchConfig(kickoff_team=AWAY_TEAM))
    assert find_player(match.state, "away-def").x == find_player(expected_restart.state, "away-def").x
    assert find_player(match.state, "home-mid").x == find_player(expected_restart.state, "home-mid").x
    assert_kickoff_restart_shape(match, AWAY_TEAM)


def test_kickoff_hold_falls_back_to_safe_pass_and_ignores_opponent_press() -> None:
    match = FootballMatch(MatchConfig(kickoff_team=HOME_TEAM))

    match._apply_commands(
        [
            AgentCommand(player_id="home-fwd1", action=ActionType.HOLD, power=0.0, risk=0.0),
            AgentCommand(player_id="away-fwd1", action=ActionType.PRESS, target_position=Vector2(x=CENTER_MARK_X, y=CENTER_MARK_Y), power=1.0, risk=0.8),
            AgentCommand(player_id="away-def", action=ActionType.INTERCEPT, target_position=Vector2(x=CENTER_MARK_X, y=CENTER_MARK_Y), power=1.0, risk=0.8),
        ]
    )

    assert match.state.play_mode == "live"
    assert match.state.ball.owner_player_id != "home-fwd1"
    assert match.metrics.passes_attempted[HOME_TEAM] == 1
    assert match.metrics.passes_completed[HOME_TEAM] == 1
    assert find_player(match.state, "away-fwd1").x > CENTER_MARK_X + KICKOFF_OPPONENT_DISTANCE


def test_kickoff_pass_puts_ball_in_play() -> None:
    match = FootballMatch(MatchConfig(kickoff_team=HOME_TEAM))

    match._apply_commands(
        [
            AgentCommand(player_id="home-fwd1", action=ActionType.PASS, target_player_id="home-fwd2", power=0.45, risk=0.05),
            AgentCommand(player_id="away-fwd1", action=ActionType.PRESS, target_position=Vector2(x=CENTER_MARK_X, y=CENTER_MARK_Y), power=1.0, risk=0.8),
        ]
    )

    assert match.state.play_mode == "live"
    assert match.state.ball.owner_player_id == "home-fwd2"
    assert match.metrics.passes_attempted[HOME_TEAM] == 1
    assert match.metrics.passes_completed[HOME_TEAM] == 1
    assert find_player(match.state, "away-fwd1").x > CENTER_MARK_X + KICKOFF_OPPONENT_DISTANCE


def test_kickoff_dribble_is_not_allowed_as_self_carry() -> None:
    match = FootballMatch(MatchConfig(kickoff_team=AWAY_TEAM))

    match._apply_commands(
        [
            AgentCommand(player_id="away-fwd1", action=ActionType.DRIBBLE, target_position=Vector2(x=40.0, y=CENTER_MARK_Y), power=1.0, risk=0.4),
        ]
    )

    assert match.state.play_mode == "live"
    assert match.state.ball.owner_player_id != "away-fwd1"
    assert find_player(match.state, "away-fwd1").x == CENTER_MARK_X
    assert find_player(match.state, "away-fwd1").y == CENTER_MARK_Y
    assert match.metrics.passes_completed[AWAY_TEAM] == 1


def test_kickoff_hold_agent_cannot_drain_match_clock() -> None:
    match = FootballMatch(MatchConfig(kickoff_team=HOME_TEAM))
    match.home.agents["home-fwd1"] = HoldAgent("home-fwd1")

    match.step()

    assert match.state.play_mode == "live"
    assert match.state.ball.owner_player_id != "home-fwd1"
    assert match.state.time_seconds == 2.0


def test_unknown_player_command_during_kickoff_is_ignored() -> None:
    match = FootballMatch(MatchConfig(kickoff_team=HOME_TEAM))

    match._apply_commands(
        [
            AgentCommand(player_id="ghost-player", action=ActionType.HOLD, power=0.0, risk=0.0),
            AgentCommand(player_id="home-fwd1", action=ActionType.HOLD, power=0.0, risk=0.0),
        ]
    )

    ghost_resolution = next(item for item in match.last_resolutions if item["player_id"] == "ghost-player")
    assert match.state.play_mode == "live"
    assert ghost_resolution["status"] == "ignored"
    assert match.state.ball.owner_player_id != "ghost-player"


def test_agent_decisions_cannot_mutate_authoritative_kickoff_state() -> None:
    match = FootballMatch(MatchConfig(kickoff_team=HOME_TEAM))
    match.home.agents["home-fwd1"] = HoldAgent("home-fwd1")
    match.away.agents["away-fwd1"] = MutatingAgent("away-fwd1")

    match.step()

    assert match.state.play_mode == "live"
    assert match.state.ball.owner_player_id != "away-fwd1"
    assert find_player(match.state, "away-fwd1").x > CENTER_MARK_X + KICKOFF_OPPONENT_DISTANCE
    assert find_player(match.state, "away-fwd1").has_ball is False


def test_competitive_match_moves_ball_out_of_center_corridor() -> None:
    match = FootballMatch(MatchConfig(seed=41, kickoff_team=HOME_TEAM))
    ball_xs = [match.state.ball.x]
    for _ in range(90):
        match.step()
        ball_xs.append(match.state.ball.x)

    home_actions = match.metrics.action_counts[HOME_TEAM]
    away_actions = match.metrics.action_counts[AWAY_TEAM]
    center_frames = sum(40.0 <= x <= 65.0 for x in ball_xs)

    assert min(ball_xs) <= 15.0
    assert max(ball_xs) >= 90.0
    assert center_frames <= 70
    assert home_actions.get("dribble", 0) + away_actions.get("dribble", 0) >= 10
    assert match.metrics.shots[HOME_TEAM] + match.metrics.shots[AWAY_TEAM] >= 6


def test_simultaneous_loose_ball_contest_is_independent_of_command_order(monkeypatch) -> None:
    def resolve(commands: list[AgentCommand]) -> str | None:
        match = FootballMatch(MatchConfig(seed=71, kickoff_team=HOME_TEAM))
        match.state.play_mode = "live"
        match._drop_ball(Vector2(x=CENTER_MARK_X, y=CENTER_MARK_Y))
        home = find_player(match.state, "home-fwd1")
        away = find_player(match.state, "away-fwd1")
        home.x = away.x = CENTER_MARK_X
        home.y = away.y = CENTER_MARK_Y
        match._apply_commands(commands)
        return match.state.ball.owner_player_id

    home_command = AgentCommand(player_id="home-fwd1", action=ActionType.INTERCEPT, target_position=Vector2(x=CENTER_MARK_X, y=CENTER_MARK_Y), power=0.7)
    away_command = AgentCommand(player_id="away-fwd1", action=ActionType.INTERCEPT, target_position=Vector2(x=CENTER_MARK_X, y=CENTER_MARK_Y), power=0.7)

    assert resolve([home_command, away_command]) == resolve([away_command, home_command])


def test_intercept_against_owned_ball_uses_duel_probability(monkeypatch) -> None:
    match = FootballMatch(MatchConfig(kickoff_team=HOME_TEAM))
    match.state.play_mode = "live"
    owner = find_player(match.state, "home-fwd1")
    challenger = find_player(match.state, "away-fwd1")
    challenger.x = owner.x + 1.0
    challenger.y = owner.y
    match._set_possession(owner.id)
    monkeypatch.setattr(match.rng, "random", lambda: 0.99)

    match._apply_commands(
        [
            AgentCommand(player_id=owner.id, action=ActionType.HOLD, power=0.0),
            AgentCommand(player_id=challenger.id, action=ActionType.INTERCEPT, target_position=owner.position, power=0.1),
        ]
    )

    assert match.state.ball.owner_player_id == owner.id
    assert match.metrics.duels_attempted[AWAY_TEAM] == 1
    assert match.metrics.duels_won[AWAY_TEAM] == 0


def test_invalid_in_possession_action_uses_hold_pressure_rules() -> None:
    match = FootballMatch(MatchConfig(kickoff_team=HOME_TEAM))
    match.state.play_mode = "live"
    owner = find_player(match.state, "home-gk")
    match._set_possession(owner.id)
    invalid = AgentCommand(player_id=owner.id, action=ActionType.INTERCEPT, target_position=owner.position, power=0.1)

    match._apply_possession_command(invalid)
    match._apply_possession_command(invalid)

    assert match.state.ball.owner_player_id == owner.id
    assert match.hold_ticks[owner.id] == 2
    assert owner.current_action == "hold"


def test_clear_through_goal_mouth_counts_as_goal() -> None:
    match = FootballMatch(MatchConfig(kickoff_team=HOME_TEAM))
    match.state.play_mode = "live"
    player = find_player(match.state, "home-mid")
    player.x = 88.0
    player.y = CENTER_MARK_Y
    match._set_possession(player.id)

    match._apply_commands(
        [AgentCommand(player_id=player.id, action=ActionType.CLEAR, target_position=Vector2(x=105.0, y=CENTER_MARK_Y), power=0.9)]
    )

    assert match.state.score.home == 1
    assert match.state.play_mode == "kickoff"
    assert match.state.ball.owner_player_id == "away-fwd1"
    goal_event = next(event for event in match.last_events if event["type"] == "goal")
    assert goal_event["team"] == HOME_TEAM
    assert goal_event["shot_origin"] == {"x": 88.0, "y": CENTER_MARK_Y}


def test_own_goal_over_goal_line_scores_for_opponent() -> None:
    match = FootballMatch(MatchConfig(kickoff_team=HOME_TEAM))
    match.state.play_mode = "live"
    player = find_player(match.state, "home-def")
    player.x = 10.0
    player.y = CENTER_MARK_Y
    match._set_possession(player.id)

    match._apply_commands(
        [AgentCommand(player_id=player.id, action=ActionType.CLEAR, target_position=Vector2(x=0.0, y=CENTER_MARK_Y), power=1.0)]
    )

    goal_event = next(event for event in match.last_events if event["type"] == "goal")
    assert match.state.score.away == 1
    assert match.state.play_mode == "kickoff"
    assert match.state.ball.owner_player_id == "home-fwd1"
    assert goal_event["team"] == AWAY_TEAM
    assert goal_event["own_goal_by"] == "home-def"


def test_clear_outside_goal_mouth_restarts_with_defending_goalkeeper() -> None:
    match = FootballMatch(MatchConfig(kickoff_team=HOME_TEAM))
    match.state.play_mode = "live"
    player = find_player(match.state, "home-mid")
    player.x = 88.0
    player.y = CENTER_MARK_Y + 16.0
    match._set_possession(player.id)

    match._apply_commands(
        [AgentCommand(player_id=player.id, action=ActionType.CLEAR, target_position=Vector2(x=105.0, y=CENTER_MARK_Y + 16.0), power=0.9)]
    )

    assert match.state.ball.owner_player_id == "away-gk"
    assert match.state.play_mode == "goal_kick"
    assert match.state.ball.is_free is False
    assert any(event["type"] == "restart" and event["kind"] == "goal_kick" for event in match.last_events)


def test_dead_ball_restart_ignores_opponent_until_taker_plays() -> None:
    match = FootballMatch(MatchConfig(kickoff_team=HOME_TEAM))
    match.state.play_mode = "live"
    player = find_player(match.state, "home-mid")
    player.x = 88.0
    player.y = CENTER_MARK_Y + 16.0
    match._set_possession(player.id)
    match._apply_commands(
        [AgentCommand(player_id=player.id, action=ActionType.CLEAR, target_position=Vector2(x=105.0, y=CENTER_MARK_Y + 16.0), power=0.9)]
    )
    restart_player = find_player(match.state, "away-gk")
    opponent = find_player(match.state, "home-fwd1")
    initial_distance = ((opponent.x - restart_player.x) ** 2 + (opponent.y - restart_player.y) ** 2) ** 0.5
    opponent.x = restart_player.x
    opponent.y = restart_player.y

    match._apply_commands(
        [
            AgentCommand(player_id="away-gk", action=ActionType.HOLD, power=0.0, risk=0.0),
            AgentCommand(player_id="home-fwd1", action=ActionType.TACKLE, power=1.0, risk=0.9),
        ]
    )

    home_resolution = next(item for item in match.last_resolutions if item["player_id"] == "home-fwd1")
    assert initial_distance >= 5.0
    assert match.state.play_mode == "live"
    assert match.state.ball.owner_player_id is not None
    assert match.state.ball.owner_player_id.startswith("away")
    assert home_resolution["status"] == "ignored"


def test_corner_restart_has_dead_ball_phase_until_taker_plays() -> None:
    match = FootballMatch(MatchConfig(kickoff_team=HOME_TEAM))
    match.state.play_mode = "live"
    player = find_player(match.state, "home-def")
    player.x = 10.0
    player.y = CENTER_MARK_Y + 16.0
    match._set_possession(player.id)

    match._apply_commands(
        [AgentCommand(player_id=player.id, action=ActionType.CLEAR, target_position=Vector2(x=0.0, y=CENTER_MARK_Y + 16.0), power=1.0)]
    )
    assert match.state.play_mode == "corner"
    restart_player_id = match.state.ball.owner_player_id
    assert restart_player_id is not None
    restart_player = find_player(match.state, restart_player_id)
    opponent = find_player(match.state, "home-fwd1")
    opponent.x = restart_player.x
    opponent.y = restart_player.y

    match._apply_commands(
        [
            AgentCommand(player_id=restart_player_id, action=ActionType.HOLD, power=0.0, risk=0.0),
            AgentCommand(player_id=opponent.id, action=ActionType.TACKLE, power=1.0, risk=0.9),
        ]
    )

    opponent_resolution = next(item for item in match.last_resolutions if item["player_id"] == opponent.id)
    assert match.state.play_mode == "live"
    assert restart_player_id.startswith(AWAY_TEAM)
    assert opponent_resolution["status"] == "ignored"
    assert any(event["type"] == "restart" and event["kind"] == "corner" for event in match.last_events) is False


def test_throw_in_restart_has_dead_ball_phase_until_taker_plays() -> None:
    match = FootballMatch(MatchConfig(kickoff_team=HOME_TEAM))
    match.state.play_mode = "live"
    player = find_player(match.state, "home-mid")
    player.x = 50.0
    player.y = 4.0
    match._set_possession(player.id)

    match._apply_commands(
        [AgentCommand(player_id=player.id, action=ActionType.CLEAR, target_position=Vector2(x=70.0, y=0.0), power=0.9)]
    )
    assert match.state.play_mode == "throw_in"
    restart_player_id = match.state.ball.owner_player_id
    assert restart_player_id is not None
    restart_player = find_player(match.state, restart_player_id)
    opponent = find_player(match.state, "home-fwd1")
    opponent.x = restart_player.x
    opponent.y = restart_player.y

    match._apply_commands(
        [
            AgentCommand(player_id=restart_player_id, action=ActionType.HOLD, power=0.0, risk=0.0),
            AgentCommand(player_id=opponent.id, action=ActionType.TACKLE, power=1.0, risk=0.9),
        ]
    )

    opponent_resolution = next(item for item in match.last_resolutions if item["player_id"] == opponent.id)
    assert match.state.play_mode == "live"
    assert restart_player_id.startswith(AWAY_TEAM)
    assert opponent_resolution["status"] == "ignored"


def test_goalkeeper_claim_radius_does_not_get_blocked_by_ineligible_nearest_player(monkeypatch) -> None:
    match = FootballMatch(MatchConfig(kickoff_team=HOME_TEAM))
    match._drop_ball(Vector2(x=95.0, y=CENTER_MARK_Y))
    defender = find_player(match.state, "away-def")
    defender.x = 96.9
    defender.y = CENTER_MARK_Y
    keeper = find_player(match.state, "away-gk")
    keeper.x = 98.0
    keeper.y = CENTER_MARK_Y
    monkeypatch.setattr(match.rng, "random", lambda: 0.0)

    match._resolve_loose_ball()

    assert match.state.ball.owner_player_id == keeper.id


def test_timed_out_agent_keeps_only_one_in_flight_worker() -> None:
    match = FootballMatch(MatchConfig(kickoff_team=HOME_TEAM, decision_timeout_seconds=0.03))
    match.home.agents["home-gk"] = SlowAgent("home-gk", sleep_seconds=0.35)

    match.step()
    match.step()

    assert list(match._decision_workers) == ["home-gk"]
    assert match.metrics.timeout_fallbacks == 2


def test_stamina_consumption_depends_on_action_intensity() -> None:
    match = FootballMatch(MatchConfig(kickoff_team="home"))
    mover = find_player(match.state, "away-def")
    presser = find_player(match.state, "away-mid")
    mover.x = presser.x = 50.0
    mover.y = presser.y = 34.0

    match._move_player(mover, Vector2(x=60.0, y=34.0), meters=6.0, action=ActionType.MOVE)
    match._move_player(presser, Vector2(x=60.0, y=34.0), meters=6.0, action=ActionType.PRESS)

    assert presser.stamina < mover.stamina


def test_stamina_is_tracked_per_player_not_team_pool() -> None:
    match = FootballMatch(MatchConfig(kickoff_team="home"))
    runner = find_player(match.state, "home-fwd1")
    teammate = find_player(match.state, "home-fwd2")
    opponent = find_player(match.state, "away-fwd1")
    runner.stamina = teammate.stamina = opponent.stamina = 0.80

    match._move_player(runner, Vector2(x=70.0, y=34.0), meters=8.0, action=ActionType.PRESS)

    assert runner.stamina < 0.80
    assert teammate.stamina == 0.80
    assert opponent.stamina == 0.80


def test_low_stamina_reduces_movement_distance() -> None:
    match = FootballMatch(MatchConfig(kickoff_team="home"))
    fresh = find_player(match.state, "away-def")
    tired = find_player(match.state, "away-mid")
    fresh.x = tired.x = 50.0
    fresh.y = tired.y = 34.0
    tired.stamina = 0.05

    fresh_distance = match._move_player(fresh, Vector2(x=70.0, y=34.0), meters=8.0, action=ActionType.INTERCEPT)
    tired_distance = match._move_player(tired, Vector2(x=70.0, y=34.0), meters=8.0, action=ActionType.INTERCEPT)

    assert tired_distance < fresh_distance
    assert 0.0 <= tired.stamina <= 1.0


def test_hold_recovers_off_ball_stamina() -> None:
    match = FootballMatch(MatchConfig(kickoff_team="home"))
    player = find_player(match.state, "away-def")
    player.stamina = 0.50

    match._apply_off_ball_command(AgentCommand(player_id=player.id, action=ActionType.HOLD, power=0.0, risk=0.0))

    assert player.stamina > 0.50


def test_low_activity_movement_recovers_stamina() -> None:
    match = FootballMatch(MatchConfig(kickoff_team="home"))
    player = find_player(match.state, "away-def")
    player.x = 10.0
    player.y = 10.0
    player.stamina = 0.50

    moved = match._move_player(player, Vector2(x=10.2, y=10.0), meters=4.0, action=ActionType.SUPPORT)

    assert moved < 1.0
    assert player.stamina > 0.50


def test_goal_reset_preserves_player_stamina() -> None:
    match = FootballMatch(MatchConfig(kickoff_team="home"))
    player = find_player(match.state, "home-fwd1")
    player.stamina = 0.42

    match._reset_after_goal(scoring_team="home")

    assert find_player(match.state, "home-fwd1").stamina == 0.42


def test_receiver_does_not_execute_stale_off_ball_command_after_pass(monkeypatch) -> None:
    match = FootballMatch(MatchConfig(kickoff_team="home"))
    monkeypatch.setattr(match.rng, "random", lambda: 0.0)
    receiver = find_player(match.state, "home-mid")
    receiver.stamina = 0.50
    receiver.x = 48.0
    receiver.y = 34.0

    match._apply_commands(
        [
            AgentCommand(player_id="home-fwd1", action=ActionType.PASS, target_player_id="home-mid", power=0.7, risk=0.2),
            AgentCommand(player_id="home-mid", action=ActionType.HOLD, power=0.0, risk=0.0),
        ]
    )

    assert match.state.ball.owner_player_id == "home-mid"
    assert receiver.stamina < 0.50
    assert receiver.x > 48.0
    assert receiver.vx > 0.0


def test_goalkeeper_receiver_is_marked_as_receiving_pass(monkeypatch) -> None:
    match = FootballMatch(MatchConfig(kickoff_team="home"))
    monkeypatch.setattr(match.rng, "random", lambda: 0.0)
    passer = find_player(match.state, "away-def")
    passer.x = 80.0
    passer.y = 34.0
    keeper = find_player(match.state, "away-gk")
    keeper.x = 99.0
    keeper.y = 34.0
    match._set_possession(passer.id)

    match._attempt_pass(
        passer,
        AgentCommand(player_id=passer.id, action=ActionType.PASS, target_player_id=keeper.id, power=0.6, risk=0.1),
    )

    assert match.state.ball.owner_player_id == "away-gk"
    assert keeper.current_action == "receive"
    assert keeper.is_sprinting is False


def test_pass_to_opponent_counts_as_turnover_not_completion(monkeypatch) -> None:
    match = FootballMatch(MatchConfig(kickoff_team="home"))
    monkeypatch.setattr(match.rng, "random", lambda: 0.0)

    match._attempt_pass(
        find_player(match.state, "home-fwd1"),
        AgentCommand(player_id="home-fwd1", action=ActionType.PASS, target_player_id="away-def", power=0.7, risk=0.2),
    )

    assert match.metrics.passes_completed["home"] == 0
    assert match.metrics.turnovers["home"] == 1
    assert match.state.ball.owner_player_id == "away-def"


def test_dropped_ball_is_marked_free_and_clears_stale_velocity() -> None:
    match = FootballMatch(MatchConfig(kickoff_team="home"))
    match.state.ball.vx = 2.0
    match.state.ball.vy = -1.0

    match._drop_ball(Vector2(x=90.0, y=34.0))

    assert match.state.ball.owner_player_id is None
    assert match.state.ball.is_free is True
    assert match.state.ball.vx == 0.0
    assert match.state.ball.vy == 0.0


def test_goalkeeper_claims_nearby_loose_ball_in_own_box() -> None:
    match = FootballMatch(MatchConfig(kickoff_team="home"))
    match._drop_ball(Vector2(x=95.8, y=34.0))

    match._resolve_loose_ball()

    assert match.state.ball.owner_player_id == "away-gk"
    assert match.state.ball.is_free is False


def test_shot_outcome_accounts_for_goalkeeper_position(monkeypatch) -> None:
    def shoot_with_keeper_at(goalkeeper_x: float) -> FootballMatch:
        match = FootballMatch(MatchConfig(kickoff_team=HOME_TEAM))
        match.state.play_mode = "live"
        shooter = find_player(match.state, "home-fwd1")
        shooter.x = 80.0
        shooter.y = CENTER_MARK_Y
        goalkeeper = find_player(match.state, "away-gk")
        goalkeeper.x = goalkeeper_x
        goalkeeper.y = CENTER_MARK_Y
        for player in match.state.players:
            if player.team == AWAY_TEAM and player.id != goalkeeper.id:
                player.x = 90.0
                player.y = 60.0
        match._set_possession(shooter.id)
        random_values = iter([0.50, 0.0])
        monkeypatch.setattr(match.rng, "random", lambda: next(random_values))
        match._attempt_shot(
            shooter,
            AgentCommand(player_id=shooter.id, action=ActionType.SHOOT, target_position=Vector2(x=105.0, y=CENTER_MARK_Y), power=0.9),
        )
        return match

    positioned = shoot_with_keeper_at(98.0)
    stranded = shoot_with_keeper_at(50.0)

    assert positioned.state.score.home == 0
    assert positioned.last_events[0]["type"] == "save"
    assert stranded.state.score.home == 1
    assert stranded.last_events[0]["type"] == "goal"


def test_shot_target_position_affects_recorded_shot_lane(monkeypatch) -> None:
    def saved_shot_target(target_y: float) -> float:
        match = FootballMatch(MatchConfig(kickoff_team=HOME_TEAM))
        match.state.play_mode = "live"
        shooter = find_player(match.state, "home-fwd2")
        shooter.x = 84.0
        shooter.y = CENTER_MARK_Y
        match._set_possession(shooter.id)
        random_values = iter([0.99, 0.0])
        monkeypatch.setattr(match.rng, "random", lambda: next(random_values))
        match._attempt_shot(
            shooter,
            AgentCommand(player_id=shooter.id, action=ActionType.SHOOT, target_position=Vector2(x=105.0, y=target_y), power=0.75, risk=0.2),
        )
        assert match.last_events[0]["type"] == "save"
        return match.last_events[0]["shot_target"]["y"]

    near_post_y = saved_shot_target(CENTER_MARK_Y - 3.0)
    far_post_y = saved_shot_target(CENTER_MARK_Y + 3.0)

    assert near_post_y == CENTER_MARK_Y - 3.0
    assert far_post_y == CENTER_MARK_Y + 3.0


def test_wide_shot_records_miss_outside_goal_mouth(monkeypatch) -> None:
    match = FootballMatch(MatchConfig(kickoff_team=HOME_TEAM))
    match.state.play_mode = "live"
    shooter = find_player(match.state, "home-fwd2")
    shooter.x = 84.0
    shooter.y = CENTER_MARK_Y
    match._set_possession(shooter.id)
    random_values = iter([0.99, 0.99])
    monkeypatch.setattr(match.rng, "random", lambda: next(random_values))

    match._attempt_shot(
        shooter,
        AgentCommand(player_id=shooter.id, action=ActionType.SHOOT, target_position=Vector2(x=105.0, y=CENTER_MARK_Y), power=0.75, risk=0.2),
    )

    wide_event = next(event for event in match.last_events if event["type"] == "shot_wide")
    half_goal = GOAL_WIDTH / 2
    assert wide_event["goal_target"]["y"] == CENTER_MARK_Y
    assert wide_event["shot_target"]["y"] < CENTER_MARK_Y - half_goal or wide_event["shot_target"]["y"] > CENTER_MARK_Y + half_goal
    assert match.state.play_mode == "goal_kick"


def test_summary_reports_final_stamina() -> None:
    summary = simulate(ticks=4, seed=19).summary()

    assert set(summary["final_stamina"]) == {"home", "away"}
    assert 0.0 <= summary["final_stamina"]["home"]["avg"] <= 1.0
    assert set(summary["final_player_stamina"]) >= {"home-gk", "home-def", "home-mid", "home-fwd1", "home-fwd2"}
    assert all(0.0 <= value <= 1.0 for value in summary["final_player_stamina"].values())


def test_slow_agent_times_out_without_blocking_tick() -> None:
    match = FootballMatch(MatchConfig(kickoff_team="home", decision_timeout_seconds=0.03))
    match.home.agents["home-gk"] = SlowAgent("home-gk")

    started = time.perf_counter()
    match.step()
    elapsed = time.perf_counter() - started

    assert elapsed < 0.20
    assert match.metrics.decisions == 10
    assert match.metrics.fallbacks == 1
    assert match.metrics.timeout_fallbacks == 1
    assert match.metrics.tick_latency_ms[-1] == 50.0


def test_timeout_ball_owner_under_pressure_clears_instead_of_holding() -> None:
    match = FootballMatch(MatchConfig(kickoff_team="home", decision_timeout_seconds=0.03))
    holder = find_player(match.state, "home-fwd1")
    presser = find_player(match.state, "away-fwd1")
    presser.x = holder.x + 1.0
    presser.y = holder.y
    match.home.agents["home-fwd1"] = SlowAgent("home-fwd1")

    match.step()

    assert match.metrics.timeout_fallbacks == 1
    assert match.metrics.action_counts["home"].get("clear", 0) >= 1


def test_invalid_agent_result_under_pressure_uses_context_fallback() -> None:
    match = FootballMatch(MatchConfig(kickoff_team="home"))
    holder = find_player(match.state, "home-fwd1")
    presser = find_player(match.state, "away-fwd1")
    presser.x = holder.x + 1.0
    presser.y = holder.y
    match.home.agents["home-fwd1"] = InvalidHoldAgent("home-fwd1")

    match.step()

    assert match.metrics.fallbacks == 1
    assert match.metrics.action_counts["home"].get("clear", 0) >= 1


def test_agent_wrong_player_id_is_coerced_to_current_player() -> None:
    match = FootballMatch(MatchConfig(kickoff_team="home"))
    match.home.agents["home-gk"] = WrongPlayerAgent("home-gk", "away-fwd1")

    match.step()

    assert match.metrics.fallbacks == 0
    assert match.metrics.action_counts["home"].get("hold", 0) >= 1


def test_invalid_kickoff_team_is_rejected() -> None:
    try:
        FootballMatch(MatchConfig(kickoff_team="middle"))
    except ValueError as exc:
        assert "kickoff_team" in str(exc)
    else:
        raise AssertionError("invalid kickoff_team should raise ValueError")
