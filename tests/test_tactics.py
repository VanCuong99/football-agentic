from agentic_football.agents import HeuristicFootballAgent
from agentic_football.prompts import role_prompt
from agentic_football.schema import ActionType, GameState, PlayerArchetype, PlayerRole, StrategyConfig, TacticalPlan, Vector2
from agentic_football.simulator import FootballMatch, MatchConfig
from agentic_football.tactics import best_pass_option, build_tactical_context, compact_state_for_prompt, far_post_target, pressure_score, select_tactical_plan, shape_position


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


def test_tactical_plan_switches_with_score_and_time() -> None:
    strategy = StrategyConfig()
    state = sample_state()
    assert select_tactical_plan(state, "home", strategy) == TacticalPlan.CONTROL

    state.time_seconds = 80
    state.score.home = 1
    assert select_tactical_plan(state, "home", strategy) == TacticalPlan.PROTECT_LEAD

    state.score.home = 0
    state.score.away = 1
    assert select_tactical_plan(state, "home", strategy) == TacticalPlan.CHASE_GOAL

    state.time_seconds = 130
    assert select_tactical_plan(state, "home", strategy) == TacticalPlan.POWER_PLAY


def test_fly_keeper_joins_attack_in_power_play() -> None:
    state = sample_state()
    state.time_seconds = 130
    state.score.home = 0
    state.score.away = 1

    result = HeuristicFootballAgent("home-gk", StrategyConfig()).decide(state)

    assert result.valid is True
    assert result.command.action == ActionType.MOVE
    assert result.command.target_position is not None
    assert result.command.target_position.x > 52.5


def test_power_play_waits_until_ball_is_advanced() -> None:
    state = sample_state()
    state.time_seconds = 130
    state.score.home = 0
    state.score.away = 1
    holder = next(player for player in state.players if player.id == "home-fwd1")
    holder.x = 45
    holder.y = 34
    state.ball.x = holder.x
    state.ball.y = holder.y

    assert select_tactical_plan(state, "home", StrategyConfig()) == TacticalPlan.CHASE_GOAL


def test_power_play_keeps_fixo_behind_fly_keeper() -> None:
    state = sample_state()
    state.time_seconds = 130
    state.score.home = 0
    state.score.away = 1
    strategy = StrategyConfig()
    fixo = next(player for player in state.players if player.id == "home-def")

    context = build_tactical_context(state, "home", strategy)
    target = shape_position(fixo, state, strategy, context.plan)

    assert context.plan == TacticalPlan.POWER_PLAY
    assert target.x < strategy.fly_keeper_depth


def test_tired_key_power_play_players_block_power_play() -> None:
    state = sample_state()
    state.time_seconds = 130
    state.score.home = 0
    state.score.away = 1
    for player in state.players:
        if player.team == "home":
            player.stamina = 0.25

    assert select_tactical_plan(state, "home", StrategyConfig()) == TacticalPlan.CHASE_GOAL


def test_power_play_uses_key_player_readiness_not_team_pool() -> None:
    state = sample_state()
    state.time_seconds = 130
    state.score.home = 0
    state.score.away = 1
    tired_non_critical = next(player for player in state.players if player.id == "home-fwd2")
    tired_non_critical.stamina = 0.05

    context = build_tactical_context(state, "home", StrategyConfig())

    assert context.plan == TacticalPlan.POWER_PLAY
    assert context.avg_stamina < 0.85
    assert context.power_play_readiness > 0.9


def test_tired_trailing_team_conserves_before_final_chase() -> None:
    state = sample_state()
    state.time_seconds = 80
    state.score.home = 0
    state.score.away = 1
    for player in state.players:
        if player.team == "home":
            player.stamina = 0.30

    assert select_tactical_plan(state, "home", StrategyConfig()) == TacticalPlan.CONTROL


def test_primary_presser_prefers_fitter_player_when_close_enough() -> None:
    state = sample_state()
    for player in state.players:
        player.has_ball = player.id == "away-fwd1"
    state.ball.owner_player_id = "away-fwd1"
    state.ball.x = 30
    state.ball.y = 24
    holder = next(player for player in state.players if player.id == "away-fwd1")
    holder.x = 30
    holder.y = 24
    tired_nearest = next(player for player in state.players if player.id == "home-def")
    fitter_cover = next(player for player in state.players if player.id == "home-mid")
    tired_nearest.x = 29
    tired_nearest.y = 24
    tired_nearest.stamina = 0.05
    fitter_cover.x = 33
    fitter_cover.y = 24
    fitter_cover.stamina = 1.0

    context = build_tactical_context(state, "home", StrategyConfig())

    assert context.primary_presser_id == "home-mid"


def test_tactical_assignments_keep_core_roles_distinct_when_possible() -> None:
    state = sample_state()
    for player in state.players:
        player.has_ball = player.id == "away-fwd1"
    state.ball.owner_player_id = "away-fwd1"
    state.ball.x = 62
    state.ball.y = 52

    context = build_tactical_context(state, "home", StrategyConfig())
    assigned = [context.primary_presser_id, context.cover_player_id, context.rest_defender_id, context.far_post_marker_id]
    concrete = [item for item in assigned if item is not None]

    assert len(concrete) == len(set(concrete))


def test_double_press_scores_higher_than_single_presser() -> None:
    single = sample_state()
    carrier = next(player for player in single.players if player.id == "home-fwd1")
    close_one = next(player for player in single.players if player.id == "away-def")
    close_two = next(player for player in single.players if player.id == "away-mid")
    close_one.x = carrier.x + 1.0
    close_one.y = carrier.y
    close_two.x = 95
    close_two.y = 60
    single_pressure = pressure_score(single, carrier)

    close_two.x = carrier.x - 1.0
    close_two.y = carrier.y
    double_pressure = pressure_score(single, carrier)

    assert double_pressure > single_pressure


def test_archetype_shape_positions_use_legend_profiles() -> None:
    state = sample_state()
    strategy = StrategyConfig()
    fixo = next(player for player in state.players if player.id == "home-def")
    tempo = next(player for player in state.players if player.id == "home-mid")
    creator = next(player for player in state.players if player.id == "home-fwd1")
    pivo = next(player for player in state.players if player.id == "home-fwd2")

    fixo_target = shape_position(fixo, state, strategy, TacticalPlan.CONTROL)
    tempo_target = shape_position(tempo, state, strategy, TacticalPlan.CONTROL)
    creator_target = shape_position(creator, state, strategy, TacticalPlan.CONTROL)
    pivo_target = shape_position(pivo, state, strategy, TacticalPlan.CONTROL)

    assert fixo_target.x < tempo_target.x
    assert tempo_target.x > pivo.x
    assert tempo_target.y != 34
    assert creator_target != pivo_target
    assert pivo_target.x > 95
    assert pivo_target.y < 34


def test_far_post_target_mirrors_ball_side() -> None:
    high_ball = far_post_target("home", Vector2(x=70, y=50))
    low_ball = far_post_target("home", Vector2(x=70, y=18))

    assert high_ball.y < 34
    assert low_ball.y > 34


def test_power_play_does_not_force_blocked_long_pass() -> None:
    state = sample_state()
    state.time_seconds = 130
    state.score.home = 0
    state.score.away = 1
    passer = next(player for player in state.players if player.id == "home-gk")
    target = next(player for player in state.players if player.id == "home-fwd2")
    blocker = next(player for player in state.players if player.id == "away-mid")
    passer.x = 58
    passer.y = 34
    target.x = 94
    target.y = 50
    blocker.x = 76
    blocker.y = 42
    state.ball.owner_player_id = passer.id
    state.ball.x = passer.x
    state.ball.y = passer.y
    for player in state.players:
        player.has_ball = player.id == passer.id

    option = best_pass_option(state, passer, StrategyConfig(), TacticalPlan.POWER_PLAY)

    assert option is None or option.target.id != target.id


def test_fly_keeper_recovers_after_power_play_turnover() -> None:
    state = sample_state()
    state.time_seconds = 130
    state.score.home = 0
    state.score.away = 1
    for player in state.players:
        player.has_ball = player.id == "away-mid"
    state.ball.owner_player_id = "away-mid"
    state.ball.x = 58
    state.ball.y = 34
    keeper = next(player for player in state.players if player.id == "home-gk")
    keeper.x = 58
    keeper.y = 34

    result = HeuristicFootballAgent("home-gk", StrategyConfig()).decide(state)

    assert result.valid is True
    assert result.command.action == ActionType.MOVE
    assert result.command.target_position is not None
    assert result.command.target_position.x <= 5


def test_fly_keeper_recovers_on_loose_ball_power_play_turnover() -> None:
    state = sample_state()
    state.time_seconds = 130
    state.score.home = 0
    state.score.away = 1
    for player in state.players:
        player.has_ball = False
    state.ball.owner_player_id = None
    state.ball.x = 82
    state.ball.y = 34
    keeper = next(player for player in state.players if player.id == "home-gk")
    keeper.x = 58
    keeper.y = 34

    result = HeuristicFootballAgent("home-gk", StrategyConfig()).decide(state)

    assert result.valid is True
    assert result.command.action in {ActionType.MOVE, ActionType.INTERCEPT}
    assert result.command.target_position is not None
    assert result.command.target_position.x <= 5


def test_chase_goal_uses_single_primary_presser() -> None:
    state = sample_state()
    state.time_seconds = 90
    state.score.home = 0
    state.score.away = 1
    for player in state.players:
        player.has_ball = player.id == "away-mid"
    state.ball.owner_player_id = "away-mid"
    state.ball.x = 58
    state.ball.y = 34

    commands = [
        HeuristicFootballAgent(player.id, StrategyConfig()).decide(state).command
        for player in state.players
        if player.team == "home"
    ]

    assert sum(command.action == ActionType.PRESS for command in commands) == 1
    assert any(command.action in {ActionType.INTERCEPT, ActionType.MARK, ActionType.MOVE} for command in commands)


def test_primary_presser_is_not_suppressed_when_fixo_is_nearest() -> None:
    state = sample_state()
    state.time_seconds = 90
    state.score.home = 0
    state.score.away = 1
    for player in state.players:
        player.has_ball = player.id == "away-fwd1"
    state.ball.owner_player_id = "away-fwd1"
    state.ball.x = 30
    state.ball.y = 24
    holder = next(player for player in state.players if player.id == "away-fwd1")
    holder.x = 30
    holder.y = 24

    commands = [
        HeuristicFootballAgent(player.id, StrategyConfig()).decide(state).command
        for player in state.players
        if player.team == "home"
    ]

    assert sum(command.action == ActionType.PRESS for command in commands) == 1


def test_compact_prompt_state_contains_tactical_assignments() -> None:
    state = sample_state()
    player = next(item for item in state.players if item.id == "home-mid")
    snapshot = compact_state_for_prompt(state, player, StrategyConfig())

    assert snapshot["plan_reason"]
    assert snapshot["ball_zone"] in {"own_third", "middle_third", "attacking_third"}
    assert snapshot["team_avg_stamina"] == 1.0
    assert snapshot["team_avg_stamina_note"] == "aggregate only; stamina is tracked and spent per player"
    assert snapshot["power_play_readiness"] == 1.0
    assert snapshot["chase_readiness"] == 1.0
    assert snapshot["exhausted_outfield_ratio"] == 0.0
    assert snapshot["stamina_band"] == "fresh"
    assert "shape_target" in snapshot
    assert "top_passes" in snapshot
    assert "rest_defender" in snapshot
    assert "primary_presser" in snapshot
    assert snapshot["duel_context"]["kind"] in {
        "shape",
        "ball_carrier_under_pressure",
        "ball_carrier_controlled",
        "loose_ball_race",
        "defensive_challenge",
        "cover_or_mark",
    }
    assert "recommended_bias" in snapshot["duel_context"]
    if snapshot["top_passes"]:
        first_pass = snapshot["top_passes"][0]
        assert "lane_score" in first_pass
        assert "target_pressure" in first_pass


def test_compact_prompt_state_flags_double_pressure_duel() -> None:
    state = sample_state()
    carrier = next(player for player in state.players if player.id == "home-fwd1")
    close_one = next(player for player in state.players if player.id == "away-def")
    close_two = next(player for player in state.players if player.id == "away-mid")
    close_one.x = carrier.x + 1.0
    close_one.y = carrier.y
    close_two.x = carrier.x - 1.0
    close_two.y = carrier.y

    snapshot = compact_state_for_prompt(state, carrier, StrategyConfig())

    assert snapshot["duel_context"]["kind"] == "ball_carrier_under_pressure"
    assert snapshot["duel_context"]["under_pressure"] is True
    assert snapshot["duel_context"]["double_pressure"] is True
    assert snapshot["duel_context"]["recommended_bias"] == "release_or_clear"


def test_ball_carrier_releases_instead_of_dribbling_under_double_pressure() -> None:
    state = sample_state()
    carrier = next(player for player in state.players if player.id == "home-fwd1")
    carrier.x = 50
    carrier.y = 34
    state.ball.x = carrier.x
    state.ball.y = carrier.y
    state.ball.owner_player_id = carrier.id
    close_one = next(player for player in state.players if player.id == "away-def")
    close_two = next(player for player in state.players if player.id == "away-mid")
    close_one.x = carrier.x + 1
    close_one.y = carrier.y
    close_two.x = carrier.x - 1
    close_two.y = carrier.y

    result = HeuristicFootballAgent("home-fwd1", StrategyConfig()).decide(state)

    assert result.valid is True
    assert result.command.action != ActionType.DRIBBLE


def test_defender_contains_instead_of_tackling_without_cover() -> None:
    state = GameState.model_validate(
        {
            "tick": 0,
            "time_seconds": 0,
            "score": {"home": 0, "away": 0},
            "ball": {"x": 30, "y": 34, "owner_player_id": "away-fwd1"},
            "players": [
                {"id": "home-gk", "team": "home", "role": "goalkeeper", "x": 7, "y": 34},
                {"id": "home-def", "team": "home", "role": "defender", "x": 29, "y": 34, "archetype": "fixo_cover"},
                {"id": "away-gk", "team": "away", "role": "goalkeeper", "x": 98, "y": 34},
                {"id": "away-fwd1", "team": "away", "role": "striker", "x": 30, "y": 34, "archetype": "inside_creator", "has_ball": True},
            ],
        }
    )

    result = HeuristicFootballAgent("home-def", StrategyConfig()).decide(state)

    assert result.valid is True
    assert result.command.action == ActionType.PRESS


def test_match_can_start_with_away_kickoff() -> None:
    match = FootballMatch(MatchConfig(kickoff_team="away"))
    assert match.state.ball.owner_player_id == "away-fwd1"


def test_role_prompt_contains_playbook_and_futsal_role_detail() -> None:
    prompt = role_prompt(PlayerRole.GOALKEEPER, TacticalPlan.POWER_PLAY, StrategyConfig(), PlayerArchetype.SWEEPER_KEEPER)
    assert "PLAN D POWER_PLAY" in prompt
    assert "fly goalkeeper" in prompt
    assert "goleiro" in prompt
    assert "Manuel Neuer" in prompt
    assert "Duel / 50-50 protocol" in prompt
    assert "double pressure" in prompt
