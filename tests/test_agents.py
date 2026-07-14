from agentic_football.agents import HeuristicFootballAgent
from agentic_football.schema import ActionType, GameState, StrategyConfig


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


def test_heuristic_agent_returns_valid_command() -> None:
    agent = HeuristicFootballAgent("home-fwd1", StrategyConfig())
    result = agent.decide(sample_state())
    assert result.valid is True
    assert result.command.player_id == "home-fwd1"
    assert result.command.action in {ActionType.SHOOT, ActionType.PASS, ActionType.DRIBBLE}
    assert result.elapsed_ms < 20


def test_pivo_takes_direct_shot_from_finishing_window() -> None:
    state = sample_state()
    striker = next(player for player in state.players if player.id == "home-fwd2")
    striker.x = 72
    striker.y = 34
    state.ball.x = striker.x
    state.ball.y = striker.y
    state.ball.owner_player_id = striker.id
    for player in state.players:
        player.has_ball = player.id == striker.id

    result = HeuristicFootballAgent("home-fwd2", StrategyConfig()).decide(state)

    assert result.valid is True
    assert result.command.action == ActionType.SHOOT


def test_late_chase_midfielder_passes_when_outlet_is_much_better_than_shot() -> None:
    state = sample_state()
    state.time_seconds = 160
    midfielder = next(player for player in state.players if player.id == "home-mid")
    striker = next(player for player in state.players if player.id == "home-fwd2")
    midfielder.x = 47
    midfielder.y = 34
    striker.x = 78
    striker.y = 34
    state.ball.x = midfielder.x
    state.ball.y = midfielder.y
    state.ball.owner_player_id = midfielder.id
    for player in state.players:
        player.has_ball = player.id == midfielder.id
        if player.team == "away":
            player.x = 96
            player.y = 10 + len(player.id)

    result = HeuristicFootballAgent("home-mid", StrategyConfig()).decide(state)

    assert result.valid is True
    assert result.command.action == ActionType.PASS
    assert result.command.target_player_id == "home-fwd2"


def test_tired_chase_presser_does_not_press_at_fresh_edge_distance() -> None:
    def edge_state(stamina: float) -> GameState:
        state = sample_state()
        state.time_seconds = 140
        state.score.home = 0
        state.score.away = 1
        holder = next(player for player in state.players if player.id == "away-fwd1")
        holder.x = 40.0
        holder.y = 34.0
        state.ball.x = holder.x
        state.ball.y = holder.y
        state.ball.owner_player_id = holder.id
        for player in state.players:
            player.has_ball = player.id == holder.id
            if player.team == "home":
                player.stamina = stamina
        midfielder = next(player for player in state.players if player.id == "home-mid")
        midfielder.x = 31.5
        midfielder.y = 34.0
        defender = next(player for player in state.players if player.id == "home-def")
        defender.x = 8.0
        defender.y = 58.0
        striker = next(player for player in state.players if player.id == "home-fwd1")
        striker.x = 10.0
        striker.y = 8.0
        return state

    fresh = HeuristicFootballAgent("home-mid", StrategyConfig()).decide(edge_state(1.0)).command
    tired = HeuristicFootballAgent("home-mid", StrategyConfig()).decide(edge_state(0.30)).command

    assert fresh.action == ActionType.PRESS
    assert tired.action != ActionType.PRESS


def test_goalkeeper_claims_loose_ball_near_own_goal_instead_of_holding_line() -> None:
    state = sample_state()
    state.ball.owner_player_id = None
    state.ball.x = 97.0
    state.ball.y = 35.0
    state.ball.is_free = True
    for player in state.players:
        player.has_ball = False
    keeper = next(player for player in state.players if player.id == "away-gk")
    keeper.x = 99.0
    keeper.y = 34.0

    result = HeuristicFootballAgent("away-gk", StrategyConfig()).decide(state)

    assert result.valid is True
    assert result.command.action == ActionType.INTERCEPT
    assert result.command.rationale == "keeper claims loose ball"


def test_restart_taker_chooses_legal_pass_instead_of_dribble() -> None:
    state = sample_state()
    state.play_mode = "kickoff"
    state.ball.owner_player_id = "home-fwd1"
    for player in state.players:
        player.has_ball = player.id == "home-fwd1"

    taker = HeuristicFootballAgent("home-fwd1", StrategyConfig()).decide(state)
    opponent = HeuristicFootballAgent("away-fwd1", StrategyConfig()).decide(state)

    assert taker.valid is True
    assert taker.command.action == ActionType.PASS
    assert taker.command.target_player_id
    assert opponent.valid is True
    assert opponent.command.action == ActionType.HOLD


def test_protect_lead_does_not_force_low_value_long_shot() -> None:
    state = sample_state()
    state.time_seconds = 120
    state.score.home = 1
    state.score.away = 0
    holder = next(player for player in state.players if player.id == "home-fwd2")
    holder.x = 62.0
    holder.y = 34.0
    state.ball.x = holder.x
    state.ball.y = holder.y
    state.ball.owner_player_id = holder.id
    for player in state.players:
        player.has_ball = player.id == holder.id
        if player.team == "away":
            player.x = 96.0
            player.y = 10.0 + len(player.id)

    result = HeuristicFootballAgent(holder.id, StrategyConfig()).decide(state)

    assert result.valid is True
    assert result.command.action != ActionType.SHOOT
