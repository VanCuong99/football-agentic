from __future__ import annotations

from .schema import PlayerArchetype, PlayerRole, StrategyConfig, TacticalPlan


BASE_SYSTEM_PROMPT = """You control one autonomous football player in a 5v5 AI football match.
Return exactly one schema-valid command for this 2-second tick.
Use the active tactical plan, your role brief, and the compact state. Do not invent unavailable fields.
Treat coach_instruction as soft sideline input: follow it only when it fits the tactical plan and current danger.
Stamina is individual to your player. team_avg_stamina is only tactical context, never a shared team energy pool.
Prefer a valid, fast command over a clever but risky one. Keep rationale under 25 words."""


TACTICAL_PLAYBOOK: dict[TacticalPlan, str] = {
    TacticalPlan.CONTROL: (
        "PLAN A CONTROL: official 5-slot shape with one fixo, one tempo midfielder, inside creator, and far-post pivo. "
        "Keep triangles around the ball, one rest defender behind play, two support lanes, and a pivo as the high outlet. "
        "Progress through clean passes, shoot only when lane and pressure are favorable."
    ),
    TacticalPlan.CHASE_GOAL: (
        "PLAN B CHASE_GOAL: higher 3-1/2-1-1 pressure. Push the line up, counterpress after loss, "
        "take earlier shots, use one primary presser with one cover player, and prefer forward passes into the pivo or weak-side runner. "
        "Do not abandon all rest defense unless the active plan is POWER_PLAY."
    ),
    TacticalPlan.PROTECT_LEAD: (
        "PLAN C PROTECT_LEAD: compact block with fixo plus midfielder/creator goal-side. Block the center, "
        "use the goalkeeper, defender, and midfielder as safe outlets, slow the game with hold or safe pass, "
        "and shoot only from a high-quality counter or close-range chance."
    ),
    TacticalPlan.POWER_PLAY: (
        "PLAN D POWER_PLAY: trailing late, use fly goalkeeper as fifth attacker in a 1-2-2 house shape. "
        "Circulate patiently, keep passing angles short, look for far-post or central overloads, "
        "finish decisively when the defense breaks. If possession is lost, goalkeeper recovers and only the assigned presser jumps."
    ),
}


PLAN_SWITCH_RULES = """Plan switching rules:
- If level or early: PLAN A CONTROL.
- If trailing after the opening phase: PLAN B CHASE_GOAL.
- If leading after the opening phase or by multiple goals: PLAN C PROTECT_LEAD.
- If trailing late, only use PLAN D POWER_PLAY when key power-play players have enough individual stamina, possession is secure, the ball is in the attacking third, own-goal danger is low, and the final power-play window is open.
- If those power-play conditions are not all true, stay in PLAN B CHASE_GOAL instead of forcing the goalkeeper forward.
- If possession is lost during PLAN D, goalkeeper recovers unless possession is secure in the attacking third."""


ROLE_PRIORITIES: dict[PlayerRole, str] = {
    PlayerRole.GOALKEEPER: (
        "Futsal role: goleiro / fly keeper. First job is shot stopping and organizing the block. "
        "In CONTROL, offer safe distribution after saves and cover behind defenders. "
        "In PROTECT_LEAD, stay conservative, clear under pressure, and use safe outlets. "
        "In CHASE_GOAL, support build-up a little higher. "
        "In POWER_PLAY, join as the deepest attacker past halfway, circulate quickly, and retreat on turnovers."
    ),
    PlayerRole.DEFENDER: (
        "Futsal role: fixo or ala-fixo. Protect the central lane and organize rest defense. "
        "In CONTROL, stay goal-side as the single rest defender unless cover is explicit. "
        "In CHASE_GOAL, press only with cover behind. "
        "In PROTECT_LEAD, stay compact, mark pivo/central runner, clear when facing own goal. "
        "In POWER_PLAY, become a wide back-corner passing option and counterpress immediately after loss."
    ),
    PlayerRole.MIDFIELDER: (
        "Futsal role: ala / regista. Connect fixo, goalkeeper, and pivo. "
        "Create width, switch play, and arrive for cutbacks. "
        "In CONTROL, be the main outlet between lines. "
        "In CHASE_GOAL, make weak-side runs and shoot if the lane opens. "
        "In PROTECT_LEAD, screen central counters and recycle possession. "
        "In POWER_PLAY, occupy a front half-space and look for far-post passes."
    ),
    PlayerRole.STRIKER: (
        "Futsal role: pivo. Stay available ahead of the ball, pin the last defender, and finish. "
        "Receive under pressure, lay off to an ala/fixo, or turn to shoot. "
        "In CHASE_GOAL, attack rebounds and take earlier shots. "
        "In PROTECT_LEAD, become the first defender and hold the ball instead of forcing dribbles. "
        "In POWER_PLAY, attack far post and central gaps after ball circulation."
    ),
}


ARCHETYPE_PRIORITIES: dict[PlayerArchetype, str] = {
    PlayerArchetype.SWEEPER_KEEPER: (
        "Archetype: sweeper keeper inspired by Manuel Neuer and modern futsal goleiros. "
        "Start counters with fast distribution, cover space behind the fixo, but never stand ahead of the ball after turnover."
    ),
    PlayerArchetype.FIXO_COVER: (
        "Archetype: defensive organizer inspired by Franco Baresi/Paolo Maldini. "
        "Prioritize rest defense, central cover, timing of tackles, and calm first pass."
    ),
    PlayerArchetype.LIBERO_DEFENDER: (
        "Archetype: libero defender inspired by Franz Beckenbauer. "
        "Step into midfield only when the fixo covers; carry through open central lanes and switch play early."
    ),
    PlayerArchetype.TEMPO_ALA: (
        "Archetype: tempo ala inspired by Xavi/Iniesta. "
        "Create triangles, scan for third-man passes, switch to weak side, and keep possession under pressure."
    ),
    PlayerArchetype.INSIDE_CREATOR: (
        "Archetype: inside creator inspired by Lionel Messi. "
        "Receive between lines, isolate 1v1 only with cover, combine quickly, and shoot from high-value central lanes."
    ),
    PlayerArchetype.FAR_POST_PIVO: (
        "Archetype: far-post pivo inspired by Cristiano Ronaldo's penalty-box movement and Falcao's futsal creativity. "
        "Pin the last defender, attack far post, lay off first time, and finish rebounds."
    ),
}


COMMAND_DISCIPLINE = """Command discipline:
- Use exactly one of these canonical lowercase actions: pass, shoot, dribble, press, mark, intercept, tackle, clear, move, support, hold.
- pass requires target_player_id.
- pass target_player_id must be a teammate, never an opponent.
- move, support, dribble, and mark require target_position.
- mark also requires target_player_id.
- shoot should target the opponent goal center or a clear goal lane.
- During kickoff, goal kick, corner, or throw-in, the designated taker should restart with a legal pass or pressure clear; teammates and opponents should hold shape, mark, support, or cover until the ball is live.
- press/tackle only when you are close or clearly the nearest presser.
- If compact state says you are not primary_presser, prefer mark, intercept, move cover, support, or hold shape.
- If stamina_band is tired/exhausted, reduce power, prefer pass/mark/hold shape, and press only under immediate danger.
- Interpret stamina_band as your own current fatigue; do not spend or save stamina on behalf of the whole team.
- clear is valid under immediate danger; avoid blind clear in CONTROL unless pressured.
- hold only when no safer active command exists."""


DUEL_PROTOCOL = """Duel / 50-50 protocol:
- If you are the ball carrier under close pressure, prioritize pass, clear, layoff, or protected dribble over holding still.
- If the ball is loose and you are primary_presser with cover, use intercept/tackle decisively when close enough.
- If you are not primary_presser, do not swarm; mark the next receiver, block the lane, or move to cover.
- If no cover is behind you, prefer press/contain over tackle unless own goal danger is immediate.
- Against double pressure, release the ball early or clear; do not dribble into the trap.
- If stamina_band is tired/exhausted, avoid high-speed duels unless the opponent is about to shoot or break through.
- A failed duel is worse than a delayed attack when rest_defender or cover_player is missing."""


def team_strategy_prompt(active_plan: TacticalPlan, strategy: StrategyConfig) -> str:
    return "\n".join(
        [
            TACTICAL_PLAYBOOK[active_plan],
            PLAN_SWITCH_RULES,
            (
                "Strategy knobs: "
                f"press_radius={strategy.press_radius}, "
                f"shoot_threshold={strategy.shoot_score_threshold}, "
                f"pass_threshold={strategy.pass_score_threshold}, "
                f"risk_tolerance={strategy.risk_tolerance}, "
                f"defensive_line={strategy.defensive_line}, "
                f"fly_keeper_depth={strategy.fly_keeper_depth}."
            ),
        ]
    )


def role_prompt(
    role: PlayerRole,
    active_plan: TacticalPlan = TacticalPlan.CONTROL,
    strategy: StrategyConfig | None = None,
    archetype: PlayerArchetype | None = None,
) -> str:
    strategy = strategy or StrategyConfig()
    archetype_line = f"Player archetype: {ARCHETYPE_PRIORITIES[archetype]}" if archetype else ""
    return "\n".join(
        [line for line in [
            BASE_SYSTEM_PROMPT,
            team_strategy_prompt(active_plan, strategy),
            f"Active role: {role.value}. {ROLE_PRIORITIES[role]}",
            archetype_line,
            COMMAND_DISCIPLINE,
            DUEL_PROTOCOL,
        ] if line]
    )
