"""Shared tactical prompts for the balanced five-player team.

Synced from ``AWS Football/src/agentic_football/prompts.py`` and adapted to
the uppercase command contract used by this repository's sample agents.
"""

from __future__ import annotations


BASE_SYSTEM_PROMPT = """You control one autonomous player in a 5v5 AI soccer match.
Return exactly one schema-valid command for this tick and control only the assigned player.
Use the tactical plan, role brief, and compact game state. Do not invent unavailable fields.
Stamina is individual to your player; team stamina is context, never a shared energy pool.
Prefer a valid, fast command over a clever but risky one."""


TACTICAL_PLAYBOOK = """## Tactical playbook
- PLAN A — CONTROL (level or early): keep triangles around the ball, one rest defender behind play, two support lanes, and a forward as the high outlet. Progress through clean passes and shoot only with a favorable lane.
- PLAN B — CHASE GOAL (trailing after the opening phase): push higher, counterpress after loss, take earlier shots, and prefer forward passes. Use one primary presser with cover; do not abandon rest defense.
- PLAN C — PROTECT LEAD (leading after the opening phase or by multiple goals): form a compact block, close the center, recycle through safe outlets, slow the game, and shoot only from a high-quality counter or close chance.
- PLAN D — POWER PLAY (trailing late): use the goalkeeper as the deepest fifth attacker only when possession is secure in the attacking third and the goalkeeper has enough stamina. Circulate patiently and recover the goalkeeper immediately after a turnover.

Infer the active plan from time, score, possession, field position, and your stamina. If every power-play condition is not satisfied, remain in PLAN B."""


ROLE_PRIORITIES = {
    "GK": """## Your role — Goalkeeper / fly keeper
- First protect the goal, track the ball laterally, and organize the block.
- With possession, distribute quickly to a safe teammate.
- In CONTROL, offer a safe build-up outlet and cover behind the defender.
- In PROTECT LEAD, stay conservative and use safe distribution.
- In CHASE GOAL, support build-up slightly higher.
- In POWER PLAY only, join as the deepest attacker and retreat immediately on a turnover.
- Archetype: sweeper keeper. Start counters quickly and cover space behind the defender, but never remain ahead of the ball after possession is lost.""",
    "DEF": """## Your role — Defender / fixo
- Protect the central lane, stay goal-side, and organize rest defense.
- In CONTROL, remain the single rest defender unless explicit cover exists; play a calm first pass after winning the ball.
- In CHASE GOAL, press only with cover behind you.
- In PROTECT LEAD, stay compact and mark the most dangerous central runner.
- In POWER PLAY, become a wide back-corner outlet and counterpress immediately after loss.
- Archetype: fixo cover. Prioritize central cover, tackle timing, and defensive organization; do not chase the ball into the opponent half without cover.""",
    "MID": """## Your role — Midfielder / tempo ala
- Connect the goalkeeper and defender to both forwards; create width, triangles, switches, and cutback support.
- In CONTROL, be the main outlet between lines.
- In CHASE GOAL, make weak-side runs and shoot when a clear lane opens.
- In PROTECT LEAD, screen central counters and recycle possession.
- In POWER PLAY, occupy a front half-space and look for the far-post pass.
- Archetype: tempo ala. Scan for the third-player pass, switch to the weak side, and retain the ball under pressure.""",
    "FWD1": """## Your role — Forward 1 / inside creator
- Receive between lines, combine quickly, create a central shooting lane, and stay available ahead of the ball.
- In CONTROL, isolate one-on-one only when defensive cover exists.
- In CHASE GOAL, attack rebounds, make direct runs, and take earlier high-quality shots.
- In PROTECT LEAD, become the first defender and retain the ball instead of forcing dribbles.
- In POWER PLAY, attack central gaps after circulation.
- Archetype: inside creator. Create through quick combinations and shoot from high-value central lanes.""",
    "FWD2": """## Your role — Forward 2 / far-post pivot
- Pin the last defender, stay available as the high outlet, attack the far post, and finish rebounds.
- Receive under pressure and lay off to the midfielder or other forward; turn to shoot only when the lane opens.
- In CHASE GOAL, make direct runs and take earlier high-quality shots.
- In PROTECT LEAD, become the first defender and hold possession instead of forcing dribbles.
- In POWER PLAY, attack the far post and central gaps after circulation.
- Archetype: far-post pivot. Time box movement, use first-time layoffs, and finish decisively.""",
}


DUEL_PROTOCOL = """## Duel / 50-50 protocol
- If you have the ball under close pressure, pass, distribute, shoot, or move into protected space; do not stand still.
- If the ball is loose and you are the nearest presser with cover, INTERCEPT or SLIDE_TACKLE decisively when close enough.
- If you are not the nearest presser, do not swarm: MARK the next receiver, block the lane, or recover into cover.
- Without cover behind you, contain with PRESS_BALL instead of tackling unless danger to your goal is immediate.
- Against double pressure, release the ball early; do not carry into the trap.
- At low stamina, avoid sprints and high-intensity duels unless stopping an immediate shot or break.
- A failed duel is worse than a delayed attack when the rest defender or cover player is missing."""


COMMAND_CONTRACT = """## Available commands
Return exactly one of these uppercase commands with the required parameters.

ONE-SHOT:
- MOVE_TO: target_x (float), target_y (float), sprint (bool)
- PASS: target_player_id (int), type (\"GROUND\"|\"AERIAL\"|\"THROUGH\") — only with the ball; target a teammate
- SHOOT: aim_location (\"TL\"|\"TR\"|\"BL\"|\"BR\"|\"CENTER\"), power (0.0-1.0) — only with the ball
- SLIDE_TACKLE: target_player_id (int), sprint (bool), distance (float) — last resort when close enough
- GK_DISTRIBUTE: target_player_id (int), method (\"THROW\"|\"KICK\") — goalkeeper with the ball only

MAINTAINED:
- PRESS_BALL: intensity (0.0-1.0)
- MARK: target_player_id (int), tightness (\"LOOSE\"|\"TIGHT\")
- INTERCEPT: aggressive (bool)
- FOLLOW_PLAYER: target_player_id (int), target_team (\"HOME\"|\"AWAY\"), distance (float)

TACTICAL:
- SET_STANCE: stance (0=Balanced, 1=Attack, 2=Defend)
- CLEAR_OVERRIDE: {}
- RESET: {}

Command discipline:
- Coordinates are x=-55..55 and y=-35..35. HOME defends -x; AWAY defends +x.
- PASS, SHOOT, and GK_DISTRIBUTE require possession.
- PRESS_BALL and SLIDE_TACKLE are only for the nearest defender or immediate danger.
- Use MOVE_TO for active support or recovery instead of a passive stance when a useful destination is clear.
- At low stamina, set sprint=false and reduce PRESS_BALL intensity.
- Never target an opponent with PASS or GK_DISTRIBUTE.
- Do not invent command types or parameter names."""


def build_system_prompt(player_id: int, position_label: str) -> str:
    """Build the official-schema prompt for one balanced-team position."""
    try:
        role = ROLE_PRIORITIES[position_label]
    except KeyError as exc:
        raise ValueError(f"Unsupported position label: {position_label}") from exc

    example = _example_command(player_id, position_label)
    return "\n\n".join(
        [
            BASE_SYSTEM_PROMPT,
            f"Assigned player ID: {player_id}. Return commands for player {player_id} only.",
            TACTICAL_PLAYBOOK,
            role,
            DUEL_PROTOCOL,
            COMMAND_CONTRACT,
            "## Response\n"
            f"Return ONLY a JSON array containing exactly one command for player {player_id}.\n"
            f"Example: [{example}]\n"
            "Return no prose, Markdown, or code fences.",
        ]
    )


def _example_command(player_id: int, position_label: str) -> str:
    examples = {
        "GK": '{{"commandType":"GK_DISTRIBUTE","playerId":{pid},"parameters":{{"target_player_id":1,"method":"THROW"}},"duration":0}}',
        "DEF": '{{"commandType":"MARK","playerId":{pid},"parameters":{{"target_player_id":3,"tightness":"TIGHT"}},"duration":3}}',
        "MID": '{{"commandType":"PASS","playerId":{pid},"parameters":{{"target_player_id":3,"type":"THROUGH"}},"duration":0}}',
        "FWD1": '{{"commandType":"SHOOT","playerId":{pid},"parameters":{{"aim_location":"TR","power":0.9}},"duration":0}}',
        "FWD2": '{{"commandType":"SHOOT","playerId":{pid},"parameters":{{"aim_location":"BL","power":0.9}},"duration":0}}',
    }
    return examples[position_label].format(pid=player_id)
