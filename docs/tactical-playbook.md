# Tactical Playbook

This playbook keeps the LLM prompts and the offline heuristic simulator aligned. It is based on common futsal/5v5 concepts, not 11-a-side assumptions.

## References Used

- 5v5 diamond/rotation principles: balance between attack and defence, triangles, links between lines.
  Source: https://themastermindsite.com/2019/10/09/best-formations-for-5v5/
- 5v5 box principles: clearer defensive/attacking roles and more direct play.
  Source: https://themastermindsite.com/2019/10/09/best-formations-for-5v5/
- Futsal roles: pivo, ala, fixo, goleiro. These map better to 5v5 than classic football positions.
  Source: https://futsal.tech/en/base/position
- Power play / fly goalkeeper: goalkeeper joins attack as the fifth field player when trailing, creating overload but exposing an empty goal.
  Sources: https://futsal.tech/en/special/pp and https://www.fifatrainingcentre.com/en/game/tournaments/fifa-futsal-world-cup/attacking-power-play.php

## Plan A: CONTROL

Default state when level or early in the match.

- Shape: official 5-slot structure: goalkeeper, one fixo, one tempo midfielder, inside creator, far-post pivo.
- Goalkeeper: distribute safely and cover behind the defence.
- Defender: stay goal-side as the rest defender unless cover is explicit.
- Midfielder: connect the fixo to both forwards and cover half-spaces after loss.
- Forward 1: inside creator between lines, combine quickly and create central shots.
- Forward 2: pivo, receive under pressure, lay off, turn or attack far post.
- Decision bias: clean pass, support angle, shoot only when lane/pressure are favorable.

## Plan B: CHASE_GOAL

Activated when trailing after the opening phase.

- Shape: higher 3-1/2-1-1 pressure.
- Push defensive line up.
- Counterpress with one assigned primary presser; cover player blocks the passing lane.
- Allow earlier shots and forward passes.
- Keep one rest defender; do not become full power play yet.

## Plan C: PROTECT_LEAD

Activated when leading after the opening phase or leading by multiple goals.

- Shape: compact block with fixo plus midfielder/creator goal-side.
- Block central lanes first.
- Keep at least two non-goalkeeper players goal-side when pressure rises.
- Use goalkeeper, defender and midfielder as safe outlets.
- Prefer active keep-away: recycle, switch to the weak side, or dribble into an attacking corner.
- Avoid static HOLD under pressure; the simulator penalizes repeated holds.
- Shoot only when the chance is clearly high quality.

## Plan D: POWER_PLAY

Activated only when trailing late, possession is secure, the ball is already advanced into the attacking third, and team stamina is high enough to recover on turnover.

- Shape: 1-2-2 house with fly goalkeeper as deepest attacker past halfway.
- Circulate patiently rather than forcing the first shot.
- Look for far-post passes, central overloads and quick weak-side switches.
- If possession is lost, goalkeeper recovers immediately unless possession is secure in the attacking third.
- Keep one fixo/rest defender behind the fly goalkeeper and behind the ball-side counter channel.
- High upside, high risk: only use because score/time requires it.

## Tactical Context

Each agent receives a compact state that includes:

- active plan and plan reason
- possession phase and ball zone
- own danger score and possession security
- top pass options
- primary presser, cover player and rest defender
- far-post runner
- team average stamina and individual stamina band
- duel context: ball-carrier pressure, loose-ball race, defensive challenge, cover availability and recommended duel bias

This keeps prompt instructions aligned with fields the LLM can actually inspect.

## Duel / 50-50 Protocol

Agents now receive explicit duel instructions instead of relying only on generic pressure wording.

- Ball carrier under close pressure: release early through pass, clear, layoff or protected dribble; do not hold still.
- Loose ball: primary presser can intercept/tackle if close and covered; second player covers the next ball.
- Non-primary players: do not swarm; mark receivers, block lanes or move to cover.
- No cover behind the challenger: contain and delay unless own goal danger is immediate.
- Double pressure against us: release or clear rather than dribbling into the trap.
- Low stamina: avoid high-speed duels unless the opponent is about to shoot or break through.
- Missing rest defender or cover player makes a failed duel more costly than a delayed attack.

## Stamina Model

Stamina is treated as a real tactical resource, not a cosmetic field.

- Movement consumes stamina by distance and action intensity.
- `press`, `intercept`, `dribble`, and `tackle` are intentionally more expensive than shape movement or support runs.
- `hold`, low-movement shape actions, and low-pressure passes can recover small amounts of stamina; recovery is reduced by pressure.
- Low stamina reduces effective movement distance, tackle success, shot/pass quality, carry security, pressure threat, and passing-lane threat.
- Team average stamina can suppress late power play when the squad is too tired to recover safely.
- Goal resets preserve each player's stamina, so scoring or conceding does not create fake recovery.
- Double-press pressure is aggregated from multiple nearby opponents, so two-player traps are more dangerous than one isolated presser.

## Player Archetypes

- `sweeper_keeper`: inspired by Manuel Neuer and futsal goleiros. Distribute fast, cover depth, recover on turnover.
- `fixo_cover`: inspired by Franco Baresi and Paolo Maldini. Organize the block, time tackles, protect central counters.
- `tempo_ala`: inspired by Xavi and Andres Iniesta. Create triangles, pause/switch tempo and find third-man passes.
- `inside_creator`: inspired by Lionel Messi and Johan Cruyff. Receive between lines, combine quickly and attack central gaps only with cover.
- `far_post_pivo`: inspired by Cristiano Ronaldo's box movement and Falcao's futsal creativity. Pin, lay off, attack far post.

These archetypes affect simulator behavior directly: shape targets, pass preferences, pressing restraint, pivo layoffs, inside-creator support lanes, late emergency shots, and far-post runs are encoded in the heuristic agent and tactical helpers rather than living only in prompt text.
