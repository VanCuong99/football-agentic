# Verification Log

Last verified locally on 2026-07-10 after goal-line scoring, dead-ball restart phase, shot placement, goal-frame snapshots, full-time replay frame, broadcast-style timeline, per-player stamina readiness, and the second realism review loop.

## Commands

```bash
.venv/bin/python -m compileall -q src tests
.venv/bin/python -m pytest -q
.venv/bin/python -m pytest tests/test_simulation.py -q
.venv/bin/python -m pytest tests/test_replay.py -q
.venv/bin/python -m agentic_football simulate --ticks 90 --seed 7
PYTHONPATH=src .venv/bin/python -m agentic_football replay --ticks 90 --seed 31 --kickoff away --strategy config/team.json --output docs/replays/live-match-law8-seed-31.html
.venv/bin/python -m agentic_football scaffold-official --output /tmp/afc-official-scaffold-smoke
```

Official adapter smoke:

```bash
.venv/bin/python - <<'PY'
import json
from pathlib import Path
from agentic_football.agentcore_official_app import invoke

for path in ["docs/sample-official-invocation.json", "docs/sample-official-invocation-away.json"]:
    payload = json.loads(Path(path).read_text())
    print(path)
    print(json.dumps(invoke(payload), indent=2))
PY
```

## Results

- Compile check: passed.
- Test suite: 122 tests passed.
- Simulation tests: 46 tests passed.
- Replay tests: 8 tests passed.
- Official sample home payload returned uppercase `SHOOT` for `playerId=3`, `teamId=0`.
- Official sample away payload returned uppercase `MOVE_TO` for `playerId=3`, `teamId=1`.
- 90-tick local simulation seed 7: home 2 - 0 away, shots home 4 / away 1, 900 decisions, 0 invalid commands, 0 fallbacks, 0 timeout fallbacks, p95 agent latency 0.207ms.
- Simulation seed 7 final stamina: home avg 0.674/min 0.429, away avg 0.509/min 0.366, plus per-player `final_player_stamina`.
- 90-tick demo replay seed 31/kickoff away: 900 decisions, 0 invalid commands, 0 fallbacks, 0 timeout fallbacks, p95 agent latency 0.214ms.
- 2-match/10-tick benchmark smoke with `config/team.json`: 200 decisions, 0 invalid commands, 0 fallbacks, 0 timeout fallbacks, worst match p95 0.212ms, worst tick p95 0.225ms.
- Official scaffold smoke generated five agent folders and executable `deploy-all.sh`.
- Demo match replay: `docs/replays/live-match-law8-seed-31.html` (seed 31, kickoff away), final score home 1 - 2 away, shots home 5 / away 4, 900 decisions, 0 invalid/fallback/timeout, p95 0.214ms.
- Demo replay product metrics: center corridor ratio 0.489, final-third entries home 5 / away 5, possession frames home 33 / away 54 / loose 5, max ownerless stretch 1, ownerless non-free frames 0, pass events 34, turnover coverage 5, restart setup frames 5, live restart events 0, final whistle events 1, goal events 3, full-time frame present.

## Current Tactical Strategy

`config/team.json` uses the `safe_pass` strategy with the official five slots:

- `home-gk`: sweeper keeper.
- `home-def`: fixo cover and rest defender.
- `home-mid`: tempo ala / outlet.
- `home-fwd1`: inside creator.
- `home-fwd2`: far-post pivo.

Key knobs:

- press radius: 16.0
- defensive line: 31.0
- shoot score threshold: 0.58
- pass score threshold: 0.56
- risk tolerance: 0.34
- support width: 14.0

Local optimizer evidence is useful for prompt and fallback iteration only. Retune against the official AWS match engine when available.

## Tactical Coverage

- Plan A `CONTROL`: official 5-slot structure with one fixo, one tempo midfielder, inside creator and far-post pivo.
- Plan B `CHASE_GOAL`: trailing state with higher press and earlier forward actions.
- Plan C `PROTECT_LEAD`: compact block with fixo plus midfielder/creator goal-side.
- Plan D `POWER_PLAY`: late trailing state with goalkeeper moving past halfway as fly keeper.

## Adversarial Review Fixes

- Official adapter now maps AWS sample payloads: `payload["prompt"]`, `teamId`, `myPlayers`, `gameState`, official coordinates and uppercase command arrays.
- Ambiguous duplicated `agentId_3` and old `possessionPlayerId` possession are resolved with invocation team/control and proximity instead of defaulting home.
- Official wrapper has last-resort fallback behavior for malformed payloads and string team IDs.
- Strands structured output uses a draft command and then forces the active `player_id`, matching the AWS sample parser behavior.
- Local simulator now uses official roster IDs: `gk`, `def`, `mid`, `fwd1`, `fwd2`.
- `fwd1` and `fwd2` have distinct archetypes and shape targets: inside creator vs far-post pivo.
- Deploy scaffold creates five AgentCore folders, executable `deploy-all.sh`, staging directories, generated `.bedrock_agentcore.yaml`, AWS account lookup and `agentcore deploy --auto-update-on-conflict`.
- CLI benchmark now loads `config/team.json`, so strategy/archetype benchmarking matches the team that will be deployed.
- CLI `simulate`, `benchmark` and `replay` mirror the configured home strategy to away by default for competitive local review; pass `--away-strategy` to test against a different opponent.
- Duel protocol is enforced in heuristic behavior: no dribble into double pressure, and no tackle without cover unless own-goal danger is immediate.
- Stamina/fatigue remains stateful and per-player: high-intensity actions consume the acting player's stamina, low activity recovers only a small pressure-reduced amount, and goal resets preserve each player's stamina.
- Plan switching uses role/player readiness for power play and chase states; team avg/min is retained only as aggregate telemetry and prompt context.
- Law 8 kickoff/restart is explicit: initial kickoff and post-goal restart use `play_mode="kickoff"`, the conceding team restarts from center mark, all non-kickers reset into their own half, opponents stay at least 9.15m away until the ball is live, and stale commands from the scoring tick are discarded.
- Boundary restarts now use dead-ball phases (`goal_kick`, `corner`, `throw_in`) before the taker puts the ball live; non-taker commands are ignored during setup and nearby opponents are pushed outside the restart buffer.
- Goal-line resolution now distinguishes goals/own goals from goal kicks/corners using the actual goal mouth.
- Kickoff first action handling is covered: `pass` puts the ball live; `hold`, missing, `dribble`/`move`/`support` or invalid kickoff actions are converted away from time-wasting/self-carry into a first pass.
- Agent decisions receive deep-copy state snapshots, so an adversarial in-process agent cannot mutate authoritative `play_mode`, positions or ball ownership before simulator rule enforcement.
- Competitive replay guard added: fixed-seed matches must move the ball out of the center corridor, reach both attacking ends, produce dribbles and produce enough shots.
- Replay now includes product health checks, broadcast-style match stats, curated match timeline, pass/interception/turnover/clearance/restart/final-whistle events, goal-frame snapshots before kickoff reset, full-time frame, completed-tick command labeling, action glyphs, ball trails, owner halo and `?frame=<n>` screenshot support.
- GK loose-ball fix: dropped balls are marked free, GK has own-box claim radius, save/claim/receive actions are visible in replay, and ownerless/non-free states are flagged by product metrics.
- Updated live replay `docs/replays/live-match-law8-seed-31.html`: kickoff away, seed 31, final score home 1 - 2 away, 900 decisions, 0 invalid/fallback/timeout, p95 latency 0.214ms, shots home 5 / away 4, pass events 34, turnover coverage 5, restart setup frames 5, live restart events 0, 20 major timeline events.
- Latency guardrails track per-agent p95, tick p95 and timeout fallbacks separately.

## Subagent Review Status

- Review loop 1-5 fixed simulator fairness, power play exposure, invalid-result fallback bypass, double pressure, stale receiver commands and opponent-pass turnovers.
- Official-adapter review found Critical deploy scaffold and Important payload/roster/duel issues; these were fixed.
- Kickoff/restart adversarial review found High issues around pending kickoff enforcement, mutable state mutation and kickoff time-wasting, plus Medium issues around runtime use of the 9.15m constant and score ownership; these were fixed with regression tests.
- Final kickoff/restart re-review found no remaining Critical, High or Medium issues. Reviewer independently verified the previous simulation suite using `.venv`; current local suite is 122/122.
- Previous final adversarial review found no Critical or Important issues. Minor benchmark/config drift and stale README roster text were fixed.
- Current fixes are covered by regression tests and the full suite passes.
