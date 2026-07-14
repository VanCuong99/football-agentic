# Agentic Football Cup Base

Offline-first base project for building and tuning a 5-agent football squad before the AWS Agentic Football Cup workshop.

The project gives you:

- A strict command schema for player actions.
- Five role-based agents per team matching the official slots: goalkeeper, defender, midfielder, forward 1 and forward 2.
- A local 5v5 simulator with 2-second ticks, validation, latency metrics, goals, shots, passes and action distribution.
- A stamina/fatigue model where high-intensity actions consume more energy, tired players slow down, and low-activity shape play can recover energy.
- A hard latency guard: slow agent decisions fall back to `hold` inside the tick budget and are reported as timeout fallbacks.
- A benchmark command for repeated local matches and a small optimizer that pits strategy presets against a baseline.
- HTML replay generation with match stats, timeline events, stamina readiness, ball trails, goal snapshots, restart events and product health checks.
- A futsal-inspired tactical playbook with Plan A/B/C/D switching for control, comeback, lead protection and fly-goalkeeper power play.
- Tactical archetypes inspired by elite football/futsal patterns, with code-level positioning and decision bias: sweeper keeper, fixo cover, tempo ala, inside creator and far-post pivo.
- Adversarial verification scenarios for power-play recovery, anti-swarm pressing and kickoff fairness.
- Optimizer matrix output with worst-case opponent reporting.
- Canonical event command surface: `pass`, `shoot`, `dribble`, `press`, `mark`, `intercept`, `tackle`, `clear`, `move`, `support`, `hold`.
- A local `/invocations` HTTP endpoint that mirrors the AgentCore-style payload flow.
- Official sample-agent compatibility for `payload["prompt"]`, official roster/player IDs, uppercase response command arrays and per-position AgentCore deployment scaffolds.
- Optional Strands/Bedrock/AgentCore integration points without making AWS credentials required for local practice.

## Quick Start

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -e ".[dev]"
python -m agentic_football simulate --ticks 90 --seed 7
python -m agentic_football benchmark --ticks 120 --matches 5 --seed 7
python -m agentic_football replay --ticks 90 --seed 31 --kickoff away --output docs/replays/live-match-law8-seed-31.html
python -m agentic_football optimize --trials 10 --ticks 90
pytest
```

After install, you can also use the console command:

```bash
afc simulate --ticks 90 --seed 7
afc benchmark --ticks 120
afc replay --ticks 90 --seed 31 --kickoff away
afc scaffold-official --output build/official-agentcore
```

## Local Invocation Server

Run a local endpoint that accepts a single player decision payload:

```bash
python -m agentic_football.server --port 8080
```

Then call:

```bash
curl -s http://localhost:8080/invocations \
  -H "content-type: application/json" \
  -d @docs/sample-invocation.json
```

## Team Review Docs

- `docs/team-review.html`: single-page architecture, strategy, runtime, deploy and simulation review for the team.
- `docs/team-review.md`: markdown version of the same review.
- `docs/verification.md`: latest local verification commands, results and adversarial review notes.
- `docs/official-compatibility.md`: official sample-agent payload and command compatibility notes.
- `docs/workshop-runbook.md`: event-day setup, simulation, deployment and fallback checklist.
- `docs/replays/`: saved HTML replays and screenshots for review.
- `agent.md`: current agent/dev usage guide and checklist.

## AWS / Strands / AgentCore Path

The public Agentic Football Cup material calls for this stack:

- Python 3.10+.
- Amazon Bedrock foundation models.
- Amazon Bedrock AgentCore managed runtime.
- Strands Agents SDK for Python.
- Structured output through Pydantic models.
- Five deployed agents receiving the full game state every 2-second tick and returning one of the 11 football commands.
- A 500ms target decision latency, with a 1-second hard fallback guard for workshop mode.
- Official sample-agent compatibility through `agentic_football.official_adapter`: `payload["prompt"]` JSON, `teamId`, `myPlayers`, `gameState`, `x=-55..55`, `y=-35..35`, and uppercase command arrays.

The current integration follows the Strands pattern of `Agent`, `BedrockModel`, a system prompt per role/plan, and structured output from a draft command schema. The adapter forces the active `player_id` after parsing, matching the AWS sample parser's team/player injection behavior. When the workshop starter kit changes, update only these surfaces first:

1. `src/agentic_football/schema.py` if the official command enum differs.
2. `src/agentic_football/official_adapter.py` if the official payload shape differs.
3. `src/agentic_football/strands_adapter.py` if the recommended model or invocation pattern differs.

Install optional AWS dependencies only when needed:

```bash
python -m pip install -e ".[aws]"
export AFC_AGENT_ENGINE=strands
export AFC_RESPONSE_MODE=command
export AFC_BEDROCK_MODEL_ID=amazon.nova-micro-v1:0
export AWS_REGION=<workshop-region>
afc-agentcore-official
```

For the current AWS sample-agent wire format:

```bash
python -m pip install -e ".[aws]"
export AFC_AGENT_ENGINE=heuristic
afc-agentcore-official
```

If the tournament UI requires five separately registered endpoints, generate the official-compatible AgentCore folders:

```bash
afc scaffold-official --output build/official-agentcore
cd build/official-agentcore
AWS_DEFAULT_REGION=<workshop-region> ./deploy-all.sh
```

The scaffold creates one folder per official slot (`ai-gk`, `ai-def`, `ai-mid`, `ai-fwd1`, `ai-fwd2`), stages the shared package into each deployment, resolves the AWS account with `aws sts get-caller-identity`, and runs `agentcore deploy --auto-update-on-conflict`.

Useful runtime knobs:

- `AFC_AGENT_ENGINE=heuristic|hybrid|strands`
- `AFC_BEDROCK_MODEL_ID=<bedrock-model-id>`
- `AFC_INVOCATION_TIMEOUT_SECONDS=1.0`
- `AFC_MODEL_TEMPERATURE=<float>` if the selected Bedrock model wrapper supports it

## Verification

Run the core local parity checks before committing strategy, simulator or adapter changes:

```bash
python -m compileall -q src tests
pytest
python -m agentic_football simulate --ticks 90 --seed 7 --strategy config/team.json
python -m agentic_football benchmark --ticks 120 --matches 5 --strategy config/team.json
python -m agentic_football replay --ticks 30 --seed 7 --strategy config/team.json --output docs/replays/smoke.html
```

When changing the official adapter, also smoke both sample payloads:

```bash
python - <<'PY'
import json
from pathlib import Path
from agentic_football.agentcore_official_app import invoke

for path in ["docs/sample-official-invocation.json", "docs/sample-official-invocation-away.json"]:
    payload = json.loads(Path(path).read_text())
    print(path, json.dumps(invoke(payload), indent=2))
PY
```

See `docs/verification.md` for the latest recorded results.

## Project Layout

```text
config/team.json                         Team roles and strategy knobs
docs/event-requirements.md               Requirements distilled from public event docs
docs/tactical-playbook.md                Futsal-inspired Plan A/B/C/D strategy model
docs/workshop-runbook.md                 Practical execution plan for the event day
docs/official-compatibility.md           Official sample-agent compatibility notes
docs/verification.md                     Local verification log
docs/replays/                            Generated HTML match replays and snapshots
src/agentic_football/schema.py           Pydantic game-state and command schema
src/agentic_football/agents.py           Heuristic 5-agent squad
src/agentic_football/simulator.py        Offline 5v5 simulator
src/agentic_football/optimizer.py        Strategy preset search
src/agentic_football/replay.py           HTML replay generator and replay metrics
src/agentic_football/server.py           Local invocation endpoint
src/agentic_football/agentcore_app.py    Optional local lowercase-command AgentCore wrapper
src/agentic_football/agentcore_official_app.py Official sample-agent AgentCore wrapper
src/agentic_football/official_adapter.py Official payload/command adapter
src/agentic_football/official_scaffold.py Five-endpoint AgentCore scaffold generator
src/agentic_football/strands_adapter.py  Optional Strands structured-output adapter
```
