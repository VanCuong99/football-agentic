# Workshop Runbook

## Before The Event

1. Create/verify an AWS account.
2. Confirm Bedrock model access for the workshop region.
3. Install Python 3.10+, AWS CLI and Kiro IDE.
4. Run the local baseline:

   ```bash
   python3 -m venv .venv
   source .venv/bin/activate
   python -m pip install -e ".[dev]"
   afc simulate --ticks 90 --seed 7
   afc benchmark --ticks 120
   ```

5. Keep `docs/event-requirements.md` open and update unknown official schema details when the starter kit arrives.

## AWS / AgentCore Switch

Use the local heuristic engine for fast tactical iteration. For workshop payloads, use the official adapter first because it returns the AWS sample-agent JSON array with uppercase `commandType`:

```bash
python -m pip install -e ".[aws,dev]"
export AFC_AGENT_ENGINE=heuristic
export AWS_REGION=<workshop-region>
export AFC_INVOCATION_TIMEOUT_SECONDS=1.0
afc-agentcore-official
```

After Bedrock credentials/model access are confirmed, switch only the engine/model:

```bash
export AFC_AGENT_ENGINE=strands
export AFC_BEDROCK_MODEL_ID=amazon.nova-micro-v1:0
export AWS_REGION=<workshop-region>
export AFC_INVOCATION_TIMEOUT_SECONDS=1.0
afc-agentcore-official
```

Keep `AFC_BEDROCK_MODEL_ID` aligned with the model access provided in the event account. Prefer a small/fast Bedrock model for per-tick decisions; move to a larger model only if it improves command quality without crossing the latency budget.

`python -m agentic_football.agentcore_app` is the internal/local direct-command wrapper; do not deploy it against the current AWS sample-agent contract unless the tournament runner explicitly expects lowercase internal commands.

## Official Sample-Agent Adapter

The AWS sample-agent repo uses a different tournament-facing wire format than the local simulator:

- AgentCore payload: `payload["prompt"]` as JSON string.
- Prompt fields: `teamId`, `myPlayers`, `gameState`.
- Player IDs: `0=GK`, `1=DEF`, `2=MID`, `3=FWD1`, `4=FWD2`.
- Coordinates: `x=-55..55`, `y=-35..35`.
- Command response: JSON array with uppercase `commandType`.

Use this official-compatible entrypoint when testing against workshop payloads:

```bash
python -m pip install -e ".[aws,dev]"
export AFC_AGENT_ENGINE=heuristic
afc-agentcore-official
```

Local smoke without AWS:

```bash
.venv/bin/python - <<'PY'
import json
from pathlib import Path
from agentic_football.agentcore_official_app import invoke

payload = json.loads(Path("docs/sample-official-invocation.json").read_text())
print(json.dumps(invoke(payload), indent=2))
PY
```

If the tournament UI asks for five separate AgentCore endpoints, generate per-position wrappers:

```bash
afc scaffold-official --output build/official-agentcore
cd build/official-agentcore
AWS_DEFAULT_REGION=<workshop-region> ./deploy-all.sh
```

## First 45 Minutes

- Run the official starter kit unchanged.
- Map the official payload into `GameState`.
- Map `AgentCommand` into the official response format.
- Deploy a baseline endpoint before tuning any strategy.

## Baseline Strategy

- Goalkeeper clears danger first, passes only when pressure is low.
- Defender holds rest shape and presses only when they are the nearest safe challenger with cover.
- Midfielder is the default outlet and half-space cover.
- Forward 1 creates between lines; Forward 2 is the far-post pivo/finisher.
- Current tuned local config uses safer passing, a normal defensive line, narrower support width and conservative risk. After adding Plan A/B/C/D switching, this outperformed the previous compact preset in local optimizer runs. Retune against the official match engine.

## Tactical Plans

- Plan A `CONTROL`: official 5-slot shape. Keep triangles, one rest defender, tempo outlet, inside creator and pivo outlet.
- Plan B `CHASE_GOAL`: higher pressure when trailing. Push the line, counterpress after loss and take earlier forward options.
- Plan C `PROTECT_LEAD`: compact block when leading. Block the centre, keep fixo plus midfielder/creator goal-side and recycle through safe outlets.
- Plan D `POWER_PLAY`: late trailing state. Goalkeeper becomes a fly keeper past halfway, forming a 1-2-2 house shape. Circulate, look for far-post overloads and counterpress immediately on turnover.

## Tuning Loop

1. Play a match.
2. Export or copy logs.
3. Check these failure modes:
   - malformed commands
   - p95 latency over 500ms
   - any timeout fallback
   - striker not shooting
   - defenders leaving the back line
   - goalkeeper passing into pressure
   - too many passive `hold` commands
4. Tune one or two knobs only.
5. If latency fails, switch to a faster model, reduce prompt/state size or remove tool calls before tactical tuning.
6. Replay.

## Suggested Event Timeline

- 1:00-1:30: setup, credentials, starter kit.
- 1:30-2:15: local baseline and first AgentCore deploy.
- 2:15-3:00: schema fixes, endpoint wiring, p95 latency check.
- 3:00-3:30: role prompts and fallback commands.
- 3:30-4:15: first matches, collect logs.
- 4:15-5:00: optimize strategy knobs and command mix.
- 5:00-5:30: finals, preserve best config and logs.
