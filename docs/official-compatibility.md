# Official Workshop Compatibility

This project keeps its richer local simulator, but now includes an adapter for the AWS sample-agent contract from `aws-samples/sample-ai-possibilities/agentic-football-sample-agents`.

## Official Contract Observed

- Runtime: five per-position Bedrock AgentCore agents.
- Stack: Strands Agents SDK, Bedrock `BedrockModel`, Bedrock AgentCore Runtime.
- Player IDs: `0` goalkeeper, `1` defender, `2` midfielder, `3` forward 1, `4` forward 2.
- Payload: AgentCore `payload["prompt"]` is a JSON string containing `teamId`, `myPlayers`, and `gameState`.
- Field coordinates: `x` roughly `-55..55`, `y` roughly `-35..35`.
- Team 0 defends negative x and attacks positive x. Team 1 mirrors this.
- Response: JSON array with exactly one command for the controlled player.

## Official Command Surface

One-shot:

- `MOVE_TO`: `target_x`, `target_y`, `sprint`
- `PASS`: `target_player_id`, `type`
- `SHOOT`: `aim_location`, `power`
- `SLIDE_TACKLE`: `target_player_id`, `sprint`, `distance`
- `GK_DISTRIBUTE`: `target_player_id`, `method`

Maintained:

- `PRESS_BALL`: `intensity`
- `MARK`: `target_player_id`, `tightness`
- `INTERCEPT`: `aggressive`
- `FOLLOW_PLAYER`: `target_player_id`, `target_team`, `distance`

Tactical:

- `SET_STANCE`: `stance`
- `CLEAR_OVERRIDE`: `{}`
- `RESET`: `{}`

## Local-To-Official Mapping

The adapter in `src/agentic_football/official_adapter.py` maps the local tactical command model to official commands:

| Local action | Official command |
| --- | --- |
| `move`, `support`, `dribble` | `MOVE_TO` |
| `pass` | `PASS` |
| `shoot` | `SHOOT` |
| `press` | `PRESS_BALL` |
| `mark` | `MARK` |
| `intercept` | `INTERCEPT` |
| `tackle` | `SLIDE_TACKLE` |
| `clear` | `SHOOT` with high power toward center, used as a clearance surrogate |
| `hold` | `SET_STANCE` |

## Running The Official Adapter

```bash
python -m pip install -e ".[aws,dev]"
export AFC_AGENT_ENGINE=heuristic
afc-agentcore-official
```

The same entrypoint can run with `AFC_AGENT_ENGINE=strands` after Bedrock credentials and model access are available.

For a local smoke payload, use:

```bash
.venv/bin/python - <<'PY'
import json
from pathlib import Path
from agentic_football.agentcore_official_app import invoke

payload = json.loads(Path("docs/sample-official-invocation.json").read_text())
print(json.dumps(invoke(payload), indent=2))
PY
```

## Five-Endpoint Scaffold

If the tournament UI requires five endpoint ARNs instead of one player-router endpoint, generate thin per-position wrappers:

```bash
afc scaffold-official --output build/official-agentcore
cd build/official-agentcore
AWS_DEFAULT_REGION=us-east-1 ./deploy-all.sh
```

The generated folders mirror the AWS sample layout:

```text
ai-gk/
ai-def/
ai-mid/
ai-fwd1/
ai-fwd2/
```

Each wrapper forces its own `myPlayers` value and then calls the shared official adapter. This avoids duplicating strategy logic across five code copies. The generated `deploy-all.sh` stages each agent, fills `.bedrock_agentcore.yaml` from the template using `AWS_ACCOUNT_ID` and `AWS_DEFAULT_REGION`, then runs `agentcore deploy --auto-update-on-conflict`.

## Known Alignment Notes

- The local simulator still uses an internal 0..105 / 0..68 pitch and richer lowercase tactical actions; the official adapter translates coordinates and command names.
- The local simulator now mirrors the official five-player roster: `GK/DEF/MID/FWD1/FWD2`.
- Official deployment may still require last-mile config changes for AWS account, region, IAM, and any tournament-provided endpoint registration format.
