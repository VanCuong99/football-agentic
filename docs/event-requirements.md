# Agentic Football Cup Requirements

This project is based on the public AWS/Strands event material and the current AWS sample-agent repository.

## Hard Requirements

- Build a deployed agentic system, not only a visual demo.
- A team has five autonomous AI agents.
- Agents decide without human input after the match starts.
- The game loop provides state roughly every two seconds.
- Each agent must return a valid football command quickly enough for the tick budget.
- Public event material describes 11 football verbs, but the current AWS sample agents use official command types: `MOVE_TO`, `PASS`, `SHOOT`, `SLIDE_TACKLE`, `PRESS_BALL`, `INTERCEPT`, `MARK`, `FOLLOW_PLAYER`, `GK_DISTRIBUTE`, `SET_STANCE`, `CLEAR_OVERRIDE`, and `RESET`.
- Invalid or slow responses should be expected to result in idle/no-op behavior.
- Workshop stack: Amazon Bedrock foundation models, Amazon Bedrock AgentCore managed runtime and Strands Agents SDK for Python.
- Official sample payload shape: AgentCore receives `payload["prompt"]` containing JSON with `teamId`, `myPlayers`, and `gameState`.
- Official sample player slots: `0=GK`, `1=DEF`, `2=MID`, `3=FWD1`, `4=FWD2`.
- Official sample field coordinates are approximately `x=-55..55`, `y=-35..35`.

## Engineering Targets

- 100% schema-valid commands.
- p95 local decision latency below 500ms for heuristic mode.
- p95 tick latency should be measured as the maximum agent latency per 2-second tick because agents are invoked in parallel.
- p95 LLM decision latency below 500ms in workshop mode; hard fallback timeout defaults to 1.0s to match the published Strands hard-contract guidance.
- Decision timeout must stay below the 2-second tick budget with safety margin and can be tuned with `AFC_INVOCATION_TIMEOUT_SECONDS`.
- Timeout fallbacks should be treated as a match-critical signal, separate from schema validation errors.
- Clear fallback command path when model output is malformed or late.
- Per-tick logs that let us tune prompts and role behavior after each match.

## Unknowns To Confirm At Workshop

- Exact final field dimensions, physics constants and stamina semantics in the tournament runner.
- Whether the tournament UI expects one endpoint per player or accepts a routed endpoint.
- Permitted models and regions in the provided AWS account.
- Scoring/tiebreaker rules for the local tournament.
