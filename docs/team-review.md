# Agentic Football Cup Team Review

Bản này tóm tắt kiến trúc, strategy, cách xử lý, cách chạy và những điểm cần xác nhận cho team Saigon Strikers.

## Tổng Quan

Repo là bộ khung offline-first để build, test, replay và deploy 5 AI agents cho AWS Agentic Football Cup. Trang HTML tương ứng ở `docs/team-review.html`.

Trạng thái hiện tại:

- Official roster: `GK/DEF/MID/FWD1/FWD2`.
- Tech stack target: Python, Pydantic, Strands Agents SDK, Amazon Bedrock, Amazon Bedrock AgentCore.
- Official adapter target AWS sample-agent contract: `payload["prompt"]`, `teamId`, `myPlayers`, `gameState`, response JSON array với uppercase `commandType`.
- Demo replay đang dùng để review live: `docs/replays/live-match-law8-seed-31.html`.
- Verification mới nhất: 122 tests passed, 0 invalid/fallback/timeout trong replay demo.

## Kiến Trúc

Flow runtime:

```text
Game server
  -> AgentCore official app
  -> official_adapter parse payload
  -> GameState local
  -> heuristic agent hoặc Strands/Bedrock agent
  -> latency timeout guard
  -> local AgentCommand
  -> official command array
```

Thành phần chính:

- `src/agentic_football/schema.py`: Pydantic models cho state, player, ball, command, metrics.
- `src/agentic_football/agents.py`: heuristic agent, Plan A/B/C/D, duel protocol.
- `src/agentic_football/tactics.py`: plan selection, shape target, pressure/pass/shot scoring, compact prompt state.
- `src/agentic_football/official_adapter.py`: bridge giữa local command/state và AWS sample-agent contract.
- `src/agentic_football/agentcore_official_app.py`: entrypoint dùng cho workshop payload.
- `src/agentic_football/strands_adapter.py`: optional Strands Agent + BedrockModel.
- `src/agentic_football/simulator.py`: local simulator 5v5, stamina, latency, replay data.
- `src/agentic_football/official_scaffold.py`: generate 5 AgentCore wrappers và deploy script.

## Cách Xử Lý Payload Official

1. AgentCore nhận payload có `payload["prompt"]` là JSON string.
2. Adapter parse `teamId`, `myPlayers`, `gameState`.
3. Official coordinates `x=-55..55`, `y=-35..35` được map về local pitch `0..105`, `0..68`.
4. Possession được resolve bằng explicit team, invocation team, controlled player và proximity. Case duplicate `agentId_3` đã có test.
5. Agent trả về local `AgentCommand`.
6. Nếu Strands/LLM trả sai hoặc thiếu `player_id`, system ép về active player, giống AWS sample parser.
7. Slow/invalid/exception đi vào fallback contextual.
8. Output là JSON array uppercase official command.

Wrapper `agentcore_app.py` chỉ dành cho local lowercase-command experiment. Workshop nên dùng `afc-agentcore-official`.

## Luật Kickoff Và Restart Sau Bàn Thắng

Theo [IFAB Law 8](https://www.theifab.com/laws/latest/the-start-and-restart-of-play/), sau khi một đội ghi bàn thì đội bị thủng lưới đá giao bóng lại từ chấm giữa sân. Bóng phải đứng yên trên center mark; mọi cầu thủ trừ người giao bóng phải ở nửa sân của mình; đối thủ của đội giao bóng phải cách bóng ít nhất 9.15m cho tới khi bóng được đá và di chuyển rõ ràng.

Simulator hiện xử lý như sau:

- Kickoff ban đầu và restart sau bàn thắng đều dùng `play_mode="kickoff"`.
- Sau bàn thắng, đội thủng lưới được quyền giao bóng, bóng đặt tại `52.5,34.0`, cầu thủ reset về shape hợp lệ và velocity về 0.
- Score, tick/time và stamina được giữ lại; goal reset không hồi stamina ảo.
- Command cũ trong tick ghi bàn bị bỏ sau khi reset, tránh stale off-ball command kéo lệch đội hình mới.
- Khi kickoff pending, chỉ người giao bóng được đưa bóng vào cuộc; command của các cầu thủ khác trong tick này bị bỏ qua để tránh can thiệp trước khi bóng live.
- `pass`, `shoot`, `clear` từ người giao bóng đưa bóng vào live play. `hold`, thiếu command, `dribble`, `move`, `support` hoặc action không hợp lệ ở kickoff được chuyển thành first pass an toàn để tránh câu giờ hoặc tự rê bóng trái luật từ center mark.
- Agent chỉ nhận deep-copy snapshot của state khi decide, nên không thể mutate trực tiếp `play_mode`, vị trí hoặc quyền sở hữu bóng của state thật.
- Goal kick, corner và throw-in dùng dead-ball phase riêng trước khi bóng live; non-taker command bị bỏ qua trong setup và đối thủ bị đẩy ra khỏi restart buffer.
- Goal-line resolver phân biệt bóng đi vào miệng gôn thành goal/own goal; ngoài khung mới là goal kick hoặc corner.
- Competitive replay có regression guard: bóng phải thoát khỏi center corridor, chạm hai đầu sân, có đủ dribble và shot để tránh trận một chiều/ping-pong quanh kickoff.
- Replay HTML có product health checks, match stats, full timeline, pass/interception/turnover/clearance/restart/final-whistle events và command resolution.

## Official Command Mapping

| Local action | Official command | Note |
| --- | --- | --- |
| `move`, `support`, `dribble` | `MOVE_TO` | Có target x/y và sprint flag. |
| `pass` | `PASS` | Fallback target exclude self. |
| `shoot` | `SHOOT` | Power được clamp/round. |
| `press` | `PRESS_BALL` | Maintained command ngắn. |
| `mark` | `MARK` | Tight/loose theo power. |
| `intercept` | `INTERCEPT` | Aggressive theo risk. |
| `tackle` | `SLIDE_TACKLE` | Chỉ dùng khi có cover hoặc own-goal danger cao. |
| `clear` | `SHOOT` hoặc `GK_DISTRIBUTE` | Field clear dùng high-power shot surrogate; GK có distribute. |
| `hold` | `SET_STANCE` | No-op có kiểm soát. |

## Đội Hình Và Role

| Player | Archetype | Cảm hứng | Nhiệm vụ |
| --- | --- | --- | --- |
| `home-gk` | `sweeper_keeper` | Manuel Neuer / futsal goleiro | Shot stopping, distribution, fly keeper có điều kiện. |
| `home-def` | `fixo_cover` | Baresi / Maldini | Rest defense, central cover, calm first pass. |
| `home-mid` | `tempo_ala` | Xavi / Iniesta | Outlet, tempo, switch, half-space cover. |
| `home-fwd1` | `inside_creator` | Messi / Cruyff | Receive between lines, combine, create central shots. |
| `home-fwd2` | `far_post_pivo` | Cristiano Ronaldo / Falcao futsal | Pin defender, layoff, far-post attack, finish. |

## Tactical Plans

- Plan A `CONTROL`: default official 5-slot structure. Keep triangles, one rest defender, tempo outlet, inside creator and pivo.
- Plan B `CHASE_GOAL`: trailing state. Higher pressure, push line, counterpress with cover, earlier forward actions.
- Plan C `PROTECT_LEAD`: compact block. Fixo plus midfielder/creator goal-side, recycle safely, avoid low-quality shots.
- Plan D `POWER_PLAY`: late trailing only. Fly keeper past halfway when possession is advanced, secure and key power-play players have enough individual stamina.

## Duel Protocol

- Ball carrier under double pressure: release or clear, do not dribble into the trap.
- Loose ball: primary presser can intercept/tackle only when close and covered.
- Non-primary players: mark receiver, block lane, or cover.
- No cover behind challenger: contain/press, not tackle, unless own-goal danger is immediate.
- Low stamina: reduce power and avoid high-speed duel unless opponent is about to shoot/break through.

## Stamina Và Latency

Stamina:

- Stamina là thuộc tính cá nhân từng cầu thủ trong `PlayerState`, không phải một pool chung cho cả đội.
- Team avg/min trong replay và summary chỉ là aggregate để đọc nhanh health/plan context.
- Plan switching dùng readiness của các vai trò chính như fly keeper, rest defender, attacking outlets, primary presser và cover player; không dùng average team như rào cứng.
- Movement costs stamina by distance and intensity.
- `press`, `intercept`, `dribble`, `tackle` are expensive.
- `hold`, low-move support, low-pressure pass can recover a small amount.
- Recovery is reduced under pressure to avoid fake rest.
- Goal reset giữ stamina; restart sau bàn thắng không reset score/tick/time.

Latency:

- Target p95 decision below 500ms.
- Hard fallback defaults to `AFC_INVOCATION_TIMEOUT_SECONDS=1.0`.
- Tick latency is max agent latency because agents run in parallel.
- Timeout fallback is tracked separately from malformed commands.

## Cách Chạy

Local:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -e ".[dev]"
afc simulate --ticks 90 --seed 7
afc benchmark --ticks 120
afc replay --ticks 90 --seed 31 --kickoff away --strategy config/team.json --output docs/replays/live-match-law8-seed-31.html
```

Official adapter:

```bash
python -m pip install -e ".[aws,dev]"
export AFC_AGENT_ENGINE=heuristic
export AWS_REGION=<workshop-region>
afc-agentcore-official
```

Switch sang Strands/Bedrock:

```bash
export AFC_AGENT_ENGINE=strands
export AFC_BEDROCK_MODEL_ID=amazon.nova-micro-v1:0
export AFC_INVOCATION_TIMEOUT_SECONDS=1.0
afc-agentcore-official
```

Generate 5 endpoint wrappers:

```bash
afc scaffold-official --output build/official-agentcore
cd build/official-agentcore
AWS_DEFAULT_REGION=<workshop-region> ./deploy-all.sh
```

## Verification

Mới nhất trong `docs/verification.md`:

- `compileall`: passed.
- `pytest`: 122 passed.
- `tests/test_simulation.py`: 46 passed.
- `tests/test_replay.py`: 8 passed.
- Official home payload: uppercase `SHOOT`, `playerId=3`, `teamId=0`.
- Official away payload: uppercase `MOVE_TO`, `playerId=3`, `teamId=1`.
- Live replay seed 31: home 1 - 2 away, shots home 5 / away 4, 900 decisions, 0 invalid, 0 fallback, 0 timeout, p95 0.214ms.
- Replay product metrics: center corridor ratio 0.489, final-third entries home 5 / away 5, possession frames home 33 / away 54 / loose 5, max ownerless stretch 1, ownerless non-free frames 0, pass events 34, turnover coverage 5, restart setup frames 5, live restart events 0, final whistle events 1, goal events 3, full-time frame present.
- Scaffold smoke: generated 5 AgentCore folders and executable `deploy-all.sh`.

## Team Workflow

1. Review `docs/team-review.html` and `docs/strategy-viewer.html`.
2. Watch replay `docs/replays/live-match-law8-seed-31.html`.
3. Change only one or two knobs in `config/team.json`.
4. Run `afc simulate`, `afc benchmark`, and `afc replay`.
5. If moving to LLM, optimize latency first, then tactic quality.
6. Before deployment, run compile, pytest, official smoke and scaffold smoke.

## Rủi Ro Cần Confirm Tại Workshop

- Public docs and AWS sample command surfaces differ. Current repo targets AWS sample `commandType` array.
- Official physics/stamina may differ from local simulator.
- Tournament UI may require one router endpoint or five per-position endpoints.
- Bedrock model id and AWS region depend on event account access.
