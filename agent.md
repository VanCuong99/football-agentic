# Agent Guide

Hướng dẫn này dành cho coding agent hoặc team member khi tiếp tục làm repo Agentic Football Cup.

## Mục Tiêu Hiện Tại

Build và tune 5 autonomous football agents cho AWS Agentic Football Cup với các yêu cầu:

- Khớp official AWS sample-agent contract nhiều nhất có thể.
- Local simulator dùng official roster `GK/DEF/MID/FWD1/FWD2`.
- Command luôn schema-valid, latency thấp, timeout có fallback.
- Stamina/fatigue phải thật, không hồi ảo khi đang bị pressure.
- Chiến thuật có Plan A/B/C/D và duel protocol rõ ràng.

## Skill / Năng Lực Đang Có

Repo hiện có các năng lực sau:

- Local simulation: `afc simulate`.
- Multi-match benchmark: `afc benchmark`.
- Replay HTML: `afc replay`.
- Replay product health checks: center corridor ratio, final-third entries, possession balance, goal/restart/save/claim events, ownerless stretch và ball trail.
- Official AWS sample adapter: `afc-agentcore-official`.
- Five-endpoint scaffold: `afc scaffold-official`.
- Optional Strands/Bedrock engine: `AFC_AGENT_ENGINE=strands`.
- Heuristic engine mặc định cho local: `AFC_AGENT_ENGINE=heuristic`.
- Verification docs: `docs/verification.md`.
- Team review docs: `docs/team-review.html`, `docs/team-review.md`.

## Quick Start Cho Agent

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -e ".[dev]"
.venv/bin/python -m pytest -q
```

Chạy một trận local:

```bash
afc simulate --ticks 90 --seed 7 --strategy config/team.json
```

Tạo replay để team xem:

```bash
afc replay --ticks 90 --seed 31 --kickoff away --strategy config/team.json --output docs/replays/live-match-law8-seed-31.html
```

Benchmark đúng strategy hiện tại:

```bash
afc benchmark --ticks 120 --matches 5 --seed 7 --strategy config/team.json
```

Official adapter smoke:

```bash
.venv/bin/python - <<'PY'
import json
from pathlib import Path
from agentic_football.agentcore_official_app import invoke

payload = json.loads(Path("docs/sample-official-invocation.json").read_text())
print(json.dumps(invoke(payload), indent=2))
PY
```

## Không Deploy Nhầm

Dùng cho workshop/sample-agent contract:

```bash
afc-agentcore-official
```

Không deploy wrapper này trừ khi runner yêu cầu lowercase internal command:

```bash
python -m agentic_football.agentcore_app
```

`agentcore_app.py` là local/internal direct-command wrapper. `agentcore_official_app.py` mới là wrapper official sample-agent.

## File Cần Đọc Trước Khi Sửa

- `docs/team-review.md`: overview cho team.
- `docs/official-compatibility.md`: official payload/command contract.
- `docs/workshop-runbook.md`: event-day flow.
- `docs/verification.md`: kết quả test và review loop mới nhất.
- `config/team.json`: strategy knobs và roster.
- `src/agentic_football/schema.py`: command/state schema.
- `src/agentic_football/official_adapter.py`: official mapping.
- `src/agentic_football/agents.py`: heuristic behavior.
- `src/agentic_football/tactics.py`: plan, shape, pressure, compact prompt.
- `src/agentic_football/simulator.py`: stamina, physics, latency metrics.

## Rules Khi Sửa Code

- Giữ contract official là ưu tiên: response array uppercase `commandType`.
- Nếu public docs và AWS sample khác nhau, target AWS sample repo trước, ghi note vào docs.
- Mỗi local action mới phải có mapping sang official command hoặc fallback rõ ràng.
- Không thêm strategy chỉ nằm trong prompt; behavior quan trọng phải có code/test.
- Mỗi thay đổi strategy/stamina/latency phải có test hoặc replay smoke.
- Không làm fallback `hold` mù quáng khi player đang giữ bóng dưới pressure cao.
- Không cho LLM/player sai `player_id` làm mất lượt nếu command còn hợp lệ; ép về active player.
- Không để benchmark/replay chạy với config khác `config/team.json` khi đang đánh giá team thật.
- Khi cần demo live cân bằng, replay mặc định mirror strategy home sang away nếu không truyền `--away-strategy`; dùng seed 31/kickoff away cho file đang review.
- Giữ đúng Law 8 cho kickoff/restart: sau goal đội thủng lưới giao bóng từ giữa sân; `play_mode="kickoff"` chỉ chuyển sang `live` khi bóng được đá và di chuyển.
- Goal kick, corner và throw-in phải đi qua dead-ball setup trước khi live; không cho opponent tackle/press/intercept trước khi taker đưa bóng vào cuộc.
- Goal-line qua miệng gôn là goal/own goal; ngoài khung mới là goal kick/corner.
- Không cho đối thủ press/intercept/tackle vào vòng tròn giữa sân khi kickoff còn pending.
- Không cho người giao bóng câu giờ hoặc tự rê từ center mark; `hold`/missing/`dribble`/`move`/`support` ở kickoff phải được chuyển thành first pass hoặc một cú đá hợp lệ.
- Không truyền mutable authoritative `GameState` vào agent; agent chỉ được quyết định trên deep-copy snapshot.

## Tactical Rules Hiện Tại

Roster:

- `home-gk`: sweeper keeper.
- `home-def`: fixo cover, rest defender.
- `home-mid`: tempo ala, outlet.
- `home-fwd1`: inside creator.
- `home-fwd2`: far-post pivo.

Plans:

- `CONTROL`: giữ structure, build-up an toàn.
- `CHASE_GOAL`: trailing, press cao hơn, forward action sớm hơn.
- `PROTECT_LEAD`: compact block, recycle, giảm shot rủi ro.
- `POWER_PLAY`: late trailing, fly keeper, chỉ bật khi possession secure và stamina đủ.

Duel protocol:

- Double pressure: release/clear, không dribble vào trap.
- Không có cover: contain/press, không tackle trừ khi own-goal danger cao.
- Non-primary presser: mark receiver, block lane, cover.
- Tired/exhausted: giảm power, tránh high-speed duel.

## Stamina Và Latency

Stamina:

- Stamina là thuộc tính cá nhân từng `PlayerState`, không phải pool chung của team.
- Team avg/min chỉ là aggregate để xem health/plan context; không được dùng như năng lượng chung.
- Movement tốn stamina theo distance và action intensity.
- Press/intercept/dribble/tackle đắt hơn move/support.
- Low activity có hồi ít stamina, nhưng pressure làm giảm recovery.
- Goal reset không reset stamina, score hoặc tick/time.

Latency:

- Target p95 dưới 500ms.
- Hard fallback mặc định 1.0s.
- Tick latency là max decision latency của 10 agents.
- Timeout fallback track riêng với invalid command.

## Deploy Five Endpoints

Nếu tournament UI yêu cầu 5 endpoint:

```bash
afc scaffold-official --output build/official-agentcore
cd build/official-agentcore
AWS_DEFAULT_REGION=<workshop-region> ./deploy-all.sh
```

Script sẽ:

- Lấy `AWS_ACCOUNT_ID` bằng `aws sts get-caller-identity`.
- Stage từng agent vào `_build/<agent>`.
- Generate `.bedrock_agentcore.yaml` từ template.
- Chạy `agentcore deploy --auto-update-on-conflict`.

## Checklist Trước Khi Chốt Thay Đổi

```bash
.venv/bin/python -m compileall -q src tests
.venv/bin/python -m pytest -q
afc simulate --ticks 90 --seed 7 --strategy config/team.json
afc benchmark --ticks 120 --matches 5 --strategy config/team.json
afc replay --ticks 30 --seed 7 --strategy config/team.json --output docs/replays/smoke.html
```

Nếu thay đổi official adapter, chạy thêm official sample smoke với:

- `docs/sample-official-invocation.json`
- `docs/sample-official-invocation-away.json`

## Known Confirmations

Cần confirm tại workshop:

- Final command surface nếu starter kit khác AWS sample repo.
- Final physics/stamina constants.
- Endpoint registration: 1 router endpoint hay 5 per-position endpoints.
- Bedrock model id và AWS region được cấp trong event account.
