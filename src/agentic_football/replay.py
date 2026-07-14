from __future__ import annotations

import json
import math
from copy import deepcopy
from pathlib import Path
from statistics import median
from typing import Any

from .constants import AWAY_TEAM, FIELD_LENGTH, FIELD_WIDTH, HOME_TEAM, PENALTY_AREA_LENGTH
from .schema import MatchReport, PlayerArchetype, Score, StrategyConfig
from .simulator import FootballMatch, MatchConfig


def generate_replay(
    output_path: str | Path,
    *,
    ticks: int = 90,
    seed: int = 7,
    home_strategy: StrategyConfig | None = None,
    away_strategy: StrategyConfig | None = None,
    home_archetypes: dict[str, PlayerArchetype] | None = None,
    away_archetypes: dict[str, PlayerArchetype] | None = None,
    kickoff_team: str = "random",
    home_label: str = "home",
    away_label: str = "away",
) -> dict[str, Any]:
    match = FootballMatch(
        MatchConfig(
            ticks=ticks,
            seed=seed,
            home_strategy=home_strategy,
            away_strategy=away_strategy,
            home_archetypes=home_archetypes,
            away_archetypes=away_archetypes,
            kickoff_team=kickoff_team,
        )
    )
    frames = [frame_payload(match, completed_tick=None)]
    for _ in range(ticks):
        match.step()
        frames.append(frame_payload(match, completed_tick=match.state.tick - 1))
    if frames:
        final_frame = deepcopy(frames[-1])
        final_frame["play_mode"] = "full_time"
        final_frame["completed_tick"] = match.state.tick
        final_frame["tick"] = match.state.tick
        final_frame["time_seconds"] = match.state.time_seconds
        final_frame["commands"] = []
        final_frame["resolutions"] = []
        final_frame["decisions"] = []
        final_frame["events"] = [
            {
                "type": "final_whistle",
                "time_seconds": match.state.time_seconds,
                "score": match.state.score.model_dump(mode="json"),
            }
        ]
        frames.append(final_frame)

    match.metrics.final_stamina = match._team_stamina_summary()
    match.metrics.final_player_stamina = match._player_stamina_summary()
    report = MatchReport(
        seed=seed,
        ticks=ticks,
        final_score=Score(home=match.state.score.home, away=match.state.score.away),
        metrics=match.metrics,
        winner=winner(match),
    )
    payload = {
        "seed": seed,
        "ticks": ticks,
        "kickoff_team": kickoff_team,
        "teams": {"home": home_label, "away": away_label},
        "summary": report.summary(),
        "product_metrics": product_metrics(frames),
        "frames": frames,
    }
    output = Path(output_path)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(render_replay_html(payload), encoding="utf-8")
    return {"output": str(output), "summary": payload["summary"]}


def winner(match: FootballMatch) -> str | None:
    if match.state.score.home > match.state.score.away:
        return HOME_TEAM
    if match.state.score.away > match.state.score.home:
        return AWAY_TEAM
    return None


def frame_payload(match: FootballMatch, completed_tick: int | None) -> dict[str, Any]:
    state = match.last_frame_state or match.state
    players = [player.model_dump(mode="json") for player in state.players]
    return {
        "completed_tick": completed_tick,
        "tick": match.state.tick,
        "time_seconds": match.state.time_seconds,
        "play_mode": state.play_mode,
        "score": state.score.model_dump(mode="json"),
        "ball": state.ball.model_dump(mode="json"),
        "players": players,
        "commands": [command.model_dump(mode="json") for command in match.last_commands],
        "resolutions": deepcopy(match.last_resolutions),
        "events": deepcopy(match.last_events),
        "decisions": [
            {
                "player_id": result.command.player_id,
                "action": result.command.action,
                "elapsed_ms": round(result.elapsed_ms, 3),
                "valid": result.valid,
                "fallback_reason": result.fallback_reason,
            }
            for result in match.last_decisions
        ],
        "team_stamina": team_stamina(players),
        "metrics": {
            "decisions": match.metrics.decisions,
            "invalid_commands": match.metrics.invalid_commands,
            "fallbacks": match.metrics.fallbacks,
            "timeout_fallbacks": match.metrics.timeout_fallbacks,
            "shots": dict(match.metrics.shots),
            "passes_attempted": dict(match.metrics.passes_attempted),
            "passes_completed": dict(match.metrics.passes_completed),
            "turnovers": dict(match.metrics.turnovers),
            "duels_attempted": dict(match.metrics.duels_attempted),
            "duels_won": dict(match.metrics.duels_won),
            "action_counts": deepcopy(match.metrics.action_counts),
            "max_agent_latency_ms": round(match.metrics.tick_latency_ms[-1], 3) if match.metrics.tick_latency_ms else 0.0,
            "wall_tick_latency_ms": round(match.metrics.wall_tick_latency_ms[-1], 3) if match.metrics.wall_tick_latency_ms else 0.0,
        },
    }


def team_stamina(players: list[dict[str, Any]]) -> dict[str, dict[str, float]]:
    output: dict[str, dict[str, float]] = {}
    for team in (HOME_TEAM, AWAY_TEAM):
        values = [float(player["stamina"]) for player in players if player["team"] == team]
        output[team] = {
            "avg": round(sum(values) / len(values), 3) if values else 0.0,
            "min": round(min(values), 3) if values else 0.0,
        }
    return output


def product_metrics(frames: list[dict[str, Any]]) -> dict[str, Any]:
    if not frames:
        return {
            "center_corridor_ratio": 0.0,
            "home_final_third_entries": 0,
            "away_final_third_entries": 0,
            "home_final_third_frames": 0,
            "away_final_third_frames": 0,
            "large_ball_jumps": 0,
            "possession_frames": {"home": 0, "away": 0, "loose": 0},
            "goal_events": 0,
            "max_ownerless_stretch": 0,
            "ownerless_penalty_area_frames": 0,
            "ownerless_non_free_frames": 0,
            "boundary_ownerless_frames": 0,
            "max_static_ball_stretch": 0,
            "max_owner_stretch": 0,
            "max_goalkeeper_owner_stretch": 0,
            "possession_changes": 0,
            "owner_changes": 0,
            "duel_events": 0,
            "restart_events": 0,
            "restart_setup_frames": 0,
            "live_restart_events": 0,
            "pass_events": 0,
            "turnover_events": 0,
            "clearance_events": 0,
            "final_whistle_events": 0,
            "median_team_width": {"home": 0.0, "away": 0.0},
        }
    center_frames = 0
    home_final_entries = 0
    away_final_entries = 0
    home_final_frames = 0
    away_final_frames = 0
    large_jumps = 0
    possession_frames = {"home": 0, "away": 0, "loose": 0}
    goal_events = 0
    ownerless_stretch = 0
    max_ownerless_stretch = 0
    ownerless_penalty_area_frames = 0
    ownerless_non_free_frames = 0
    boundary_ownerless_frames = 0
    static_ball_stretch = 0
    max_static_ball_stretch = 0
    current_owner: str | None = None
    current_owner_team: str | None = None
    owner_stretch = 0
    max_owner_stretch = 0
    max_goalkeeper_owner_stretch = 0
    possession_changes = 0
    owner_changes = 0
    duel_events = 0
    restart_events = 0
    restart_setup_frames = 0
    live_restart_events = 0
    pass_events = 0
    turnover_events = 0
    clearance_events = 0
    final_whistle_events = 0
    turnover_metric_total = 0
    widths: dict[str, list[float]] = {HOME_TEAM: [], AWAY_TEAM: []}
    previous_ball: dict[str, Any] | None = None
    for frame in frames:
        ball = frame["ball"]
        x = float(ball["x"])
        if 40.0 <= x <= 65.0:
            center_frames += 1
        if x >= 70.0:
            home_final_frames += 1
            if previous_ball is not None and float(previous_ball["x"]) < 70.0:
                home_final_entries += 1
        if x <= 35.0:
            away_final_frames += 1
            if previous_ball is not None and float(previous_ball["x"]) > 35.0:
                away_final_entries += 1
        owner = ball.get("owner_player_id")
        dead_display_frame = frame.get("play_mode") in {"goal", "full_time"}
        if owner and str(owner).startswith("home"):
            possession_frames["home"] += 1
        elif owner and str(owner).startswith("away"):
            possession_frames["away"] += 1
        else:
            possession_frames["loose"] += 1
            ownerless_stretch += 1
            max_ownerless_stretch = max(max_ownerless_stretch, ownerless_stretch)
            if not dead_display_frame and (x <= PENALTY_AREA_LENGTH or x >= FIELD_LENGTH - PENALTY_AREA_LENGTH):
                ownerless_penalty_area_frames += 1
            if not dead_display_frame and ball.get("is_free") is False:
                ownerless_non_free_frames += 1
            if not dead_display_frame and (x <= 0.01 or x >= FIELD_LENGTH - 0.01 or float(ball["y"]) <= 0.01 or float(ball["y"]) >= FIELD_WIDTH - 0.01):
                boundary_ownerless_frames += 1
        if owner:
            ownerless_stretch = 0
        owner_key = str(owner) if owner else None
        if owner_key and owner_key == current_owner:
            owner_stretch += 1
        elif owner_key:
            if current_owner and current_owner != owner_key:
                owner_changes += 1
            owner_team = owner_key.split("-", 1)[0]
            if current_owner_team and current_owner_team != owner_team:
                possession_changes += 1
            current_owner = owner_key
            current_owner_team = owner_team
            owner_stretch = 1
        else:
            current_owner = None
            owner_stretch = 0
        max_owner_stretch = max(max_owner_stretch, owner_stretch)
        if owner_key and owner_key.endswith("-gk"):
            max_goalkeeper_owner_stretch = max(max_goalkeeper_owner_stretch, owner_stretch)
        if previous_ball is not None:
            jump = math.hypot(x - float(previous_ball["x"]), float(ball["y"]) - float(previous_ball["y"]))
            if jump >= 24.0:
                large_jumps += 1
            if jump <= 0.25:
                static_ball_stretch += 1
            else:
                static_ball_stretch = 0
            max_static_ball_stretch = max(max_static_ball_stretch, static_ball_stretch + 1)
        previous_ball = ball
        events = frame.get("events", [])
        goal_events += sum(1 for event in events if event.get("type") == "goal")
        duel_events += sum(1 for event in events if event.get("type") == "duel_won")
        restart_events += sum(1 for event in events if event.get("type") == "restart")
        pass_events += sum(1 for event in events if str(event.get("type", "")).startswith("pass_"))
        turnover_events += sum(1 for event in events if event.get("type") in {"turnover", "pass_intercepted", "pass_incomplete", "duel_won"})
        clearance_events += sum(1 for event in events if event.get("type") == "clearance")
        final_whistle_events += sum(1 for event in events if event.get("type") == "final_whistle")
        frame_metrics = frame.get("metrics") or {}
        turnover_metrics = frame_metrics.get("turnovers") or {}
        if isinstance(turnover_metrics, dict):
            turnover_metric_total = max(turnover_metric_total, sum(int(value) for value in turnover_metrics.values()))
        if frame.get("play_mode") in {"goal_kick", "corner", "throw_in"}:
            restart_setup_frames += 1
        if frame.get("play_mode") == "live" and any(event.get("type") == "restart" for event in events):
            live_restart_events += 1
        players = frame.get("players", [])
        for team in (HOME_TEAM, AWAY_TEAM):
            y_values = [float(player["y"]) for player in players if player.get("team") == team and player.get("role") != "goalkeeper"]
            if len(y_values) >= 2:
                widths[team].append(max(y_values) - min(y_values))
    total = len(frames)
    return {
        "center_corridor_frames": center_frames,
        "center_corridor_ratio": round(center_frames / total, 3),
        "home_final_third_entries": home_final_entries,
        "away_final_third_entries": away_final_entries,
        "home_final_third_frames": home_final_frames,
        "away_final_third_frames": away_final_frames,
        "large_ball_jumps": large_jumps,
        "possession_frames": possession_frames,
        "goal_events": goal_events,
        "max_ownerless_stretch": max_ownerless_stretch,
        "ownerless_penalty_area_frames": ownerless_penalty_area_frames,
        "ownerless_non_free_frames": ownerless_non_free_frames,
        "boundary_ownerless_frames": boundary_ownerless_frames,
        "max_static_ball_stretch": max_static_ball_stretch,
        "max_owner_stretch": max_owner_stretch,
        "max_goalkeeper_owner_stretch": max_goalkeeper_owner_stretch,
        "possession_changes": possession_changes,
        "owner_changes": owner_changes,
        "duel_events": duel_events,
        "restart_events": restart_events,
        "restart_setup_frames": restart_setup_frames,
        "live_restart_events": live_restart_events,
        "pass_events": pass_events,
        "turnover_events": max(turnover_events, turnover_metric_total),
        "clearance_events": clearance_events,
        "final_whistle_events": final_whistle_events,
        "median_team_width": {
            HOME_TEAM: round(median(widths[HOME_TEAM]), 3) if widths[HOME_TEAM] else 0.0,
            AWAY_TEAM: round(median(widths[AWAY_TEAM]), 3) if widths[AWAY_TEAM] else 0.0,
        },
    }


def render_replay_html(payload: dict[str, Any]) -> str:
    data = json.dumps(payload, separators=(",", ":")).replace("</", "<\\/")
    return f"""<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <title>Agentic Football Match Replay</title>
  <style>
    :root {{
      --bg: #f4f7fa;
      --panel: #ffffff;
      --ink: #111827;
      --muted: #526070;
      --line: #d7dee8;
      --home: #1f5f99;
      --away: #b42318;
      --pitch: #0f6f4f;
      --pitch-dark: #0a4f3e;
      --warn: #b45309;
      --danger: #b42318;
      --ok: #087443;
    }}
    * {{ box-sizing: border-box; }}
    body {{
      margin: 0;
      background: var(--bg);
      color: var(--ink);
      font-family: Inter, ui-sans-serif, system-ui, -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif;
    }}
    .shell {{
      display: grid;
      grid-template-columns: minmax(620px, 1.45fr) minmax(360px, 0.8fr);
      gap: 18px;
      padding: 18px;
      min-height: 100vh;
    }}
    header {{
      grid-column: 1 / -1;
      display: flex;
      align-items: flex-start;
      justify-content: space-between;
      gap: 20px;
      padding: 18px 20px;
      background: var(--panel);
      border: 1px solid var(--line);
      border-radius: 8px;
    }}
    h1, h2, h3, p {{ margin: 0; letter-spacing: 0; }}
    h1 {{ font-size: 30px; line-height: 1.1; }}
    h2 {{ font-size: 18px; margin-bottom: 12px; }}
    h3 {{ font-size: 15px; margin-bottom: 8px; }}
    p, li {{ color: var(--muted); font-size: 14px; line-height: 1.45; }}
    .summary {{
      display: flex;
      gap: 8px;
      flex-wrap: wrap;
      justify-content: flex-end;
    }}
    .chip {{
      border: 1px solid var(--line);
      border-radius: 999px;
      background: #eef4f8;
      padding: 6px 10px;
      color: #253244;
      font-size: 13px;
      font-weight: 700;
      white-space: nowrap;
    }}
    .panel {{
      background: var(--panel);
      border: 1px solid var(--line);
      border-radius: 8px;
      padding: 16px;
    }}
    .pitch-panel {{ padding: 12px; }}
    .pitch-wrap {{
      position: relative;
      width: 100%;
      aspect-ratio: 105 / 68;
      border-radius: 8px;
      overflow: hidden;
      background: linear-gradient(135deg, var(--pitch), var(--pitch-dark));
      box-shadow: inset 0 0 0 2px rgba(255,255,255,0.25);
    }}
    svg {{ display: block; width: 100%; height: 100%; }}
    .scorebar {{
      position: absolute;
      top: 12px;
      left: 12px;
      right: 12px;
      display: flex;
      align-items: center;
      justify-content: space-between;
      pointer-events: none;
      color: #f8fafc;
      font-weight: 800;
      text-shadow: 0 1px 2px rgba(0,0,0,0.35);
    }}
    .controls {{
      display: grid;
      grid-template-columns: auto 1fr auto auto;
      gap: 10px;
      align-items: center;
      margin-top: 12px;
    }}
    button, select {{
      min-height: 36px;
      border: 1px solid var(--line);
      border-radius: 6px;
      background: #ffffff;
      color: var(--ink);
      font-weight: 750;
      padding: 0 12px;
    }}
    input[type="range"] {{ width: 100%; }}
    .grid {{
      display: grid;
      gap: 12px;
    }}
    .grid.two {{ grid-template-columns: 1fr 1fr; }}
    .metrics {{
      display: grid;
      grid-template-columns: repeat(4, 1fr);
      gap: 10px;
    }}
    .metric {{
      border-left: 4px solid #0f6f4f;
      padding-left: 10px;
    }}
    .metric strong {{
      display: block;
      font-size: 22px;
      line-height: 1.1;
    }}
    .metric span {{
      color: var(--muted);
      font-size: 12px;
    }}
    table {{
      width: 100%;
      border-collapse: collapse;
      font-size: 13px;
    }}
    th, td {{
      border-bottom: 1px solid var(--line);
      padding: 8px 7px;
      text-align: left;
      vertical-align: top;
    }}
    th {{
      background: #eef4f8;
      color: #253244;
      text-transform: uppercase;
      font-size: 11px;
      letter-spacing: 0.04em;
    }}
    tr:last-child td {{ border-bottom: 0; }}
    .log {{
      max-height: 330px;
      overflow: auto;
      border: 1px solid var(--line);
      border-radius: 8px;
    }}
    .warning {{
      border-left: 4px solid var(--warn);
      background: #fff7ed;
      color: #69370c;
      border-radius: 8px;
      padding: 10px 12px;
      font-size: 13px;
    }}
    .ok {{
      border-left: 4px solid var(--ok);
      background: #ecfdf3;
      color: #064e3b;
      border-radius: 8px;
      padding: 10px 12px;
      font-size: 13px;
    }}
    .danger {{
      border-left: 4px solid var(--danger);
      background: #fff1f0;
      color: #7a271a;
      border-radius: 8px;
      padding: 10px 12px;
      font-size: 13px;
    }}
    .legend {{
      display: flex;
      gap: 10px;
      flex-wrap: wrap;
      margin-top: 10px;
      color: var(--muted);
      font-size: 13px;
    }}
    .dot {{
      display: inline-block;
      width: 10px;
      height: 10px;
      border-radius: 50%;
      margin-right: 5px;
      vertical-align: -1px;
    }}
    .event-list {{
      display: grid;
      gap: 8px;
    }}
    .event {{
      border: 1px solid var(--line);
      border-left: 4px solid #f6c85f;
      border-radius: 8px;
      padding: 9px 10px;
      background: #fffbeb;
      color: #5f3b05;
      font-size: 13px;
      font-weight: 750;
      text-align: left;
      width: 100%;
      min-height: auto;
      cursor: pointer;
    }}
    .event.current {{ border-left-color: #1f5f99; background: #eff6ff; color: #1e3a5f; }}
    .event span {{
      display: block;
      color: #7c5b18;
      font-weight: 500;
      margin-top: 3px;
    }}
    .event.current span {{ color: #315c88; }}
    .phase {{
      padding: 4px 8px;
      border-radius: 999px;
      background: rgba(15, 23, 42, 0.64);
      color: #f8fafc;
      font-size: 12px;
      text-transform: uppercase;
    }}
    .raw {{
      max-height: 220px;
      overflow: auto;
      padding: 12px;
      border-radius: 8px;
      background: #0d1419;
      color: #e8f0f2;
      font-family: "SFMono-Regular", Consolas, monospace;
      font-size: 12px;
      line-height: 1.5;
      white-space: pre-wrap;
    }}
    @media (max-width: 1040px) {{
      .shell {{ display: block; }}
      header {{ display: grid; }}
      .summary {{ justify-content: flex-start; }}
      .panel {{ margin-top: 14px; }}
      .controls {{ grid-template-columns: 1fr; }}
      .metrics {{ grid-template-columns: repeat(2, 1fr); }}
      .grid.two {{ grid-template-columns: 1fr; }}
    }}
  </style>
</head>
<body>
  <div class="shell">
    <header>
      <div>
        <h1>Agentic Football Match Replay</h1>
        <p>Static replay generated from the local simulator. Use it to inspect tactics, stamina, command quality, and latency tick by tick.</p>
      </div>
      <div class="summary" id="summaryChips"></div>
    </header>

    <section class="panel pitch-panel">
      <div class="pitch-wrap">
        <div class="scorebar">
          <span id="timeLabel">00:00</span>
          <span id="scoreLabel">home 0 - 0 away</span>
          <span><span class="phase" id="phaseLabel">kickoff</span> <span id="tickLabel">0/0</span></span>
        </div>
        <svg id="pitch" viewBox="0 0 105 68" aria-label="Match pitch">
          <defs>
            <marker id="arrowHome" markerWidth="4" markerHeight="4" refX="3.2" refY="2" orient="auto">
              <path d="M0,0 L4,2 L0,4 Z" fill="#dff7eb"></path>
            </marker>
            <marker id="arrowAway" markerWidth="4" markerHeight="4" refX="3.2" refY="2" orient="auto">
              <path d="M0,0 L4,2 L0,4 Z" fill="#ffd8d2"></path>
            </marker>
            <marker id="arrowBall" markerWidth="4" markerHeight="4" refX="3.2" refY="2" orient="auto">
              <path d="M0,0 L4,2 L0,4 Z" fill="#f6c85f"></path>
            </marker>
          </defs>
          <rect x="2" y="2" width="101" height="64" rx="0.6" fill="none" stroke="rgba(255,255,255,0.88)" stroke-width="0.45"/>
          <line x1="52.5" y1="2" x2="52.5" y2="66" stroke="rgba(255,255,255,0.75)" stroke-width="0.35"/>
          <circle cx="52.5" cy="34" r="8.5" fill="none" stroke="rgba(255,255,255,0.7)" stroke-width="0.35"/>
          <circle cx="52.5" cy="34" r="0.45" fill="rgba(255,255,255,0.86)"/>
          <rect x="2" y="22" width="12" height="24" fill="none" stroke="rgba(255,255,255,0.78)" stroke-width="0.35"/>
          <rect x="91" y="22" width="12" height="24" fill="none" stroke="rgba(255,255,255,0.78)" stroke-width="0.35"/>
          <rect x="2" y="28" width="4.5" height="12" fill="none" stroke="rgba(255,255,255,0.78)" stroke-width="0.35"/>
          <rect x="98.5" y="28" width="4.5" height="12" fill="none" stroke="rgba(255,255,255,0.78)" stroke-width="0.35"/>
          <g id="dynamicLayer"></g>
        </svg>
      </div>
      <div class="controls">
        <button id="playButton" type="button">Play</button>
        <input id="frameRange" type="range" min="0" max="0" step="1" value="0" aria-label="Replay frame">
        <select id="speedSelect" aria-label="Playback speed">
          <option value="2000">1x</option>
          <option value="1000" selected>2x</option>
          <option value="500">4x</option>
        </select>
        <button id="lastButton" type="button">Final</button>
      </div>
      <div class="legend">
        <span><span class="dot" style="background:#1f5f99"></span>home</span>
        <span><span class="dot" style="background:#b42318"></span>away</span>
        <span><span class="dot" style="background:#f6c85f"></span>ball</span>
        <span>Ring color fades when stamina drops.</span>
      </div>
    </section>

    <aside class="grid">
      <section class="panel">
        <h2>Match Stats</h2>
        <div class="metrics" id="frameMetrics"></div>
      </section>
      <section class="panel">
        <h2>Health Check</h2>
        <div class="grid" id="healthCheck"></div>
      </section>
      <section class="panel">
        <h2>Match Timeline</h2>
        <div class="event-list" id="eventsPanel"></div>
      </section>
      <section class="panel">
        <h2>Completed Tick Commands</h2>
        <p id="commandsHint" style="margin-bottom:8px;">Intent is the agent request. Status and resolved action come from the simulator phase that accepted, replaced, ignored, or failed it.</p>
        <div class="log">
          <table>
            <thead>
              <tr><th>Player</th><th>Intent</th><th>Status</th><th>Resolved</th><th>Stamina</th><th>Delta</th><th>Power</th><th>Risk</th><th>Target</th><th>Reason</th></tr>
            </thead>
            <tbody id="commandsBody"></tbody>
          </table>
        </div>
      </section>
    </aside>

    <section class="panel">
      <h2>Player Stamina</h2>
      <div class="grid two" id="staminaPanel"></div>
    </section>

    <section class="panel">
      <h2>Intent Distribution</h2>
      <div class="grid two" id="actionPanel"></div>
    </section>

    <section class="panel" style="grid-column: 1 / -1;">
      <h2>Raw Frame Data</h2>
      <pre class="raw" id="rawFrame"></pre>
    </section>
  </div>

  <script>
    const REPLAY_DATA = {data};
    const frames = REPLAY_DATA.frames;
    const teams = REPLAY_DATA.teams || {{}};
    const eventTimeline = buildEventTimeline();
    let frameIndex = 0;
    let timer = null;

    const dynamicLayer = document.getElementById("dynamicLayer");
    const range = document.getElementById("frameRange");
    const playButton = document.getElementById("playButton");
    const lastButton = document.getElementById("lastButton");
    const speedSelect = document.getElementById("speedSelect");

    range.max = String(frames.length - 1);
    const requestedFrame = Number(new URLSearchParams(window.location.search).get("frame") || 0);
    const initialFrame = Number.isFinite(requestedFrame) ? Math.max(0, Math.min(frames.length - 1, requestedFrame)) : 0;
    renderSummary();
    renderFrame(initialFrame);

    playButton.addEventListener("click", () => {{
      if (timer) {{
        stop();
      }} else {{
        play();
      }}
    }});
    lastButton.addEventListener("click", () => {{
      stop();
      renderFrame(frames.length - 1);
    }});
    range.addEventListener("input", () => {{
      stop();
      renderFrame(Number(range.value));
    }});
    speedSelect.addEventListener("change", () => {{
      if (timer) {{
        stop();
        play();
      }}
    }});

    function play() {{
      playButton.textContent = "Pause";
      timer = setInterval(() => {{
        if (frameIndex >= frames.length - 1) {{
          stop();
          return;
        }}
        renderFrame(frameIndex + 1);
      }}, Number(speedSelect.value));
    }}

    function stop() {{
      if (timer) clearInterval(timer);
      timer = null;
      playButton.textContent = "Play";
    }}

    function renderSummary() {{
      const s = REPLAY_DATA.summary;
      const teams = REPLAY_DATA.teams || {{}};
      const chips = [
        `seed ${{REPLAY_DATA.seed}}`,
        `${{REPLAY_DATA.ticks}} ticks`,
        `home ${{teams.home || "home"}}`,
        `away ${{teams.away || "away"}}`,
        `score ${{s.score.home}}-${{s.score.away}}`,
        `${{s.decisions}} decisions`,
        `${{s.invalid_commands}} invalid`,
        `${{s.fallbacks}} fallback`,
        `${{s.timeout_fallbacks}} timeout`,
        `p95 ${{s.p95_latency_ms}}ms`
      ];
      document.getElementById("summaryChips").innerHTML = chips.map(item => `<span class="chip">${{item}}</span>`).join("");
    }}

    function renderFrame(index) {{
      frameIndex = index;
      range.value = String(index);
      const frame = frames[index];
      document.getElementById("timeLabel").textContent = formatMatchClock(frame);
      document.getElementById("scoreLabel").textContent = `${{teamLabel("home")}} ${{frame.score.home}} - ${{frame.score.away}} ${{teamLabel("away")}}`;
      document.getElementById("phaseLabel").textContent = formatPhase(frame.play_mode);
      document.getElementById("tickLabel").textContent = frame.completed_tick === null ? `0/${{REPLAY_DATA.ticks}}` : `${{frame.tick}}/${{REPLAY_DATA.ticks}}`;
      renderPitch(frame);
      renderMetrics(frame);
      renderHealth(frame);
      renderEvents(frame);
      renderCommands(frame);
      renderStamina(frame);
      renderActions(frame);
      document.getElementById("rawFrame").textContent = JSON.stringify(frame, null, 2);
      const url = new URL(window.location.href);
      url.searchParams.set("frame", String(index));
      window.history.replaceState(null, "", url);
    }}

    function renderPitch(frame) {{
      dynamicLayer.innerHTML = "";
      const previousFrame = frames[Math.max(0, frameIndex - 1)];
      const previousPlayers = playerMap(previousFrame.players);
      const currentPlayers = playerMap(frame.players);
      if (previousFrame && previousFrame !== frame && !isRestartFrame(previousFrame, frame)) {{
        drawBallTrail(previousFrame.ball, frame.ball);
      }}
      if (isRestartFrame(previousFrame, frame)) {{
        drawRestartMarker(frame.ball);
      }}
      drawCommandGlyphs(frame, previousFrame, previousPlayers, currentPlayers);
      drawEvents(frame);
      for (const player of frame.players) {{
        const color = player.team === "home" ? "#1f5f99" : "#b42318";
        const stamina = Math.max(0, Math.min(1, player.stamina ?? 1));
        const ring = stamina > 0.7 ? "#dff7eb" : stamina > 0.4 ? "#f6c85f" : "#f97373";
        const group = svg("g", {{}});
        if (player.has_ball) {{
          group.appendChild(svg("circle", {{ cx: player.x, cy: player.y, r: 3.05, fill: "none", stroke: "#f6c85f", "stroke-width": 0.55, opacity: 0.95 }}));
        }}
        group.appendChild(svg("circle", {{ cx: player.x, cy: player.y, r: 2.25, fill: color, stroke: ring, "stroke-width": 0.55 }}));
        group.appendChild(svg("text", {{ x: player.x, y: player.y + 0.42, "text-anchor": "middle", "font-size": 1.65, "font-weight": 800, fill: "#ffffff" }}, labelFor(player)));
        if (player.current_action) {{
          group.appendChild(svg("text", {{ x: player.x, y: player.y - 3.1, "text-anchor": "middle", "font-size": 1.55, "font-weight": 850, fill: "#f8fafc", stroke: "rgba(0,0,0,0.35)", "stroke-width": 0.08 }}, actionGlyph(player.current_action)));
        }}
        dynamicLayer.appendChild(group);
      }}
      const ball = frame.ball;
      dynamicLayer.appendChild(svg("circle", {{ cx: ball.x, cy: ball.y, r: 1.1, fill: "#f6c85f", stroke: "#111827", "stroke-width": 0.35 }}));
    }}

    function drawBallTrail(from, to) {{
      const dist = Math.hypot((to.x || 0) - (from.x || 0), (to.y || 0) - (from.y || 0));
      if (dist < 1.0) return;
      dynamicLayer.appendChild(svg("line", {{ x1: from.x, y1: from.y, x2: to.x, y2: to.y, stroke: "#f6c85f", "stroke-width": dist > 18 ? 0.65 : 0.42, opacity: 0.72, "stroke-dasharray": dist > 18 ? "1.4 1.2" : "none", "marker-end": "url(#arrowBall)" }}));
    }}

    function isRestartFrame(previousFrame, frame) {{
      if (!frame) return false;
      if ((frame.events || []).some(event => event.type === "restart")) return true;
      return previousFrame && previousFrame.play_mode === "live" && frame.play_mode === "kickoff";
    }}

    function drawRestartMarker(ball) {{
      dynamicLayer.appendChild(svg("circle", {{ cx: ball.x, cy: ball.y, r: 2.4, fill: "none", stroke: "#f6c85f", "stroke-width": 0.55, "stroke-dasharray": "0.9 0.7", opacity: 0.92 }}));
      dynamicLayer.appendChild(svg("text", {{ x: ball.x, y: ball.y - 3.3, "text-anchor": "middle", "font-size": 1.55, "font-weight": 850, fill: "#fef3c7", stroke: "rgba(0,0,0,0.35)", "stroke-width": 0.08 }}, "RESTART"));
    }}

    function drawCommandGlyphs(frame, previousFrame, previousPlayers, currentPlayers) {{
      if (!frame.commands.length || frame.completed_tick === null) return;
      const resolutions = resolutionMap(frame);
      const eventPassers = new Set((frame.events || []).filter(event => String(event.type || "").startsWith("pass_")).map(event => event.passer));
      const eventShooters = new Set((frame.events || []).filter(event => ["goal", "save", "shot_wide", "shot_rebound"].includes(event.type)).map(event => event.scorer || event.shot_by));
      const eventClearers = new Set((frame.events || []).filter(event => event.type === "clearance").map(event => event.player));
      for (const command of frame.commands) {{
        const resolution = resolutions[command.player_id];
        if (resolution && resolution.status !== "executed") continue;
        if (command.action === "pass" && eventPassers.has(command.player_id)) continue;
        if (command.action === "shoot" && eventShooters.has(command.player_id)) continue;
        if (command.action === "clear" && eventClearers.has(command.player_id)) continue;
        const action = resolution && resolution.resolved_action ? resolution.resolved_action : command.action;
        const from = previousPlayers[command.player_id] || currentPlayers[command.player_id];
        if (!from) continue;
        const team = command.player_id.startsWith("home") ? "home" : "away";
        const color = team === "home" ? "#dff7eb" : "#ffd8d2";
        const marker = team === "home" ? "url(#arrowHome)" : "url(#arrowAway)";
        if (["move", "support", "dribble"].includes(action)) {{
          const to = currentPlayers[command.player_id] || command.target_position;
          if (to) drawActionLine(from, to, color, marker, action === "dribble" ? 0.65 : 0.38, action === "support" ? "1.2 1.1" : "none");
        }} else if (["press", "intercept"].includes(action)) {{
          const to = command.target_position || frame.ball;
          drawActionLine(from, to, color, marker, 0.48, "0.8 0.8");
        }} else if (action === "mark" && command.target_player_id) {{
          const target = currentPlayers[command.target_player_id];
          if (target) drawActionLine(currentPlayers[command.player_id] || from, target, "#e5e7eb", "", 0.32, "0.7 0.7");
        }} else if (action === "pass") {{
          const target = command.target_player_id ? currentPlayers[command.target_player_id] : command.target_position;
          if (target) drawActionLine(from, target, "#f6c85f", "url(#arrowBall)", 0.58, "none");
        }} else if (action === "shoot" || action === "clear") {{
          const target = command.target_position || (team === "home" ? {{ x: 105, y: 34 }} : {{ x: 0, y: 34 }});
          drawActionLine(from, target, "#f6c85f", "url(#arrowBall)", 0.75, "1.8 0.8");
        }}
      }}
    }}

    function drawEvents(frame) {{
      for (const event of frame.events || []) {{
        if (event.type === "goal" && event.shot_origin && event.goal_target) {{
          drawActionLine(event.shot_origin, event.goal_target, "#f6c85f", "url(#arrowBall)", 0.92, "2 0.9");
          dynamicLayer.appendChild(svg("text", {{ x: 52.5, y: 61.5, "text-anchor": "middle", "font-size": 3.2, "font-weight": 900, fill: "#fef3c7", stroke: "rgba(0,0,0,0.45)", "stroke-width": 0.18 }}, `GOAL ${{teamLabel(event.team).toUpperCase()}}`));
        }} else if (event.type === "save" && event.shot_origin && event.save_position) {{
          drawActionLine(event.shot_origin, event.save_position, "#f6c85f", "url(#arrowBall)", 0.72, "1.6 0.9");
          dynamicLayer.appendChild(svg("text", {{ x: event.save_position.x, y: event.save_position.y - 3.0, "text-anchor": "middle", "font-size": 1.45, "font-weight": 850, fill: "#fef3c7", stroke: "rgba(0,0,0,0.35)", "stroke-width": 0.08 }}, "SAVE"));
        }} else if (event.type === "pass_completed" && event.origin && event.destination) {{
          drawActionLine(event.origin, event.destination, "#bbf7d0", "url(#arrowBall)", 0.58, "none");
        }} else if (event.type === "pass_intercepted" && event.origin && event.destination) {{
          drawActionLine(event.origin, event.destination, "#fb7185", "url(#arrowBall)", 0.62, "1.3 0.8");
          dynamicLayer.appendChild(svg("text", {{ x: event.destination.x, y: Math.max(4, event.destination.y - 3.0), "text-anchor": "middle", "font-size": 1.4, "font-weight": 850, fill: "#fecdd3", stroke: "rgba(0,0,0,0.35)", "stroke-width": 0.08 }}, "INT"));
        }} else if (event.type === "pass_incomplete" && event.origin && event.destination) {{
          drawActionLine(event.origin, event.destination, "#f6c85f", "url(#arrowBall)", 0.5, "1.1 1.0");
          dynamicLayer.appendChild(svg("circle", {{ cx: event.destination.x, cy: event.destination.y, r: 1.6, fill: "none", stroke: "#f6c85f", "stroke-width": 0.45, opacity: 0.82 }}));
        }} else if (event.type === "clearance" && event.origin && event.destination) {{
          drawActionLine(event.origin, event.destination, "#fde68a", "url(#arrowBall)", 0.65, "1.7 0.9");
        }} else if (event.type === "turnover" && event.position) {{
          dynamicLayer.appendChild(svg("circle", {{ cx: event.position.x, cy: event.position.y, r: 2.4, fill: "none", stroke: "#fb7185", "stroke-width": 0.62, opacity: 0.92 }}));
          dynamicLayer.appendChild(svg("text", {{ x: event.position.x, y: Math.max(4, event.position.y - 3.2), "text-anchor": "middle", "font-size": 1.4, "font-weight": 850, fill: "#fecdd3", stroke: "rgba(0,0,0,0.35)", "stroke-width": 0.08 }}, "LOSS"));
        }} else if (event.type === "loose_claim" && event.position) {{
          dynamicLayer.appendChild(svg("circle", {{ cx: event.position.x, cy: event.position.y, r: 2.1, fill: "none", stroke: "#f6c85f", "stroke-width": 0.55, opacity: 0.88 }}));
          dynamicLayer.appendChild(svg("text", {{ x: event.position.x, y: event.position.y - 3.0, "text-anchor": "middle", "font-size": 1.45, "font-weight": 850, fill: "#fef3c7", stroke: "rgba(0,0,0,0.35)", "stroke-width": 0.08 }}, "CLAIM"));
        }} else if (event.type === "duel_won" && event.position) {{
          dynamicLayer.appendChild(svg("circle", {{ cx: event.position.x, cy: event.position.y, r: 2.6, fill: "none", stroke: "#fb7185", "stroke-width": 0.6, opacity: 0.92 }}));
          dynamicLayer.appendChild(svg("text", {{ x: event.position.x, y: event.position.y - 3.3, "text-anchor": "middle", "font-size": 1.45, "font-weight": 850, fill: "#fecdd3", stroke: "rgba(0,0,0,0.35)", "stroke-width": 0.08 }}, "DUEL"));
        }} else if (event.type === "restart" && event.restart_position) {{
          dynamicLayer.appendChild(svg("circle", {{ cx: event.restart_position.x, cy: event.restart_position.y, r: 2.4, fill: "none", stroke: "#f6c85f", "stroke-width": 0.55, "stroke-dasharray": "0.9 0.7", opacity: 0.92 }}));
          dynamicLayer.appendChild(svg("text", {{ x: event.restart_position.x, y: Math.max(4, event.restart_position.y - 3.3), "text-anchor": "middle", "font-size": 1.45, "font-weight": 850, fill: "#fef3c7", stroke: "rgba(0,0,0,0.35)", "stroke-width": 0.08 }}, event.kind.toUpperCase()));
        }} else if (event.type === "restart_taken" && event.position) {{
          dynamicLayer.appendChild(svg("text", {{ x: event.position.x, y: Math.max(4, event.position.y - 3.3), "text-anchor": "middle", "font-size": 1.45, "font-weight": 850, fill: "#fef3c7", stroke: "rgba(0,0,0,0.35)", "stroke-width": 0.08 }}, "PLAY"));
        }} else if (event.type === "shot_wide" && event.shot_origin) {{
          const target = event.shot_target || event.goal_target;
          if (target) {{
            drawActionLine(event.shot_origin, target, "#f6c85f", "url(#arrowBall)", 0.65, "1.2 1.1");
            dynamicLayer.appendChild(svg("text", {{ x: target.x === 105 ? 99 : 6, y: target.y, "text-anchor": "middle", "font-size": 1.45, "font-weight": 850, fill: "#fef3c7", stroke: "rgba(0,0,0,0.35)", "stroke-width": 0.08 }}, "WIDE"));
          }}
        }} else if (event.type === "shot_rebound" && event.shot_origin && event.rebound_position) {{
          drawActionLine(event.shot_origin, event.rebound_position, "#f6c85f", "url(#arrowBall)", 0.68, "1.6 0.8");
          dynamicLayer.appendChild(svg("circle", {{ cx: event.rebound_position.x, cy: event.rebound_position.y, r: 1.8, fill: "none", stroke: "#f6c85f", "stroke-width": 0.5, opacity: 0.88 }}));
        }} else if (event.type === "final_whistle") {{
          dynamicLayer.appendChild(svg("text", {{ x: 52.5, y: 61.5, "text-anchor": "middle", "font-size": 2.7, "font-weight": 900, fill: "#e0f2fe", stroke: "rgba(0,0,0,0.45)", "stroke-width": 0.16 }}, "FULL TIME"));
        }}
      }}
    }}

    function drawActionLine(from, to, color, marker, width, dash) {{
      if (!from || !to) return;
      const attrs = {{ x1: from.x, y1: from.y, x2: to.x, y2: to.y, stroke: color, "stroke-width": width, opacity: 0.76 }};
      if (marker) attrs["marker-end"] = marker;
      if (dash && dash !== "none") attrs["stroke-dasharray"] = dash;
      dynamicLayer.appendChild(svg("line", attrs));
    }}

    function renderMetrics(frame) {{
      const m = frame.metrics;
      const homePassRate = passRate(m, "home");
      const awayPassRate = passRate(m, "away");
      const possession = possessionShare(frameIndex);
      const metrics = [
        ["Shots", `${{m.shots.home}}-${{m.shots.away}}`],
        ["Pass %", `${{homePassRate}}/${{awayPassRate}}`],
        ["Duels Won", `${{m.duels_won.home}}-${{m.duels_won.away}}`],
        ["Turnovers", `${{m.turnovers.home}}-${{m.turnovers.away}}`],
        ["Possession", `${{possession.home}}-${{possession.away}}`],
        ["Agent Max", `${{m.max_agent_latency_ms}}ms`]
      ];
      document.getElementById("frameMetrics").innerHTML = metrics.map(([label, value]) => `<div class="metric"><strong>${{value}}</strong><span>${{label}}</span></div>`).join("");
    }}

    function renderHealth(frame) {{
      const s = REPLAY_DATA.summary;
      const p = REPLAY_DATA.product_metrics || {{}};
      const checks = [];
      checks.push(s.invalid_commands === 0 ? ok("No invalid commands in this match.") : danger(`${{s.invalid_commands}} invalid commands detected.`));
      checks.push(s.timeout_fallbacks === 0 ? ok("No timeout fallback detected.") : danger(`${{s.timeout_fallbacks}} timeout fallbacks detected.`));
      checks.push(s.p95_latency_ms < 500 ? ok(`p95 latency ${{s.p95_latency_ms}}ms is under 500ms target.`) : danger(`p95 latency ${{s.p95_latency_ms}}ms is above 500ms target.`));
      checks.push(s.p95_wall_tick_latency_ms < 750 ? ok(`Wall-tick p95 ${{s.p95_wall_tick_latency_ms}}ms is under 750ms.`) : danger(`Wall-tick p95 ${{s.p95_wall_tick_latency_ms}}ms is above 750ms.`));
      const low = Math.min(frame.team_stamina.home.min, frame.team_stamina.away.min);
      checks.push(low < 0.25 ? warning(`Low individual stamina on current frame: min ${{low}}.`) : ok(`Current min individual stamina: ${{low}}.`));
      if ((s.shots.home + s.shots.away) === 0) checks.push(warning("No shots recorded; check attacking prompt if this repeats."));
      checks.push((p.center_corridor_ratio || 0) <= 0.65 ? ok(`Center corridor ratio ${{p.center_corridor_ratio}}.`) : warning(`Center corridor ratio ${{p.center_corridor_ratio}} is high.`));
      checks.push((p.home_final_third_entries || 0) > 0 && (p.away_final_third_entries || 0) > 0 ? ok("Both teams reached a final third.") : warning("One team did not reach the final third enough."));
      checks.push((p.goal_events || 0) === (s.score.home + s.score.away) ? ok("Goal events match final score.") : warning("Goal events do not match final score."));
      checks.push((p.live_restart_events || 0) === 0 ? ok("Boundary restarts enter a dead-ball setup phase.") : danger(`${{p.live_restart_events}} restart event(s) appeared while play stayed live.`));
      checks.push((p.pass_events || 0) >= ((s.passes.home?.attempted || 0) + (s.passes.away?.attempted || 0)) ? ok("Pass attempts have replay events.") : warning("Some pass attempts have no replay event."));
      checks.push((p.final_whistle_events || 0) === 1 ? ok("Final whistle event is present.") : warning("Final whistle event is missing."));
      checks.push((p.large_ball_jumps || 0) <= Math.max(8, Math.ceil((REPLAY_DATA.ticks || 0) / 5)) ? ok(`Large ball jumps ${{p.large_ball_jumps || 0}}.`) : warning(`Large ball jumps ${{p.large_ball_jumps}}; use event trails to inspect long passes/shots.`));
      checks.push((p.ownerless_non_free_frames || 0) === 0 ? ok("Ownerless balls are marked free.") : danger(`${{p.ownerless_non_free_frames}} ownerless frames were not marked free.`));
      checks.push((p.max_ownerless_stretch || 0) <= 2 ? ok(`Max ownerless stretch ${{p.max_ownerless_stretch || 0}} frame(s).`) : warning(`Max ownerless stretch ${{p.max_ownerless_stretch}} frames.`));
      checks.push((p.ownerless_penalty_area_frames || 0) <= 2 ? ok(`Penalty-area loose ball frames ${{p.ownerless_penalty_area_frames || 0}}.`) : warning(`${{p.ownerless_penalty_area_frames}} ownerless frame(s) in a penalty area.`));
      checks.push((p.boundary_ownerless_frames || 0) === 0 ? ok("No ownerless ball remained on a boundary.") : danger(`${{p.boundary_ownerless_frames}} ownerless boundary frame(s).`));
      checks.push((p.max_static_ball_stretch || 0) <= 4 ? ok(`Max static-ball stretch ${{p.max_static_ball_stretch || 0}} frame(s).`) : warning(`Ball stayed static for ${{p.max_static_ball_stretch}} frames.`));
      checks.push((p.max_goalkeeper_owner_stretch || 0) <= 3 ? ok(`Max goalkeeper possession ${{p.max_goalkeeper_owner_stretch || 0}} frame(s).`) : warning(`Goalkeeper held possession for ${{p.max_goalkeeper_owner_stretch}} frames.`));
      const widths = p.median_team_width || {{ home: 0, away: 0 }};
      checks.push(widths.home >= 18 && widths.away >= 18 ? ok(`Median team width home ${{widths.home}}m / away ${{widths.away}}m.`) : warning(`Team shape is narrow: home ${{widths.home}}m / away ${{widths.away}}m.`));
      document.getElementById("healthCheck").innerHTML = checks.join("");
    }}

    function renderEvents(frame) {{
      const panel = document.getElementById("eventsPanel");
      if (!eventTimeline.length) {{
        panel.innerHTML = `<div class="ok">No major events in this match.</div>`;
        return;
      }}
      panel.innerHTML = eventTimeline.map(item => {{
        const summary = eventSummary(item.event);
        const current = item.frameIndex === frameIndex ? " current" : "";
        return `<button class="event${{current}}" type="button" data-frame="${{item.frameIndex}}">${{formatMatchClock(frames[item.frameIndex])}} · ${{summary.title}}<span>${{summary.detail}}</span></button>`;
      }}).join("");
      for (const item of panel.querySelectorAll("[data-frame]")) {{
        item.addEventListener("click", () => {{
          stop();
          renderFrame(Number(item.getAttribute("data-frame")));
        }});
      }}
    }}

    function buildEventTimeline() {{
      const items = [];
      frames.forEach((frame, index) => {{
        for (const event of frame.events || []) {{
          if (isTimelineEvent(event)) items.push({{ frameIndex: index, event }});
        }}
      }});
      return items;
    }}

    function isTimelineEvent(event) {{
      if (event.type === "restart") return ["corner", "goal_kick"].includes(event.kind);
      return ["goal", "save", "shot_wide", "shot_rebound", "pass_intercepted", "turnover", "duel_won", "final_whistle"].includes(event.type);
    }}

    function eventSummary(event) {{
      if (event.type === "goal") {{
        const scorer = event.own_goal_by ? `own goal by ${{playerName(event.own_goal_by)}}` : `${{playerName(event.scorer)}} finishes`;
        return {{ title: `${{teamLabel(event.team)}} GOAL`, detail: `${{scorer}}. Score ${{event.score.home}}-${{event.score.away}}; ${{teamLabel(event.restart_team)}} restart.` }};
      }}
      if (event.type === "save") return {{ title: `${{teamLabel(event.team)}} SAVE`, detail: `${{playerName(event.goalkeeper)}} stops ${{playerName(event.shot_by)}} and holds it.` }};
      if (event.type === "shot_wide") return {{ title: `${{teamLabel(event.team)}} WIDE`, detail: `${{playerName(event.shot_by)}} misses outside the posts. Goal kick.` }};
      if (event.type === "shot_rebound") return {{ title: `${{teamLabel(event.team)}} REBOUND`, detail: `${{playerName(event.shot_by)}} forces the ball back into play.` }};
      if (event.type === "pass_intercepted") return {{ title: `${{teamLabel(event.target_team)}} INTERCEPT`, detail: `${{playerName(event.interceptor)}} cuts out ${{playerName(event.passer)}}'s pass.` }};
      if (event.type === "turnover") return {{ title: `${{teamLabel(event.team)}} TURNOVER`, detail: event.won_by ? `${{playerName(event.won_by)}} wins it from ${{playerName(event.lost_by)}}.` : `${{playerName(event.lost_by)}} loses control.` }};
      if (event.type === "duel_won") return {{ title: `${{teamLabel(event.team)}} DUEL WON`, detail: `${{playerName(event.winner)}} dispossesses ${{playerName(event.dispossessed)}}.` }};
      if (event.type === "restart") return {{ title: `${{formatPhase(event.kind)}} ${{teamLabel(event.team)}}`, detail: `${{playerName(event.player)}} places the ball for the restart.` }};
      if (event.type === "final_whistle") return {{ title: "FULL TIME", detail: `Final score ${{event.score.home}}-${{event.score.away}}.` }};
      return {{ title: String(event.type || "event").toUpperCase(), detail: "" }};
    }}

    function renderCommands(frame) {{
      const resolutions = {{}};
      for (const resolution of frame.resolutions || []) resolutions[resolution.player_id] = resolution;
      const previousFrame = frames[Math.max(0, frameIndex - 1)] || frame;
      const previousPlayers = playerMap(previousFrame.players || []);
      const currentPlayers = playerMap(frame.players || []);
      let rows = "";
      if (frame.commands.length) {{
        rows = frame.commands.map(command => {{
        const target = command.target_player_id || (command.target_position ? `${{command.target_position.x.toFixed(1)}}, ${{command.target_position.y.toFixed(1)}}` : "-");
        const resolution = resolutions[command.player_id] || {{ status: "unknown", resolved_action: null, reason: "missing resolution" }};
        const current = currentPlayers[command.player_id];
        const previous = previousPlayers[command.player_id];
        const stamina = current && Number.isFinite(Number(current.stamina)) ? Number(current.stamina) : null;
        const previousStamina = previous && Number.isFinite(Number(previous.stamina)) ? Number(previous.stamina) : null;
        const staminaDelta = stamina !== null && previousStamina !== null ? stamina - previousStamina : null;
        const deltaText = staminaDelta === null ? "-" : `${{staminaDelta >= 0 ? "+" : ""}}${{staminaDelta.toFixed(3)}}`;
        const staminaText = stamina === null ? "-" : stamina.toFixed(3);
        const powerText = Number.isFinite(Number(command.power)) ? Number(command.power).toFixed(2) : "-";
        const riskText = Number.isFinite(Number(command.risk)) ? Number(command.risk).toFixed(2) : "-";
        return `<tr><td>${{command.player_id}}</td><td><strong>${{command.action}}</strong></td><td>${{resolution.status}}</td><td>${{resolution.resolved_action || "-"}}</td><td>${{staminaText}}</td><td>${{deltaText}}</td><td>${{powerText}}</td><td>${{riskText}}</td><td>${{target}}</td><td>${{resolution.reason || command.rationale || ""}}</td></tr>`;
        }}).join("");
      }} else if (frame.play_mode === "full_time") {{
        rows = `<tr><td colspan="10">Full time. No further commands.</td></tr>`;
      }} else {{
        rows = `<tr><td colspan="10">Initial frame. Press Play to inspect commands.</td></tr>`;
      }}
      document.getElementById("commandsBody").innerHTML = rows;
    }}

    function renderStamina(frame) {{
      document.getElementById("staminaPanel").innerHTML = ["home", "away"].map(team => {{
        const item = frame.team_stamina[team];
        const players = (frame.players || [])
          .filter(player => player.team === team)
          .sort((a, b) => String(a.id).localeCompare(String(b.id)))
          .map(player => {{
            const value = Math.max(0, Math.min(1, Number(player.stamina || 0)));
            return `<tr><td>${{playerName(player.id).replace(teamLabel(team) + " ", "")}}</td><td>${{value.toFixed(3)}}</td><td><progress max="1" value="${{value}}" style="width:100%;height:12px"></progress></td></tr>`;
          }}).join("");
        return `<div><h3>${{teamLabel(team)}}</h3><p>team aggregate avg ${{item.avg}} | lowest player ${{item.min}}</p><table><tbody>${{players}}</tbody></table></div>`;
      }}).join("");
    }}

    function renderActions(frame) {{
      document.getElementById("actionPanel").innerHTML = ["home", "away"].map(team => {{
        const counts = frame.metrics.action_counts[team] || {{}};
        const rows = Object.entries(counts).sort((a, b) => b[1] - a[1]).map(([action, count]) => `<tr><td>${{action}}</td><td>${{count}}</td></tr>`).join("");
        return `<div><h3>${{teamLabel(team)}}</h3><table><tbody>${{rows || "<tr><td>No actions yet</td><td>0</td></tr>"}}</tbody></table></div>`;
      }}).join("");
    }}

    function formatMatchClock(frame) {{
      const totalTicks = Math.max(1, Number(REPLAY_DATA.ticks || 1));
      const tick = Math.max(0, Math.min(totalTicks, Number(frame.tick || 0)));
      const minute = Math.round((tick / totalTicks) * 90);
      return `${{String(minute).padStart(2, "0")}}:00`;
    }}

    function formatPhase(value) {{
      const text = String(value || "live").replaceAll("_", " ");
      return text.toUpperCase();
    }}

    function teamLabel(team) {{
      return teams[team] || team || "-";
    }}

    function passRate(metrics, team) {{
      const attempted = metrics.passes_attempted[team] || 0;
      const completed = metrics.passes_completed[team] || 0;
      if (!attempted) return "0%";
      return `${{Math.round((completed / attempted) * 100)}}%`;
    }}

    function possessionShare(index) {{
      const owned = {{ home: 0, away: 0 }};
      for (let i = 0; i <= index; i += 1) {{
        const owner = frames[i]?.ball?.owner_player_id || "";
        if (owner.startsWith("home")) owned.home += 1;
        if (owner.startsWith("away")) owned.away += 1;
      }}
      const total = owned.home + owned.away;
      if (!total) return {{ home: "0%", away: "0%" }};
      return {{
        home: `${{Math.round((owned.home / total) * 100)}}%`,
        away: `${{Math.round((owned.away / total) * 100)}}%`
      }};
    }}

    function pointLabel(point) {{
      if (!point) return "-";
      return `${{Number(point.x).toFixed(1)}}, ${{Number(point.y).toFixed(1)}}`;
    }}

    function playerName(playerId) {{
      if (!playerId) return "-";
      const team = String(playerId).startsWith("home") ? "home" : String(playerId).startsWith("away") ? "away" : "";
      const suffix = String(playerId).split("-").slice(1).join("-");
      const names = {{
        gk: "Goalkeeper",
        def: "Defender",
        mid: "Midfielder",
        fwd1: "Inside Creator",
        fwd2: "Far-post Pivo"
      }};
      const role = names[suffix] || suffix || playerId;
      return team ? `${{teamLabel(team)}} ${{role}}` : role;
    }}

    function resolutionMap(frame) {{
      const output = {{}};
      for (const resolution of frame.resolutions || []) output[resolution.player_id] = resolution;
      return output;
    }}

    function labelFor(player) {{
      if (player.role === "goalkeeper") return "GK";
      if (player.id.includes("-def")) return "DF";
      if (player.id.includes("-mid")) return "MF";
      if (player.id.includes("-fwd1")) return "F1";
      if (player.id.includes("-fwd2")) return "F2";
      if (player.role === "midfielder") return "MF";
      return "FW";
    }}

    function actionGlyph(action) {{
      const icons = {{
        move: "MV",
        support: "S",
        dribble: "D",
        pass: "P",
        shoot: "SH",
        clear: "C",
        press: "!",
        intercept: "I",
        tackle: "T",
        mark: "M",
        hold: "H",
        receive: "R",
        claim: "CL",
        save: "SV",
        restart: "R",
        duel_won: "DW"
      }};
      return icons[action] || action.slice(0, 1).toUpperCase();
    }}

    function playerMap(players) {{
      const output = {{}};
      for (const player of players || []) output[player.id] = player;
      return output;
    }}

    function svg(name, attrs, text) {{
      const node = document.createElementNS("http://www.w3.org/2000/svg", name);
      for (const [key, value] of Object.entries(attrs)) node.setAttribute(key, String(value));
      if (text !== undefined) node.textContent = text;
      return node;
    }}

    function ok(text) {{ return `<div class="ok">${{text}}</div>`; }}
    function warning(text) {{ return `<div class="warning">${{text}}</div>`; }}
    function danger(text) {{ return `<div class="danger">${{text}}</div>`; }}
  </script>
</body>
</html>
"""
