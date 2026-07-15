from __future__ import annotations

import json
import shutil
from pathlib import Path


AGENTS = [
    ("ai-gk", "ai_gk_agent", 0, "us.amazon.nova-micro-v1:0"),
    ("ai-def", "ai_def_agent", 1, "us.amazon.nova-lite-v1:0"),
    ("ai-mid", "ai_mid_agent", 2, "us.amazon.nova-pro-v1:0"),
    ("ai-fwd1", "ai_fwd1_agent", 3, "us.amazon.nova-micro-v1:0"),
    ("ai-fwd2", "ai_fwd2_agent", 4, "us.amazon.nova-lite-v1:0"),
]


REQUIREMENTS = """pydantic>=2.7,<3
strands-agents>=1.13.0
bedrock-agentcore>=1.0.3
bedrock-agentcore-starter-toolkit>=0.3.2
aws-opentelemetry-distro>=0.10.0
"""


def scaffold_official_agents(output_dir: str | Path, project_root: str | Path | None = None) -> list[Path]:
    root = Path(project_root) if project_root is not None else Path(__file__).resolve().parents[2]
    output = Path(output_dir)
    package_src = root / "src" / "agentic_football"
    created: list[Path] = []
    for agent_dir, agent_name, player_id, model_id in AGENTS:
        target = output / agent_dir
        src_dir = target / "src"
        package_target = src_dir / "agentic_football"
        if package_target.exists():
            shutil.rmtree(package_target)
        package_target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copytree(package_src, package_target)
        (src_dir / "main.py").write_text(render_main(player_id, model_id), encoding="utf-8")
        (target / "requirements.txt").write_text(REQUIREMENTS, encoding="utf-8")
        (target / ".bedrock_agentcore.yaml.template").write_text(render_agentcore_template(agent_name), encoding="utf-8")
        created.append(target)
    deploy_script = output / "deploy-all.sh"
    deploy_script.write_text(render_deploy_all(), encoding="utf-8")
    deploy_script.chmod(0o755)
    return created


def render_main(player_id: int, model_id: str) -> str:
    return f'''from __future__ import annotations

import json
import os
from typing import Any

from bedrock_agentcore.runtime import BedrockAgentCoreApp
from agentic_football.official_adapter import handle_official_invocation, parse_official_prompt

MY_PLAYER_ID = {player_id}
DEFAULT_MODEL_ID = "{model_id}"

os.environ.setdefault("AFC_AGENT_ENGINE", "strands")
os.environ.setdefault("AFC_BEDROCK_MODEL_ID", DEFAULT_MODEL_ID)

app = BedrockAgentCoreApp()


@app.entrypoint
async def invoke(payload: dict[str, Any], context: Any = None):
    prompt_data = parse_official_prompt(payload)
    prompt_data["myPlayers"] = [MY_PLAYER_ID]
    patched_payload = dict(payload)
    patched_payload["prompt"] = json.dumps(prompt_data, separators=(",", ":"))
    yield json.dumps(handle_official_invocation(patched_payload), separators=(",", ":"))


if __name__ == "__main__":
    app.run()
'''


def render_agentcore_template(agent_name: str) -> str:
    return f"""default_agent: {agent_name}
agents:
  {agent_name}:
    name: {agent_name}
    entrypoint: src/main.py
    deployment_type: direct_code_deploy
    runtime_type: PYTHON_3_10
    platform: linux/arm64
    container_runtime: null
    source_path: .
    aws:
      account: "${{AWS_ACCOUNT_ID}}"
      execution_role_auto_create: true
      region: ${{AWS_DEFAULT_REGION}}
      ecr_repository: null
      ecr_auto_create: false
      s3_auto_create: true
      network_configuration:
        network_mode: PUBLIC
        network_mode_config: null
      protocol_configuration:
        server_protocol: HTTP
      observability:
        enabled: true
      lifecycle_configuration:
        idle_runtime_session_timeout: null
        max_lifetime: null
    memory:
      mode: NO_MEMORY
    identity:
      credential_providers: []
      workload: null
    aws_jwt:
      enabled: false
      audiences: []
      signing_algorithm: ES384
      issuer_url: null
      duration_seconds: 300
    request_header_configuration: null
    oauth_configuration: null
    api_key_env_var_name: null
    api_key_credential_provider_name: null
    is_generated_by_agentcore_create: false
"""


def render_deploy_all() -> str:
    agent_dirs = " ".join(agent[0] for agent in AGENTS)
    return f"""#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${{BASH_SOURCE[0]}}")" && pwd)"
BUILD_DIR="$SCRIPT_DIR/_build"
AWS_DEFAULT_REGION="${{AWS_DEFAULT_REGION:-us-east-1}}"
export AWS_DEFAULT_REGION

if ! command -v agentcore >/dev/null 2>&1; then
  echo "ERROR: agentcore CLI not found. Install: pip install bedrock-agentcore-starter-toolkit" >&2
  exit 1
fi

if ! command -v aws >/dev/null 2>&1; then
  echo "ERROR: aws CLI not found. Configure AWS credentials before deploy." >&2
  exit 1
fi

if ! command -v rsync >/dev/null 2>&1; then
  echo "ERROR: rsync not found. It is required for staging source files." >&2
  exit 1
fi

AWS_ACCOUNT_ID="$(aws sts get-caller-identity --query Account --output text 2>/dev/null)" || {{
  echo "ERROR: could not resolve AWS_ACCOUNT_ID from current credentials." >&2
  exit 1
}}
export AWS_ACCOUNT_ID

cleanup() {{
  rm -rf "$BUILD_DIR"
}}
trap cleanup EXIT

AGENTS=({agent_dirs})
if [[ "$#" -gt 0 ]]; then
  AGENTS=("$@")
fi

for agent in "${{AGENTS[@]}}"; do
  AGENT_SRC="$SCRIPT_DIR/$agent"
  STAGE="$BUILD_DIR/$agent"
  if [[ ! -d "$AGENT_SRC" ]]; then
    echo "ERROR: agent directory not found: $AGENT_SRC" >&2
    exit 1
  fi

  echo "Deploying $agent to account $AWS_ACCOUNT_ID in $AWS_DEFAULT_REGION"
  rm -rf "$STAGE"
  mkdir -p "$STAGE/src"
  cp "$AGENT_SRC/src/main.py" "$STAGE/src/main.py"
  rsync -a --exclude='__pycache__' "$AGENT_SRC/src/agentic_football/" "$STAGE/src/agentic_football/"
  cp "$AGENT_SRC/requirements.txt" "$STAGE/requirements.txt"
  sed \\
    -e "s|\\${{AWS_ACCOUNT_ID}}|$AWS_ACCOUNT_ID|g" \\
    -e "s|\\${{AWS_DEFAULT_REGION}}|$AWS_DEFAULT_REGION|g" \\
    "$AGENT_SRC/.bedrock_agentcore.yaml.template" > "$STAGE/.bedrock_agentcore.yaml"
  (cd "$STAGE" && agentcore deploy --auto-update-on-conflict)
done
"""
