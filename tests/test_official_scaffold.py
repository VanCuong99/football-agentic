import os

from agentic_football.official_scaffold import scaffold_official_agents


EXPECTED_GK_AGENTCORE_TEMPLATE = """default_agent: ai_gk_agent
agents:
  ai_gk_agent:
    name: ai_gk_agent
    entrypoint: src/main.py
    deployment_type: direct_code_deploy
    runtime_type: PYTHON_3_10
    platform: linux/arm64
    container_runtime: null
    source_path: .
    aws:
      account: "${AWS_ACCOUNT_ID}"
      execution_role_auto_create: true
      region: ${AWS_DEFAULT_REGION}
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


def test_scaffold_official_agents_creates_five_thin_wrappers(tmp_path) -> None:
    created = scaffold_official_agents(tmp_path)

    assert {path.name for path in created} == {"ai-gk", "ai-def", "ai-mid", "ai-fwd1", "ai-fwd2"}
    for path in created:
        assert (path / "src" / "main.py").exists()
        assert (path / "src" / "agentic_football" / "official_adapter.py").exists()
        assert (path / "requirements.txt").read_text(encoding="utf-8").count("bedrock-agentcore") >= 1
        template = (path / ".bedrock_agentcore.yaml.template").read_text(encoding="utf-8")
        assert "entrypoint: src/main.py" in template
    assert (tmp_path / "ai-gk" / ".bedrock_agentcore.yaml.template").read_text(encoding="utf-8") == EXPECTED_GK_AGENTCORE_TEMPLATE
    deploy_script = tmp_path / "deploy-all.sh"
    assert deploy_script.exists()
    assert os.access(deploy_script, os.X_OK)
    deploy = deploy_script.read_text(encoding="utf-8")
    assert "AWS_ACCOUNT_ID" in deploy
    assert ".bedrock_agentcore.yaml.template" in deploy
    assert "agentcore deploy --auto-update-on-conflict" in deploy
    assert "$BUILD_DIR/$agent" in deploy


def test_scaffold_wrapper_forces_player_id(tmp_path) -> None:
    scaffold_official_agents(tmp_path)

    main = (tmp_path / "ai-fwd2" / "src" / "main.py").read_text(encoding="utf-8")

    assert "MY_PLAYER_ID = 4" in main
    assert 'prompt_data["myPlayers"] = [MY_PLAYER_ID]' in main
