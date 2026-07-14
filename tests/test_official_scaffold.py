import os

from agentic_football.official_scaffold import scaffold_official_agents


def test_scaffold_official_agents_creates_five_thin_wrappers(tmp_path) -> None:
    created = scaffold_official_agents(tmp_path)

    assert {path.name for path in created} == {"ai-gk", "ai-def", "ai-mid", "ai-fwd1", "ai-fwd2"}
    for path in created:
        assert (path / "src" / "main.py").exists()
        assert (path / "src" / "agentic_football" / "official_adapter.py").exists()
        assert (path / "requirements.txt").read_text(encoding="utf-8").count("bedrock-agentcore") >= 1
        template = (path / ".bedrock_agentcore.yaml.template").read_text(encoding="utf-8")
        assert "entrypoint: src/main.py" in template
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
