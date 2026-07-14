from __future__ import annotations

from typing import Any

from .invocation import handle_invocation

try:
    from bedrock_agentcore.runtime import BedrockAgentCoreApp
except ImportError:  # pragma: no cover - optional workshop dependency
    BedrockAgentCoreApp = None  # type: ignore[assignment]


def invoke(payload: dict[str, Any]) -> dict[str, Any]:
    tournament_payload = dict(payload)
    tournament_payload["response_mode"] = "command"
    return handle_invocation(tournament_payload)


if BedrockAgentCoreApp is not None:
    app = BedrockAgentCoreApp()

    @app.entrypoint
    def agentcore_invoke(payload: dict[str, Any]) -> dict[str, Any]:
        return invoke(payload)
else:
    app = None


def main() -> None:
    if app is None:
        raise SystemExit("bedrock-agentcore is not installed. Run: python -m pip install -e '.[aws]'")
    app.run()


if __name__ == "__main__":
    main()
