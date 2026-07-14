from __future__ import annotations

import json
from typing import Any

from .official_adapter import handle_official_invocation, official_fallback_commands

try:
    from bedrock_agentcore.runtime import BedrockAgentCoreApp
except ImportError:  # pragma: no cover - optional workshop dependency
    BedrockAgentCoreApp = None  # type: ignore[assignment]


def invoke(payload: dict[str, Any]) -> list[dict[str, Any]]:
    try:
        return handle_official_invocation(payload)
    except Exception:
        return official_fallback_commands(payload, reason="official app fallback")


if BedrockAgentCoreApp is not None:
    app = BedrockAgentCoreApp()

    @app.entrypoint
    async def agentcore_invoke(payload: dict[str, Any], context: Any = None):
        try:
            yield json.dumps(invoke(payload))
        except Exception:
            yield json.dumps(official_fallback_commands(payload, reason="agentcore outer fallback"))
else:
    app = None


def main() -> None:
    if app is None:
        raise SystemExit("bedrock-agentcore is not installed. Run: python -m pip install -e '.[aws]'")
    app.run()


if __name__ == "__main__":
    main()
