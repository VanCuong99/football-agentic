from __future__ import annotations

import argparse
import json
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any

from pydantic import ValidationError

from .invocation import handle_invocation


class InvocationHandler(BaseHTTPRequestHandler):
    server_version = "AgenticFootballHTTP/0.1"

    def do_GET(self) -> None:
        if self.path == "/health":
            self._send_json({"ok": True})
            return
        self._send_json({"error": "not found"}, status=404)

    def do_POST(self) -> None:
        if self.path != "/invocations":
            self._send_json({"error": "not found"}, status=404)
            return
        try:
            length = int(self.headers.get("content-length", "0"))
            body = self.rfile.read(length)
            payload = json.loads(body.decode("utf-8"))
            response = handle_invocation(payload)
            self._send_json(response)
        except json.JSONDecodeError as exc:
            self._send_json({"error": "invalid json", "details": str(exc)}, status=400)
        except ValidationError as exc:
            self._send_json({"error": "validation error", "details": exc.errors()}, status=422)
        except Exception as exc:  # noqa: BLE001
            self._send_json({"error": "internal error", "details": str(exc)}, status=500)

    def log_message(self, format: str, *args: Any) -> None:
        return

    def _send_json(self, payload: dict[str, Any], status: int = 200) -> None:
        body = json.dumps(payload, separators=(",", ":")).encode("utf-8")
        self.send_response(status)
        self.send_header("content-type", "application/json")
        self.send_header("content-length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)


def run_server(host: str = "127.0.0.1", port: int = 8080) -> None:
    httpd = ThreadingHTTPServer((host, port), InvocationHandler)
    print(f"Agentic Football invocation server listening on http://{host}:{port}")
    httpd.serve_forever()


def main() -> None:
    parser = argparse.ArgumentParser(description="Run local Agentic Football invocation server.")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", default=8080, type=int)
    args = parser.parse_args()
    run_server(host=args.host, port=args.port)


if __name__ == "__main__":
    main()
