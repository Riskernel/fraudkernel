"""A bearer-token guard in front of the MCP streamable HTTP app.

The MCP server forwards the operator's API key to the scoring service, so anyone who can reach its HTTP port acts with
that key. The CLI therefore binds loopback only, unless a token is set; with a token every request must carry it.
"""

from __future__ import annotations

import hmac
from typing import Any

__all__ = ["build_http_app", "is_loopback", "token_matches"]

LOOPBACK_HOSTS = frozenset({"127.0.0.1", "localhost", "::1"})  # the hosts the MCP SDK protects against DNS rebinding


def is_loopback(host: str) -> bool:
    """True only for the exact names the SDK treats as local; "127.0.0.5" and "0.0.0.0" are not."""
    return host in LOOPBACK_HOSTS


def token_matches(header: str | None, token: str) -> bool:
    """Constant-time check of an `Authorization: Bearer <token>` header value."""
    if header is None:
        return False
    return hmac.compare_digest(header.encode("utf-8"), f"Bearer {token}".encode())


class BearerGuard:
    """Pure ASGI wrapper: lifespan passes through, every http or websocket request needs the bearer token."""

    def __init__(self, app: Any, token: str) -> None:
        self.app = app
        self.token = token

    async def __call__(self, scope: Any, receive: Any, send: Any) -> None:
        kind = scope["type"]
        if kind not in ("http", "websocket"):
            await self.app(scope, receive, send)
            return
        header = None
        for name, value in scope.get("headers", []):
            if name == b"authorization":
                header = value.decode("latin-1")
                break
        if token_matches(header, self.token):
            await self.app(scope, receive, send)
            return
        if kind == "websocket":
            await receive()
            await send({"type": "websocket.close", "code": 1008})
            return
        body = b'{"error":"unauthorized"}'
        await send(
            {
                "type": "http.response.start",
                "status": 401,
                "headers": [
                    (b"content-type", b"application/json"),
                    (b"content-length", str(len(body)).encode()),
                    (b"www-authenticate", b"Bearer"),
                ],
            }
        )
        await send({"type": "http.response.body", "body": body})


def build_http_app(server: Any, host: str, token: str | None) -> Any:
    """The server's streamable HTTP app, wrapped in the bearer guard when a token is set."""
    app = server.streamable_http_app(host=host)
    return BearerGuard(app, token) if token else app
