"""The HTTP app: ``POST /v1/score``, the alert API and a small server-rendered operations screen.

Needs the `serve` extra (fastapi, uvicorn, jinja2; httpx for the replay and the tests). Every route except ``/healthz``, the
login page and the static files needs an API key: the ``X-API-Key`` header or ``Authorization: Bearer <key>`` for the JSON
API, or the cookie set by the login page for the screen. Request bodies are read with a size cap, hits are rate limited per
key, and the screen sends a strict content security policy.
"""

from __future__ import annotations

import hashlib
import hmac
import json
import logging
import math
import secrets
import time
from collections.abc import Callable, Sequence
from datetime import datetime, timezone
from pathlib import Path
from typing import Any
from urllib.parse import parse_qs

from fastapi import FastAPI, HTTPException, Query, Request
from fastapi import Path as PathParam
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import HTMLResponse, RedirectResponse, Response
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates
from pydantic import ValidationError

from ..schema import AgentRiskResponse, AgentTelemetryContext, AgentToolProposal, Event, Score
from .limits import RateLimiter
from .scoring import EventTimeError, Scorer
from .service import DecisionService, EventIdConflict

__all__ = ["MIN_KEY_LENGTH", "create_app"]

MIN_KEY_LENGTH = 16
SESSION_SECONDS = 8 * 3600
COOKIE = "fk_session"
_HERE = Path(__file__).parent
_CSP = (
    "default-src 'none'; script-src 'self'; style-src 'self'; img-src 'self'; connect-src 'self'; "
    "form-action 'self'; base-uri 'none'; frame-ancestors 'none'"
)
_log = logging.getLogger("fraudkernel.serve")
_MAX_DB_INT = 2**63 - 1  # SQLite integers are signed 64-bit; anything larger is a 422, never an OverflowError
_ALERT_ID = PathParam(ge=1, le=_MAX_DB_INT)


def _digest(key: str) -> bytes:
    return hashlib.sha256(key.encode("utf-8")).digest()


def _parse_label_time(raw: Any) -> datetime | float | None:
    """Validate optional ``label_time`` before any DB write so invalid values return HTTP 422."""
    if raw is None:
        return None
    if isinstance(raw, bool):
        raise HTTPException(422, "label_time must be an ISO timestamp string or finite Unix seconds")
    if isinstance(raw, (int, float)):
        val = float(raw)
        if not math.isfinite(val):
            raise HTTPException(422, "label_time must be finite")
        return val
    if isinstance(raw, str):
        text = raw.strip()
        if not text:
            raise HTTPException(422, "label_time must not be empty")
        try:
            dt = datetime.fromisoformat(text.replace("Z", "+00:00"))
        except ValueError:
            raise HTTPException(422, "label_time must be a valid ISO-8601 timestamp or finite Unix seconds") from None
        return dt if dt.tzinfo is not None else dt.replace(tzinfo=timezone.utc)
    raise HTTPException(422, "label_time must be an ISO timestamp string or finite Unix seconds")


def create_app(
    scorer: Scorer,
    *,
    api_keys: Sequence[str] = (),
    require_auth: bool = True,
    service: DecisionService | None = None,
    alert_threshold: float | None = None,
    max_body_bytes: int = 65_536,
    rate_limit_per_minute: int = 600,
    login_limit_per_minute: int = 10,
    clock: Callable[[], float] = time.monotonic,
    cookie_secure: bool = False,
) -> FastAPI:
    """Build the app around a :class:`Scorer`.

    Auth is on by default: with ``require_auth`` true at least one key of ``MIN_KEY_LENGTH`` characters is needed, and there
    is no built-in default key. ``require_auth=False`` is for a throwaway local experiment only. A prepared
    :class:`DecisionService` (store, log file, threshold) can be passed in; otherwise an in-memory one is made.
    """
    keys = [k for k in api_keys if k]
    if require_auth:
        if not keys:
            raise ValueError("no API key configured: pass api_keys, or require_auth=False for a local experiment")
        short = [k for k in keys if len(k) < MIN_KEY_LENGTH]
        if short:
            raise ValueError(f"API keys must be at least {MIN_KEY_LENGTH} characters")
    digests = [_digest(k) for k in keys]
    svc = service if service is not None else DecisionService(scorer, alert_threshold=alert_threshold)
    api_limiter = RateLimiter(rate_limit_per_minute, 60.0, clock)
    login_limiter = RateLimiter(login_limit_per_minute, 60.0, clock)
    sessions: dict[str, tuple[str, float]] = {}
    templates = Jinja2Templates(directory=str(_HERE / "templates"))  # autoescape is on for .html

    app = FastAPI(title="fraudkernel serve", version="1", docs_url=None, redoc_url=None, openapi_url=None)
    app.state.service = svc
    app.mount("/static", StaticFiles(directory=str(_HERE / "static")), name="static")

    # -- auth, limits, body ---------------------------------------------------------------------------------------------

    def match_key(candidate: str) -> str | None:
        """A stable id for the matching key (never the key itself), or None. Compares in constant time."""
        d, found = _digest(candidate), None
        for i, known in enumerate(digests):
            if hmac.compare_digest(d, known):
                found = f"key{i}"
        return found

    def header_key(request: Request) -> str | None:
        got = request.headers.get("x-api-key")
        if got is None:
            auth = request.headers.get("authorization", "")
            got = auth[7:].strip() if auth.lower().startswith("bearer ") else None
        return None if got is None else match_key(got)

    def session_principal(request: Request) -> str | None:
        tok = request.cookies.get(COOKIE)
        rec = sessions.get(tok) if tok else None
        if rec is None:
            return None
        if rec[1] < clock():
            sessions.pop(tok or "", None)
            return None
        return rec[0]

    def unauthorized() -> HTTPException:
        return HTTPException(401, "missing or invalid API key", headers={"WWW-Authenticate": 'Bearer realm="fraudkernel"'})

    def limited(principal: str, bucket: str) -> None:
        """Count a hit against ``principal``'s ``bucket`` (the JSON API and the screen each have their own quota)."""
        ok, wait = api_limiter.check(f"{principal}:{bucket}")
        if not ok:
            raise HTTPException(429, "rate limit exceeded", headers={"Retry-After": str(int(wait) + 1)})

    def api_auth(request: Request) -> str:
        principal = header_key(request) if require_auth else "open"
        if principal is None:
            raise unauthorized()
        limited(principal, "api")
        return principal

    def ui_auth(request: Request) -> str:
        principal = "open" if not require_auth else session_principal(request) or header_key(request)
        if principal is None:
            raise unauthorized()
        limited(principal, "ui")
        return principal

    async def read_body(request: Request) -> bytes:
        """The request body, refusing more than ``max_body_bytes`` while streaming (a lying Content-Length is not trusted)."""
        declared = request.headers.get("content-length")
        if declared is not None and declared.isdigit() and int(declared) > max_body_bytes:
            raise HTTPException(413, f"request body over {max_body_bytes} bytes")
        buf = bytearray()
        async for chunk in request.stream():
            buf += chunk
            if len(buf) > max_body_bytes:
                raise HTTPException(413, f"request body over {max_body_bytes} bytes")
        return bytes(buf)

    def need_htmx(request: Request) -> None:
        if request.headers.get("hx-request") != "true":  # a cross-site form cannot set this header
            raise HTTPException(403, "screen actions must come from the screen")

    @app.middleware("http")
    async def headers(request: Request, call_next: Callable[..., Any]) -> Response:
        response: Response = await call_next(request)
        response.headers.setdefault("X-Content-Type-Options", "nosniff")
        response.headers.setdefault("Referrer-Policy", "no-referrer")
        if not request.url.path.startswith("/static/"):
            response.headers.setdefault("Cache-Control", "no-store")
            response.headers.setdefault("Content-Security-Policy", _CSP)
        return response

    # -- JSON API -------------------------------------------------------------------------------------------------------

    @app.get("/healthz")
    def healthz() -> dict[str, str]:
        return {"status": "ok"}

    @app.post("/v1/score", response_model=Score)
    async def v1_score(request: Request) -> Score:
        api_auth(request)
        body = await read_body(request)
        try:
            event = Event.model_validate_json(body)
        except ValidationError as exc:
            raise HTTPException(422, exc.errors(include_url=False, include_context=False, include_input=False)) from exc
        try:
            return await run_in_threadpool(svc.score, event)
        except EventTimeError as exc:
            raise HTTPException(422, str(exc)) from None
        except EventIdConflict as exc:
            raise HTTPException(409, str(exc)) from None
        except Exception:  # noqa: BLE001 - one bad event must not take the service down, and the cause stays in the server log
            _log.exception("scoring failed for event %s", event.event_id)
            raise HTTPException(500, "scoring failed") from None

    @app.post("/v1/agent-risk/score", response_model=AgentRiskResponse)
    async def v1_agent_risk_score(request: Request) -> AgentRiskResponse:
        api_auth(request)
        body = await read_body(request)
        try:
            payload = json.loads(body)
        except (ValueError, RecursionError):
            raise HTTPException(422, "body must be valid JSON") from None
        if not isinstance(payload, dict):
            raise HTTPException(422, "body must be a JSON object")
        if "proposal" in payload:
            raw_proposal = payload.get("proposal")
            raw_telemetry = payload.get("telemetry")
            if raw_telemetry is None:
                raw_telemetry = payload.get("snapshot")
        else:
            raw_proposal = payload
            raw_telemetry = None
        if not isinstance(raw_proposal, dict):
            raise HTTPException(422, "proposal must be a JSON object")
        if raw_telemetry is not None and not isinstance(raw_telemetry, dict):
            raise HTTPException(422, "telemetry/snapshot must be a JSON object when provided")
        try:
            proposal = AgentToolProposal.from_wire(raw_proposal)
            telemetry = None if raw_telemetry is None else AgentTelemetryContext.from_wire(raw_telemetry)
        except ValidationError as exc:
            raise HTTPException(422, exc.errors(include_url=False, include_context=False, include_input=False)) from exc
        except (TypeError, ValueError) as exc:
            raise HTTPException(422, str(exc)) from None
        try:
            return await run_in_threadpool(svc.score_agent_proposal, proposal, telemetry)
        except EventTimeError as exc:
            raise HTTPException(422, str(exc)) from None
        except EventIdConflict as exc:
            raise HTTPException(409, str(exc)) from None
        except Exception:  # noqa: BLE001 - keep internal details out of HTTP responses
            _log.exception("agent-risk scoring failed for proposal %s", proposal.proposal_id)
            raise HTTPException(500, "scoring failed") from None

    @app.get("/v1/stats")
    def v1_stats(request: Request) -> dict[str, Any]:
        api_auth(request)
        return svc.stats()

    @app.get("/v1/alerts")
    def v1_alerts(
        request: Request,
        status: str | None = None,
        limit: int = Query(50, ge=1, le=1000),
        offset: int = Query(0, ge=0, le=_MAX_DB_INT),
    ) -> list[dict[str, Any]]:
        api_auth(request)
        if status not in (None, "open", "fraud", "legit"):
            raise HTTPException(422, "status must be open, fraud or legit")
        return svc.store.list(status, limit, offset)

    @app.get("/v1/alerts/{alert_id}")
    def v1_alert(request: Request, alert_id: int = _ALERT_ID) -> dict[str, Any]:
        api_auth(request)
        a = svc.store.get(alert_id)
        if a is None:
            raise HTTPException(404, "no such alert")
        return a

    @app.post("/v1/alerts/{alert_id}/label")
    async def v1_label(request: Request, alert_id: int = _ALERT_ID) -> dict[str, Any]:
        api_auth(request)
        try:
            payload = json.loads(await read_body(request) or b"{}")
        except (ValueError, RecursionError):
            raise HTTPException(422, 'body must be JSON like {"label": "fraud"}') from None
        label = payload.get("label") if isinstance(payload, dict) else None
        if label not in ("fraud", "legit"):
            raise HTTPException(422, "label must be 'fraud' or 'legit'")
        label_time = payload.get("label_time") if isinstance(payload, dict) else None
        parsed_label_time = _parse_label_time(label_time)
        # Keep SQLite work off the event loop (only runs after label_time passes validation).
        a = await run_in_threadpool(svc.label_alert, alert_id, label, label_time=parsed_label_time)
        if a is None:
            raise HTTPException(404, "no such alert")
        return a

    # -- the operations screen ------------------------------------------------------------------------------------------

    def page(request: Request, name: str, **ctx: Any) -> HTMLResponse:
        return templates.TemplateResponse(request, name, ctx)

    @app.get("/login", response_class=HTMLResponse)
    def login_form(request: Request) -> HTMLResponse:
        return page(request, "login.html", error=None)

    @app.post("/login")
    async def login(request: Request) -> Response:
        ok, wait = login_limiter.check(request.client.host if request.client else "unknown")
        if not ok:
            raise HTTPException(429, "too many login attempts", headers={"Retry-After": str(int(wait) + 1)})
        form = parse_qs((await read_body(request)).decode("utf-8", "replace"))
        principal = match_key(form.get("key", [""])[0]) if require_auth else "open"
        if principal is None:
            return templates.TemplateResponse(request, "login.html", {"error": "That key was not accepted."}, status_code=401)
        token = secrets.token_urlsafe(32)
        sessions[token] = (principal, clock() + SESSION_SECONDS)
        resp = RedirectResponse("/", status_code=303)
        resp.set_cookie(COOKIE, token, max_age=SESSION_SECONDS, httponly=True, samesite="strict", secure=cookie_secure, path="/")
        return resp

    def _login_redirect(request: Request) -> Response | None:
        try:
            ui_auth(request)
        except HTTPException as exc:
            if exc.status_code == 401:
                return RedirectResponse("/login", status_code=303)
            raise
        return None

    @app.get("/", response_class=HTMLResponse)
    def screen(request: Request) -> Response:
        return _login_redirect(request) or page(request, "index.html", stats=svc.stats())

    @app.get("/ui/stats", response_class=HTMLResponse)
    def ui_stats(request: Request) -> HTMLResponse:
        ui_auth(request)
        return page(request, "_stats.html", stats=svc.stats())

    def alerts_partial(request: Request, status: str) -> HTMLResponse:
        shown = None if status == "all" else status
        return page(request, "_alerts.html", alerts=svc.store.list(shown, 100), status=status)

    @app.get("/ui/alerts", response_class=HTMLResponse)
    def ui_alerts(request: Request, status: str = "open") -> HTMLResponse:
        ui_auth(request)
        if status not in ("open", "fraud", "legit", "all"):
            raise HTTPException(422, "unknown status")
        return alerts_partial(request, status)

    @app.get("/ui/alerts/{alert_id}", response_class=HTMLResponse)
    def ui_alert(request: Request, alert_id: int = _ALERT_ID) -> HTMLResponse:
        ui_auth(request)
        a = svc.store.get(alert_id)
        if a is None:
            raise HTTPException(404, "no such alert")
        return page(request, "_detail.html", a=a)

    @app.post("/ui/alerts/{alert_id}/label", response_class=HTMLResponse)
    def ui_label(request: Request, label: str, alert_id: int = _ALERT_ID, status: str = "open") -> HTMLResponse:
        ui_auth(request)
        need_htmx(request)
        if label not in ("fraud", "legit") or status not in ("open", "fraud", "legit", "all"):
            raise HTTPException(422, "bad label or status")
        if svc.label_alert(alert_id, label) is None:
            raise HTTPException(404, "no such alert")
        return alerts_partial(request, status)

    return app
