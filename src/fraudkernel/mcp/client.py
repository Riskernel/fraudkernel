"""The interface the MCP tools use to reach the scoring API, and an HTTP adapter for it.

The adapter targets the `serve` package's routes (all JSON; the key goes in an `x-api-key` header). The scoring API takes
the event as the whole body and answers with a `Score` (no alert id); the list route returns a bare list whose states are open,
fraud and legit. A redirect is an error, never followed, so the key stays with the host it was configured for:

====================================  ==========================================================================
`POST /v1/score`                      body: an event (the `Event` contract) plus an optional `detector` name
`GET /v1/alerts?status=&limit=`       query: `status` (open, labeled or all), `limit`, optional `min_score`
`GET /v1/alerts/{alert_id}`           one alert with its reason codes and evidence rows
`POST /v1/alerts/{alert_id}/label`    body: `label` (fraud or legit) and an optional `note`
====================================  ==========================================================================

Every method returns a plain JSON-able dict and raises :class:`ServeError` when the API refuses or cannot be reached.
"""

from __future__ import annotations

import json
import urllib.error
import urllib.parse
import urllib.request
from collections.abc import Mapping
from typing import IO, Any, Protocol, runtime_checkable

__all__ = ["HttpServeClient", "ServeClient", "ServeError"]


class ServeError(Exception):
    """The scoring API refused a request (`status` is the HTTP status) or could not be reached (`status` is 0)."""

    def __init__(self, status: int, message: str) -> None:
        super().__init__(message)
        self.status = status
        self.message = message


@runtime_checkable
class ServeClient(Protocol):
    """What the MCP tools need from the scoring API. Implement these four methods to plug in another backend."""

    def score_event(self, event: Mapping[str, Any], *, detector: str | None = None) -> dict[str, Any]:
        """Score one event. Returns `event_id`, `score`, `reasons`, `model_version`, `policy_version`; a backend that queues
        alerts adds `alert_id` (or None). The HTTP scoring API does not return one."""
        ...

    def list_alerts(self, *, status: str = "open", limit: int = 20, min_score: float | None = None) -> dict[str, Any]:
        """List alerts, riskiest first. Returns `{"alerts": [...], "count": n}`."""
        ...

    def get_alert(self, alert_id: str) -> dict[str, Any]:
        """One alert: `event_id`, `score`, `status`, `reasons`, and the id under `alert_id` or `id` (backend dependent). The
        demo backend adds `label` and `evidence` (a list of event rows)."""
        ...

    def label_alert(self, alert_id: str, label: str, note: str = "") -> dict[str, Any]:
        """Record an analyst's verdict (`fraud` or `legit`). Returns the updated alert. The note is optional and only some
        backends keep it."""
        ...


class _NoRedirect(urllib.request.HTTPRedirectHandler):
    """Refuse every redirect: following one would resend the `x-api-key` header to whatever host the answer names."""

    def redirect_request(self, req: Any, fp: IO[bytes], code: int, msg: str, headers: Any, newurl: str) -> None:
        return None


_OPENER = urllib.request.build_opener(_NoRedirect)


class HttpServeClient:
    """A thin standard-library HTTP adapter for the scoring API (no extra dependency). It never follows a redirect."""

    def __init__(
        self, base_url: str, *, timeout: float = 30.0, api_key: str | None = None, headers: Mapping[str, str] | None = None
    ) -> None:
        if not base_url.startswith(("http://", "https://")):
            raise ValueError(f"base_url must start with http:// or https://, got {base_url!r}")
        self.base_url = base_url.rstrip("/")
        self.timeout = timeout
        self.headers = {"Accept": "application/json", **({"x-api-key": api_key} if api_key else {}), **(headers or {})}

    def _call(
        self, method: str, path: str, *, query: Mapping[str, Any] | None = None, body: Any = None, as_list: bool = False
    ) -> dict[str, Any]:
        url = self.base_url + path
        if query:
            clean = {k: v for k, v in query.items() if v is not None}
            if clean:
                url += "?" + urllib.parse.urlencode(clean)
        data = None
        headers = dict(self.headers)
        if body is not None:
            data = json.dumps(body).encode("utf-8")
            headers["Content-Type"] = "application/json"
        req = urllib.request.Request(url, data=data, headers=headers, method=method)  # noqa: S310 (scheme checked in __init__)
        try:
            with _OPENER.open(req, timeout=self.timeout) as resp:
                raw = resp.read().decode("utf-8")
        except urllib.error.HTTPError as exc:
            raise ServeError(exc.code, _detail(exc.read().decode("utf-8", "replace"), exc.reason)) from exc
        except (urllib.error.URLError, TimeoutError, OSError) as exc:
            reason = getattr(exc, "reason", exc)
            raise ServeError(0, f"cannot reach the scoring API at {self.base_url}: {reason}") from exc
        try:
            out = json.loads(raw) if raw else {}
        except ValueError as exc:
            raise ServeError(502, f"the scoring API returned something that is not JSON: {raw[:120]!r}") from exc
        if as_list and isinstance(out, list):
            return {"items": out}
        if not isinstance(out, dict):
            raise ServeError(502, f"the scoring API returned {type(out).__name__}, expected a JSON object")
        return out

    def score_event(self, event: Mapping[str, Any], *, detector: str | None = None) -> dict[str, Any]:
        if detector is not None:
            raise ServeError(422, "the scoring API scores with the one detector it was started with; leave detector unset")
        return self._call("POST", "/v1/score", body=dict(event))

    def list_alerts(self, *, status: str = "open", limit: int = 20, min_score: float | None = None) -> dict[str, Any]:
        if status not in ("open", "labeled", "all"):
            raise ServeError(422, f"status must be open, labeled or all, got {status!r}")
        # the API's states are open, fraud and legit; "labeled" is the last two, "all" is no filter
        asks = {"open": ["open"], "labeled": ["fraud", "legit"], "all": [None]}[status]
        rows: list[dict[str, Any]] = []
        for st in asks:
            got = self._call("GET", "/v1/alerts", query={"status": st, "limit": limit}, as_list=True)["items"]
            rows.extend(r for r in got if isinstance(r, dict))
        if min_score is not None:
            rows = [r for r in rows if isinstance(r.get("score"), int | float) and r["score"] >= min_score]
        rows.sort(key=lambda r: -float(r.get("score") or 0.0))
        rows = rows[: max(0, limit)]
        return {"alerts": rows, "count": len(rows)}

    def get_alert(self, alert_id: str) -> dict[str, Any]:
        return self._call("GET", "/v1/alerts/" + urllib.parse.quote(str(alert_id), safe=""))

    def label_alert(self, alert_id: str, label: str, note: str = "") -> dict[str, Any]:
        # the API takes the verdict only; a note is not stored by it, so it is not sent
        return self._call("POST", "/v1/alerts/" + urllib.parse.quote(str(alert_id), safe="") + "/label", body={"label": label})


def _detail(text: str, fallback: str) -> str:
    """Pull a readable message out of an error body (`{"detail": ...}` or `{"message": ...}`), else the raw text."""
    try:
        doc = json.loads(text)
    except ValueError:
        return text.strip()[:300] or str(fallback)
    if isinstance(doc, dict):
        for key in ("detail", "message", "error"):
            if key in doc:
                v = doc[key]
                return v if isinstance(v, str) else json.dumps(v)[:300]
    return text.strip()[:300] or str(fallback)
