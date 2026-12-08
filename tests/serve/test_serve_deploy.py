"""The deploy folder, checked as structure (docker compose itself is not needed to run these)."""

from __future__ import annotations

import re
from pathlib import Path

import pytest

yaml = pytest.importorskip("yaml")

ROOT = Path(__file__).resolve().parents[2]
DEPLOY = ROOT / "deploy"


@pytest.fixture(scope="module")
def compose() -> dict:
    return yaml.safe_load((DEPLOY / "docker-compose.yml").read_text(encoding="utf-8"))


def test_compose_has_api_and_replay_with_a_healthy_dependency(compose):
    assert set(compose["services"]) == {"api", "replay"}
    dep = compose["services"]["replay"]["depends_on"]["api"]
    assert dep["condition"] == "service_healthy"


def test_the_key_is_required_and_never_a_literal(compose):
    for name, svc in compose["services"].items():
        val = svc["environment"]["FRAUDKERNEL_API_KEY"]
        assert re.fullmatch(r"\$\{FRAUDKERNEL_API_KEY:\?[^}]+\}", val), (name, val)
    assert (DEPLOY / ".env.example").read_text().strip().splitlines()[-1] == "FRAUDKERNEL_API_KEY="


def test_published_port_binds_loopback_only(compose):
    ports = compose["services"]["api"]["ports"]
    assert ports and all(str(p).startswith("127.0.0.1:") for p in ports)
    assert "ports" not in compose["services"]["replay"]


@pytest.mark.parametrize("name", ["api", "replay"])
def test_services_are_locked_down(compose, name):
    svc = compose["services"][name]
    assert svc["read_only"] is True and svc["cap_drop"] == ["ALL"]
    assert "no-new-privileges:true" in svc["security_opt"] and not svc.get("privileged")


def test_api_keeps_state_in_a_named_volume(compose):
    assert compose["services"]["api"]["volumes"] == ["fraudkernel-data:/data"] and "fraudkernel-data" in compose["volumes"]


def test_dockerfile_basics():
    text = (DEPLOY / "Dockerfile").read_text(encoding="utf-8")
    assert text.startswith("# ") and "FROM python:3.12-slim" in text and "libgomp1" in text
    users = re.findall(r"^USER (\S+)", text, re.M)
    assert users and users[-1] not in ("root", "0") and "HEALTHCHECK" in text and "/healthz" in text
    cmd = re.search(r"^CMD (\[.*\])$", text, re.M)
    assert cmd and "serve" in cmd.group(1) and "0.0.0.0" in cmd.group(1) and "/data/alerts.db" in cmd.group(1)
    assert not re.search(r"FRAUDKERNEL_API_KEY\s*=\s*\S", text), "no key baked into the image"


def test_dockerignore_keeps_secrets_and_history_out():
    lines = (ROOT / ".dockerignore").read_text().split()
    assert {".git", "deploy/.env", "*.db"} <= set(lines)
