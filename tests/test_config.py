"""Tests for Settings enum-like field validators (startup config validation)."""

from __future__ import annotations

import re
from pathlib import Path

import pytest

from server.core.config import Settings


def test_env_example_documents_every_setting():
    """Keep the operator-facing environment inventory in sync with Settings —
    BOTH directions: a missing entry hides a setting from operators, and a
    stale entry documents a knob that no longer exists."""
    env_example = (Path(__file__).parents[1] / ".env.example").read_text(encoding="utf-8")
    documented = set(re.findall(r"^#?\s*(STATEWAVE_[A-Z0-9_]+)\s*=", env_example, re.MULTILINE))
    expected = {f"STATEWAVE_{name.upper()}" for name in Settings.model_fields}
    # Compose-only host-port vars are legitimately not Settings fields.
    documented -= {"STATEWAVE_API_HOST_PORT", "STATEWAVE_DB_HOST_PORT", "STATEWAVE_ADMIN_HOST_PORT"}

    assert expected <= documented, "Settings missing from .env.example: " + ", ".join(
        sorted(expected - documented)
    )
    assert documented <= expected, ".env.example documents settings that no longer exist: " + ", ".join(
        sorted(documented - expected)
    )


# ── rate_limit_strategy ─────────────────────────────────────────────────────


def test_rate_limit_strategy_accepts_valid_values():
    for value in ("memory", "distributed"):
        assert Settings(_env_file=None, rate_limit_strategy=value).rate_limit_strategy == value


def test_rate_limit_strategy_default_is_valid():
    assert Settings(_env_file=None).rate_limit_strategy == "memory"


def test_rate_limit_strategy_rejects_typo():
    # A typo here silently degrades to per-process in-memory limiting
    # (effective global limit becomes rpm*workers) and skips distributed
    # cleanup, so it must fail at startup rather than be accepted.
    with pytest.raises(ValueError, match="STATEWAVE_RATE_LIMIT_STRATEGY must be one of"):
        Settings(_env_file=None, rate_limit_strategy="distrubuted")


# ── compiler_type ───────────────────────────────────────────────────────────


def test_compiler_type_accepts_valid_values():
    for value in ("heuristic", "llm"):
        assert Settings(_env_file=None, compiler_type=value).compiler_type == value


def test_compiler_type_default_is_valid():
    assert Settings(_env_file=None).compiler_type == "heuristic"


def test_compiler_type_rejects_typo():
    with pytest.raises(ValueError, match="STATEWAVE_COMPILER_TYPE must be one of"):
        Settings(_env_file=None, compiler_type="heruistic")


# ── embedding_provider ──────────────────────────────────────────────────────


def test_embedding_provider_accepts_valid_values():
    for value in ("stub", "litellm", "none"):
        assert Settings(_env_file=None, embedding_provider=value).embedding_provider == value


def test_embedding_provider_default_is_valid():
    assert Settings(_env_file=None).embedding_provider == "stub"


def test_embedding_provider_rejects_typo():
    with pytest.raises(ValueError, match="STATEWAVE_EMBEDDING_PROVIDER must be one of"):
        Settings(_env_file=None, embedding_provider="littelm")


# ── embedding_model_mismatch_policy (#421) ──────────────────────────────────


def test_embedding_model_mismatch_policy_accepts_valid_values():
    for value in ("warn", "refuse"):
        settings = Settings(_env_file=None, embedding_model_mismatch_policy=value)
        assert settings.embedding_model_mismatch_policy == value


def test_embedding_model_mismatch_policy_default_is_warn():
    assert Settings(_env_file=None).embedding_model_mismatch_policy == "warn"


def test_embedding_model_mismatch_policy_rejects_typo():
    with pytest.raises(
        ValueError, match="STATEWAVE_EMBEDDING_MODEL_MISMATCH_POLICY must be one of"
    ):
        Settings(_env_file=None, embedding_model_mismatch_policy="refues")


def test_embedding_model_mismatch_policy_is_in_the_settings_catalogue():
    """The policy knob must be admin-UI visible like every other setting
    with a validator here. It was added to `Settings` without a matching
    `settings_catalogue.CATALOGUE` entry, which made it invisible on the
    admin /settings page and unreachable via the DB override layer
    (`system_settings`) entirely, silently, with no test failing."""
    from server.core.settings_catalogue import CATALOGUE

    spec = CATALOGUE.get("embedding_model_mismatch_policy")
    assert spec is not None, "embedding_model_mismatch_policy is missing from CATALOGUE"
    assert spec.allowed_values == ("warn", "refuse")


# ── database_url ────────────────────────────────────────────────────────────


def test_database_url_managed_postgres_form_is_normalized():
    # Managed-Postgres hosts inject postgresql://...?sslmode=require;
    # SQLAlchemy/asyncpg need the +asyncpg driver and the ssl spelling.
    settings = Settings(
        _env_file=None,
        database_url="postgresql://app:secret@db.example.com:5432/app?sslmode=require",
    )
    assert (
        settings.database_url
        == "postgresql+asyncpg://app:secret@db.example.com:5432/app?ssl=require"
    )


def test_database_url_asyncpg_form_passes_through():
    url = "postgresql+asyncpg://statewave:statewave@localhost:5432/statewave"
    assert Settings(_env_file=None, database_url=url).database_url == url


def test_database_url_falls_back_to_bare_database_url_env(monkeypatch):
    monkeypatch.delenv("STATEWAVE_DATABASE_URL", raising=False)
    monkeypatch.setenv(
        "DATABASE_URL", "postgresql://app:secret@db.example.com:5432/app?sslmode=require"
    )
    assert (
        Settings(_env_file=None).database_url
        == "postgresql+asyncpg://app:secret@db.example.com:5432/app?ssl=require"
    )
