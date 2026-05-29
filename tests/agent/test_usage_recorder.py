"""Tests for the opt-in Anthropic usage recorder (agent/usage_recorder.py)."""
import json

import pytest

import agent.usage_recorder as ur


class _FakeUsage:
    input_tokens = 100
    output_tokens = 20
    cache_creation_input_tokens = 80
    cache_read_input_tokens = 0


@pytest.fixture
def restore_anthropic():
    """Save/restore the patched SDK methods + module install flag."""
    anthropic = pytest.importorskip("anthropic")  # optional dep; skip if absent (e.g. CI test env)
    M = anthropic.resources.messages.Messages
    A = anthropic.resources.messages.AsyncMessages
    m_orig, a_orig = M.create, A.create
    prev = ur._INSTALLED
    ur._INSTALLED = False
    try:
        yield
    finally:
        M.create, A.create = m_orig, a_orig
        ur._INSTALLED = prev


def test_emit_writes_expected_record(tmp_path):
    p = tmp_path / "u.jsonl"
    ur._emit(str(p), _FakeUsage(), "claude-x")
    rec = json.loads(p.read_text().strip())
    assert rec["input_tokens"] == 100
    assert rec["output_tokens"] == 20
    assert rec["cache_creation_input_tokens"] == 80
    assert rec["cache_read_input_tokens"] == 0
    assert rec["model"] == "claude-x"


def test_emit_never_raises_on_bad_path():
    # A logging failure must never break a live call.
    ur._emit("/no/such/dir/u.jsonl", _FakeUsage(), "m")


def test_install_is_idempotent_and_patches(restore_anthropic):
    import anthropic
    orig = anthropic.resources.messages.Messages.create
    assert ur.install("/tmp/usage.jsonl") is True
    assert ur.install("/tmp/usage.jsonl") is False  # idempotent
    assert anthropic.resources.messages.Messages.create is not orig


def test_off_by_default_no_install(restore_anthropic, monkeypatch):
    monkeypatch.delenv("HERMES_USAGE_LOG", raising=False)
    from agent import anthropic_adapter as aa
    aa.build_anthropic_client("sk-ant-test-key")
    assert ur._INSTALLED is False  # no env => recorder not installed


def test_build_client_installs_recorder_when_env_set(tmp_path, monkeypatch, restore_anthropic):
    monkeypatch.setenv("HERMES_USAGE_LOG", str(tmp_path / "u.jsonl"))
    from agent import anthropic_adapter as aa
    aa.build_anthropic_client("sk-ant-test-key")
    assert ur._INSTALLED is True
