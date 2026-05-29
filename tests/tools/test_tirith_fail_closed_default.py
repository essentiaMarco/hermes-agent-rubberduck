"""Regression test: command-security defaults to fail-CLOSED (B2).

The command-security gate must NOT default to allowing commands when the tirith
scanner is unavailable (install window, spawn failure, timeout). The secure
default is fail-CLOSED; operators opt into fail-open via ``TIRITH_FAIL_OPEN=1``.

Requires the project import path (tools.tirith_security, hermes_cli). Runs in CI.
"""
from unittest.mock import patch

import tools.tirith_security as ts
from tools.tirith_security import check_command_security


def test_fail_open_defaults_to_false(monkeypatch):
    monkeypatch.delenv("TIRITH_FAIL_OPEN", raising=False)
    with patch("hermes_cli.config.load_config", return_value={}):
        cfg = ts._load_security_config()
    assert cfg["tirith_fail_open"] is False


def test_fail_open_env_opt_in(monkeypatch):
    monkeypatch.setenv("TIRITH_FAIL_OPEN", "1")
    with patch("hermes_cli.config.load_config", return_value={}):
        cfg = ts._load_security_config()
    assert cfg["tirith_fail_open"] is True


@patch("tools.tirith_security.subprocess.run", side_effect=OSError("tirith not installed"))
@patch("tools.tirith_security._load_security_config")
def test_spawn_failure_blocks_when_fail_closed(mock_cfg, _mock_run):
    """With the secure default, an unavailable scanner blocks the command."""
    mock_cfg.return_value = {
        "tirith_enabled": True,
        "tirith_path": "tirith",
        "tirith_timeout": 5,
        "tirith_fail_open": False,
    }
    result = check_command_security("rm -rf /")
    assert result["action"] == "block"
