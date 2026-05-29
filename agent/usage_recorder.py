"""Opt-in Anthropic usage recorder (diagnostic).

When the env var ``HERMES_USAGE_LOG`` is set, ``build_anthropic_client`` calls
``install()``, which patches the Anthropic SDK ``Messages.create`` (sync + async)
to append each response's ``usage`` block to that JSONL file:
``input_tokens``, ``output_tokens``, ``cache_creation_input_tokens``,
``cache_read_input_tokens``, ``model``.

Purpose: before/after token-cost measurement (e.g. verifying prompt-cache
savings) using the provider's own billed numbers. OFF by default — no behavior
change unless the env var is set. Every operation is best-effort and fully
guarded: a recorder failure (bad path, SDK shape change) must never break a
live model call.
"""
from __future__ import annotations

import functools
import json
import time

_INSTALLED = False


def _emit(path: str, usage: object, model: object) -> None:
    try:
        rec = {
            "ts": round(time.time(), 3),
            "model": model,
            "input_tokens": getattr(usage, "input_tokens", None),
            "output_tokens": getattr(usage, "output_tokens", None),
            "cache_creation_input_tokens": getattr(usage, "cache_creation_input_tokens", None),
            "cache_read_input_tokens": getattr(usage, "cache_read_input_tokens", None),
        }
        with open(path, "a", encoding="utf-8") as f:
            f.write(json.dumps(rec) + "\n")
    except Exception:
        # Diagnostics must never break a live call.
        pass


def install(path: str) -> bool:
    """Patch Anthropic Messages.create (sync + async) to tee usage to ``path``.

    Idempotent and exception-safe. Returns True if a patch was installed on
    this call, False if already installed or unavailable.
    """
    global _INSTALLED
    if _INSTALLED:
        return False
    try:
        import anthropic
        messages_cls = anthropic.resources.messages.Messages
    except Exception:
        return False

    try:
        _orig = messages_cls.create

        @functools.wraps(_orig)
        def _create(self, *args, **kwargs):
            resp = _orig(self, *args, **kwargs)
            _emit(path, getattr(resp, "usage", None), kwargs.get("model"))
            return resp

        messages_cls.create = _create
    except Exception:
        return False

    try:
        async_cls = anthropic.resources.messages.AsyncMessages
        _aorig = async_cls.create

        @functools.wraps(_aorig)
        async def _acreate(self, *args, **kwargs):
            resp = await _aorig(self, *args, **kwargs)
            _emit(path, getattr(resp, "usage", None), kwargs.get("model"))
            return resp

        async_cls.create = _acreate
    except Exception:
        pass  # sync recorder still active; async SDK shape may differ

    _INSTALLED = True
    return True
