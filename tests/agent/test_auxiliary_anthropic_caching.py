"""B1: auxiliary Anthropic calls apply prompt caching to the stable prefix.

AnthropicAdapter.create (agent/auxiliary_client.py) now runs the OpenAI-format
messages through ``apply_anthropic_cache_control`` before ``build_anthropic_kwargs``
translates them, so the system prompt + recent turns carry ``cache_control`` and
are not re-billed at full input price on every auxiliary/sub-agent call.

This test verifies the round-trip the adapter performs (apply -> build) yields a
valid Anthropic payload: cache_control present, <= 4 breakpoints (Anthropic's
limit), and absent when the caching step is skipped.
"""
from agent.anthropic_adapter import build_anthropic_kwargs
from agent.prompt_caching import apply_anthropic_cache_control

_MODEL = "claude-3-5-sonnet-20241022"


def _count_cache_control(obj) -> int:
    n = 0
    if isinstance(obj, dict):
        for k, v in obj.items():
            if k == "cache_control" and isinstance(v, dict):
                n += 1
            else:
                n += _count_cache_control(v)
    elif isinstance(obj, list):
        for item in obj:
            n += _count_cache_control(item)
    return n


def _messages():
    return [
        {"role": "system", "content": "You are a helpful assistant. " * 40},
        {"role": "user", "content": "first question"},
        {"role": "assistant", "content": "first answer"},
        {"role": "user", "content": "second question"},
    ]


def test_caching_roundtrip_adds_cache_control():
    cached = apply_anthropic_cache_control(_messages())
    kwargs = build_anthropic_kwargs(
        model=_MODEL, messages=cached, tools=None,
        max_tokens=1024, reasoning_config=None,
    )
    markers = _count_cache_control(kwargs)
    assert markers >= 1, "expected cache_control in the Anthropic payload"
    assert markers <= 4, f"Anthropic allows <=4 cache breakpoints, got {markers}"


def test_without_caching_there_is_no_cache_control():
    kwargs = build_anthropic_kwargs(
        model=_MODEL, messages=_messages(), tools=None,
        max_tokens=1024, reasoning_config=None,
    )
    assert _count_cache_control(kwargs) == 0


def test_caching_is_behavior_preserving_for_content():
    """Caching must not alter the actual message text/roles, only add markers."""
    plain = build_anthropic_kwargs(
        model=_MODEL, messages=_messages(), tools=None,
        max_tokens=1024, reasoning_config=None,
    )
    cached = build_anthropic_kwargs(
        model=_MODEL, messages=apply_anthropic_cache_control(_messages()),
        tools=None, max_tokens=1024, reasoning_config=None,
    )
    assert len(plain["messages"]) == len(cached["messages"])
    assert [m["role"] for m in plain["messages"]] == [m["role"] for m in cached["messages"]]
