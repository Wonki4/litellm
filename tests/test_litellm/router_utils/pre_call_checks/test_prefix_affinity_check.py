import os
import sys

import pytest

sys.path.insert(0, os.path.abspath("../.."))

from litellm.router_utils.pre_call_checks.prefix_affinity_check import (
    compute_prefix_key,
    select_deployment_hrw,
)

CACHE_CONTROL_MESSAGES = [
    {
        "role": "system",
        "content": [
            {
                "type": "text",
                "text": "You are a helpful assistant with a large static system prompt.",
                "cache_control": {"type": "ephemeral"},
            }
        ],
    },
    {"role": "user", "content": "What is the capital of France?"},
]


def _deployment(model_id: str) -> dict:
    return {
        "model_name": "gpt",
        "litellm_params": {"model": "openai/gpt-4o"},
        "model_info": {"id": model_id, "db_model": True},
    }


def test_compute_prefix_key_cache_control_stable_across_tail(monkeypatch):
    """Same cache_control prefix + different trailing user message -> same key."""
    import litellm.router_utils.pre_call_checks.prefix_affinity_check as mod

    monkeypatch.setattr(mod, "is_prompt_caching_valid_prompt", lambda **kw: True)
    cfg = {"prefix_strategy": "cache_control"}
    msgs_a = CACHE_CONTROL_MESSAGES
    msgs_b = CACHE_CONTROL_MESSAGES[:1] + [
        {"role": "user", "content": "Different tail"}
    ]
    key_a = compute_prefix_key(msgs_a, "openai/gpt-4o", cfg)
    key_b = compute_prefix_key(msgs_b, "openai/gpt-4o", cfg)
    assert key_a is not None
    assert key_a == key_b


def test_compute_prefix_key_no_marker_returns_none(monkeypatch):
    import litellm.router_utils.pre_call_checks.prefix_affinity_check as mod

    monkeypatch.setattr(mod, "is_prompt_caching_valid_prompt", lambda **kw: True)
    msgs = [{"role": "user", "content": "no cache_control here"}]
    assert (
        compute_prefix_key(msgs, "openai/gpt-4o", {"prefix_strategy": "cache_control"})
        is None
    )


def test_compute_prefix_key_leading_slice(monkeypatch):
    """leading_slice keys on the first N messages; different tail -> same key."""
    import litellm.router_utils.pre_call_checks.prefix_affinity_check as mod

    monkeypatch.setattr(mod, "token_counter", lambda **kw: 2000)
    cfg = {
        "prefix_strategy": "leading_slice",
        "leading_slice_messages": 2,
        "min_prefix_tokens": 1024,
    }
    base = [{"role": "system", "content": "S"}, {"role": "user", "content": "U"}]
    key_a = compute_prefix_key(
        base + [{"role": "user", "content": "t1"}], "openai/gpt-4o", cfg
    )
    key_b = compute_prefix_key(
        base + [{"role": "user", "content": "t2"}], "openai/gpt-4o", cfg
    )
    assert key_a is not None and key_a == key_b


def test_compute_prefix_key_below_threshold_returns_none(monkeypatch):
    import litellm.router_utils.pre_call_checks.prefix_affinity_check as mod

    monkeypatch.setattr(mod, "token_counter", lambda **kw: 100)
    cfg = {"prefix_strategy": "leading_slice", "min_prefix_tokens": 1024}
    msgs = [{"role": "system", "content": "S"}, {"role": "user", "content": "U"}]
    assert compute_prefix_key(msgs, "openai/gpt-4o", cfg) is None


def test_select_deployment_hrw_deterministic():
    deployments = [_deployment("a"), _deployment("b"), _deployment("c")]
    first = select_deployment_hrw("key-1", deployments)
    second = select_deployment_hrw("key-1", deployments)
    assert first is not None
    assert first["model_info"]["id"] == second["model_info"]["id"]


def test_select_deployment_hrw_spreads_distinct_keys():
    deployments = [_deployment(x) for x in ("a", "b", "c", "d")]
    chosen = {
        select_deployment_hrw(f"key-{i}", deployments)["model_info"]["id"]
        for i in range(50)
    }
    assert len(chosen) >= 2  # distinct prefixes do not all pile on one deployment


def test_select_deployment_hrw_stable_when_other_removed():
    deployments = [_deployment(x) for x in ("a", "b", "c", "d")]
    picked = select_deployment_hrw("key-1", deployments)["model_info"]["id"]
    remaining = [d for d in deployments if d["model_info"]["id"] != picked]
    # remove a NON-picked deployment -> the key still maps to the same one
    drop_one = [
        d
        for d in deployments
        if d["model_info"]["id"] != remaining[0]["model_info"]["id"]
    ]
    assert select_deployment_hrw("key-1", drop_one)["model_info"]["id"] == picked
    # remove the PICKED deployment -> it remaps to a different one
    assert select_deployment_hrw("key-1", remaining)["model_info"]["id"] != picked


from litellm.caching.dual_cache import DualCache
from litellm.router_utils.pre_call_checks.prefix_affinity_check import (
    PrefixAffinityDeploymentCheck,
    compute_prefix_key,
)

# leading_slice + min_prefix_tokens=0 avoids needing 1024-token fixtures
_CFG = {
    "prefix_strategy": "leading_slice",
    "leading_slice_messages": 2,
    "min_prefix_tokens": 0,
}
_MSGS = [
    {"role": "system", "content": "S"},
    {"role": "user", "content": "U"},
    {"role": "user", "content": "tail"},
]


def _check() -> PrefixAffinityDeploymentCheck:
    return PrefixAffinityDeploymentCheck(cache=DualCache(), config=_CFG)


@pytest.mark.asyncio
async def test_filter_hrw_when_no_affinity_yet():
    check = _check()
    deployments = [_deployment("a"), _deployment("b"), _deployment("c")]
    out = await check.async_filter_deployments("gpt", deployments, _MSGS)
    assert len(out) == 1
    assert out[0]["model_info"]["id"] in {"a", "b", "c"}


@pytest.mark.asyncio
async def test_filter_sticky_overrides_hrw():
    check = _check()
    deployments = [_deployment("a"), _deployment("b"), _deployment("c")]
    key = compute_prefix_key(_MSGS, "gpt", _CFG)
    await check.cache.async_set_cache(check._cache_key(key), {"model_id": "b"}, ttl=300)
    out = await check.async_filter_deployments("gpt", deployments, _MSGS)
    assert out[0]["model_info"]["id"] == "b"


@pytest.mark.asyncio
async def test_filter_falls_back_to_hrw_when_sticky_saturated():
    check = _check()
    deployments = [_deployment("a"), _deployment("b"), _deployment("c")]
    hrw_pick = (await check.async_filter_deployments("gpt", deployments, _MSGS))[0][
        "model_info"
    ]["id"]
    key = compute_prefix_key(_MSGS, "gpt", _CFG)
    # sticky points to "z" which is NOT in the healthy set -> fall back to HRW
    await check.cache.async_set_cache(check._cache_key(key), {"model_id": "z"}, ttl=300)
    out = await check.async_filter_deployments("gpt", deployments, _MSGS)
    assert out[0]["model_info"]["id"] == hrw_pick


@pytest.mark.asyncio
async def test_success_event_writes_affinity_entry():
    check = _check()
    slo = {
        "call_type": "acompletion",
        "model": "gpt",
        "messages": _MSGS,
        "model_id": "c",
    }
    await check.async_log_success_event({"standard_logging_object": slo}, None, 0, 0)
    key = compute_prefix_key(_MSGS, "gpt", _CFG)
    assert await check.cache.async_get_cache(key=check._cache_key(key)) == {
        "model_id": "c"
    }


@pytest.mark.asyncio
async def test_success_event_uses_configured_ttl(monkeypatch):
    check = PrefixAffinityDeploymentCheck(
        cache=DualCache(),
        config={
            "prefix_strategy": "leading_slice",
            "leading_slice_messages": 2,
            "min_prefix_tokens": 0,
            "ttl_seconds": 42,
        },
    )
    captured = {}

    async def fake_set(key, value, ttl=None, **kw):
        captured["ttl"] = ttl

    monkeypatch.setattr(check.cache, "async_set_cache", fake_set)
    slo = {
        "call_type": "acompletion",
        "model": "gpt",
        "messages": _MSGS,
        "model_id": "c",
    }
    await check.async_log_success_event({"standard_logging_object": slo}, None, 0, 0)
    assert captured["ttl"] == 42


@pytest.mark.asyncio
async def test_filter_passthrough_on_trivial_inputs():
    check = _check()
    deployments = [_deployment("a"), _deployment("b")]
    assert await check.async_filter_deployments("gpt", deployments, None) == deployments
    assert await check.async_filter_deployments("gpt", [deployments[0]], _MSGS) == [
        deployments[0]
    ]


@pytest.mark.asyncio
async def test_filter_never_raises(monkeypatch):
    import litellm.router_utils.pre_call_checks.prefix_affinity_check as mod

    def boom(*a, **k):
        raise RuntimeError("kaboom")

    monkeypatch.setattr(mod, "compute_prefix_key", boom)
    check = _check()
    deployments = [_deployment("a"), _deployment("b")]
    out = await check.async_filter_deployments("gpt", deployments, _MSGS)
    assert out == deployments  # returns input, no raise


import litellm


def _router(**kwargs):
    return litellm.Router(
        model_list=[
            {
                "model_name": "gpt",
                "litellm_params": {"model": "openai/gpt-4o", "api_key": "sk-x"},
                "model_info": {"id": "a"},
            },
            {
                "model_name": "gpt",
                "litellm_params": {"model": "openai/gpt-4o", "api_key": "sk-y"},
                "model_info": {"id": "b"},
            },
        ],
        **kwargs,
    )


def test_get_valid_args_includes_prefix_affinity_config():
    # guarantees config.yaml router_settings.prefix_affinity_config is accepted by the proxy
    assert "prefix_affinity_config" in litellm.Router.get_valid_args()


def test_router_registers_prefix_affinity_callback():
    router = _router(
        optional_pre_call_checks=["prefix_affinity"],
        prefix_affinity_config={
            "prefix_strategy": "leading_slice",
            "min_prefix_tokens": 0,
        },
    )
    assert any(
        isinstance(cb, PrefixAffinityDeploymentCheck)
        for cb in (router.optional_callbacks or [])
    )


@pytest.mark.asyncio
async def test_registered_callback_filters_by_prefix():
    router = _router(
        optional_pre_call_checks=["prefix_affinity"],
        prefix_affinity_config={
            "prefix_strategy": "leading_slice",
            "leading_slice_messages": 2,
            "min_prefix_tokens": 0,
        },
    )
    cb = next(
        c
        for c in router.optional_callbacks
        if isinstance(c, PrefixAffinityDeploymentCheck)
    )
    out = await cb.async_filter_deployments("gpt", router.model_list, _MSGS)
    assert len(out) == 1
    assert out[0]["model_info"]["id"] in {"a", "b"}
