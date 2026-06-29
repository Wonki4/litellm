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
