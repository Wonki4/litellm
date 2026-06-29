"""
Prefix-affinity deployment filter.

Routes requests that share a cacheable prefix to the same deployment (provider
prompt-cache domain), maximizing provider prompt-cache hit rate, while reusing
the Router's existing health/rate-limit filtering for load fallback.

Enable via router_settings.optional_pre_call_checks: ["prefix_affinity"].
Mutually exclusive with the built-in "prompt_caching" check.
"""

import hashlib
import json
from typing import List, Optional

from litellm.router_utils.prompt_caching_cache import PromptCachingCache
from litellm.types.llms.openai import AllMessageValues
from litellm.types.router import PrefixAffinityConfig
from litellm.utils import is_prompt_caching_valid_prompt, token_counter

DEFAULT_TTL_SECONDS = 300
DEFAULT_PREFIX_STRATEGY = "cache_control"
DEFAULT_LEADING_SLICE_MESSAGES = 2
DEFAULT_MIN_PREFIX_TOKENS = 1024


def compute_prefix_key(
    messages: Optional[List[AllMessageValues]],
    model: str,
    config: PrefixAffinityConfig,
) -> Optional[str]:
    """Return a stable sha256 hash of the cacheable prefix, or None if no affinity applies."""
    if not messages:
        return None

    strategy = config.get("prefix_strategy", DEFAULT_PREFIX_STRATEGY)

    if strategy == "cache_control":
        prefix = PromptCachingCache.extract_cacheable_prefix(messages)
        if not prefix:
            return None
        # gate: provider supports caching AND prompt >= 1024 tokens (same as built-in)
        if not is_prompt_caching_valid_prompt(model=model, messages=messages):
            return None
    elif strategy == "leading_slice":
        n = config.get("leading_slice_messages", DEFAULT_LEADING_SLICE_MESSAGES)
        prefix = messages[:n]
        if not prefix:
            return None
        min_tokens = config.get("min_prefix_tokens", DEFAULT_MIN_PREFIX_TOKENS)
        if token_counter(model=model, messages=prefix) < min_tokens:
            return None
    else:
        return None

    serialized = PromptCachingCache.serialize_object(prefix)
    data_to_hash = json.dumps(
        {"messages": serialized}, sort_keys=True, separators=(",", ":")
    )
    return hashlib.sha256(data_to_hash.encode()).hexdigest()


def select_deployment_hrw(
    prefix_key: str, healthy_deployments: List[dict]
) -> Optional[dict]:
    """Rendezvous (HRW) hashing: deterministically pick the deployment with the
    highest hash(prefix_key:id). Same key+set -> same pick; distinct keys spread
    evenly; removing a deployment remaps only the keys that mapped to it."""
    best: Optional[dict] = None
    best_score: Optional[int] = None
    for deployment in healthy_deployments:
        model_id = deployment.get("model_info", {}).get("id")
        if model_id is None:
            continue
        digest = hashlib.sha256(f"{prefix_key}:{model_id}".encode()).hexdigest()
        score = int(digest, 16)
        if best_score is None or score > best_score:
            best_score = score
            best = deployment
    return best
