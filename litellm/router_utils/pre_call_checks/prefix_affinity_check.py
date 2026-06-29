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
from typing import List, Optional, cast

from litellm import verbose_logger
from litellm.caching.dual_cache import DualCache
from litellm.integrations.custom_logger import CustomLogger, Span
from litellm.router_utils.prompt_caching_cache import PromptCachingCache
from litellm.types.llms.openai import AllMessageValues
from litellm.types.router import PrefixAffinityConfig
from litellm.types.utils import CallTypes, StandardLoggingPayload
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


class PrefixAffinityDeploymentCheck(CustomLogger):
    """Pre-call deployment filter: route a request to the deployment that already
    holds the provider prompt cache for its prefix; otherwise place it
    deterministically via HRW. Reuses the Router's healthy-deployment list, so a
    saturated deployment (already filtered out upstream) is skipped automatically."""

    def __init__(self, cache: DualCache, config: Optional[PrefixAffinityConfig] = None):
        self.cache = cache
        self.config: PrefixAffinityConfig = config or {}

    def _cache_key(self, prefix_key: str) -> str:
        return f"deployment:{prefix_key}:prefix_affinity"

    async def async_filter_deployments(
        self,
        model: str,
        healthy_deployments: List,
        messages: Optional[List[AllMessageValues]],
        request_kwargs: Optional[dict] = None,
        parent_otel_span: Optional[Span] = None,
    ) -> List[dict]:
        try:
            if messages is None or len(healthy_deployments) <= 1:
                return healthy_deployments

            prefix_key = compute_prefix_key(messages, model, self.config)
            if prefix_key is None:
                return healthy_deployments

            # sticky: route to the previously-cached deployment if still healthy
            cached = await self.cache.async_get_cache(key=self._cache_key(prefix_key))
            if isinstance(cached, dict):
                model_id = cached.get("model_id")
                if model_id is not None:
                    for deployment in healthy_deployments:
                        if deployment["model_info"]["id"] == model_id:
                            return [deployment]

            # first-touch / fallback: deterministic HRW among healthy deployments
            chosen = select_deployment_hrw(prefix_key, healthy_deployments)
            if chosen is not None:
                return [chosen]
            return healthy_deployments
        except Exception as e:
            verbose_logger.debug(f"PrefixAffinityDeploymentCheck.filter error: {e}")
            return healthy_deployments

    async def async_log_success_event(self, kwargs, response_obj, start_time, end_time):
        try:
            standard_logging_object: Optional[StandardLoggingPayload] = kwargs.get(
                "standard_logging_object", None
            )
            if standard_logging_object is None:
                return

            call_type = standard_logging_object["call_type"]
            if call_type not in (
                CallTypes.completion.value,
                CallTypes.acompletion.value,
                CallTypes.anthropic_messages.value,
            ):
                return

            model = standard_logging_object["model"]
            messages = standard_logging_object["messages"]
            model_id = standard_logging_object["model_id"]
            if not isinstance(messages, list) or model_id is None:
                return

            prefix_key = compute_prefix_key(
                cast(List[AllMessageValues], messages), model, self.config
            )
            if prefix_key is None:
                return

            ttl = self.config.get("ttl_seconds", DEFAULT_TTL_SECONDS)
            await self.cache.async_set_cache(
                self._cache_key(prefix_key), {"model_id": model_id}, ttl=ttl
            )
        except Exception as e:
            verbose_logger.debug(f"PrefixAffinityDeploymentCheck.log error: {e}")
        return
