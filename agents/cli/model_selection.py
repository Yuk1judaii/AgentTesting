# SPDX-License-Identifier: Apache-2.0
# Copyright (C) 2026, The Exgentic organization and its contributors.

from __future__ import annotations

from dataclasses import dataclass

_PROVIDER_ALIASES = {
    "alibaba": "dashscope",
    "aliyun": "dashscope",
    "dashscope": "dashscope",
    "deepseek": "deepseek",
    "qwen": "dashscope",
}


@dataclass(frozen=True)
class CLIModelCapabilities:
    """Model metadata required by CLI agents with explicit model catalogs."""

    reasoning: bool = False
    context_window: int = 200_000
    max_tokens: int = 32_768


def normalize_cli_model_id(model_id: str) -> str:
    """Return the canonical LiteLLM model ID used by proxy-backed CLI agents.

    LiteLLM requires provider prefixes for DeepSeek and Alibaba Cloud Qwen.
    Common short forms remain convenient at the Exgentic CLI while explicit
    model IDs for every other provider are preserved unchanged.
    """
    normalized = model_id.strip()
    if not normalized:
        raise ValueError("CLI agent model must not be empty.")

    if "/" in normalized:
        provider, model_name = normalized.split("/", 1)
        canonical_provider = _PROVIDER_ALIASES.get(provider.lower())
        if canonical_provider is not None:
            return f"{canonical_provider}/{model_name}"
        return normalized

    lowered = normalized.lower()
    if lowered.startswith("deepseek-"):
        return f"deepseek/{normalized}"
    if lowered.startswith("qwen"):
        return f"dashscope/{normalized}"
    return normalized


def get_cli_model_capabilities(model_id: str) -> CLIModelCapabilities:
    """Resolve metadata needed by OpenClaw's custom-provider model entry."""
    canonical = normalize_cli_model_id(model_id)
    model_name = canonical.split("/", 1)[-1].lower()

    is_deepseek_v4 = model_name.startswith("deepseek-v4-")
    is_qwen_37 = model_name.startswith("qwen3.7-")
    is_legacy_deepseek = model_name in {"deepseek-chat", "deepseek-reasoner"}
    is_reasoning = (
        is_deepseek_v4
        or is_qwen_37
        or "reasoner" in model_name
        or "reasoning" in model_name
        or "thinking" in model_name
        or model_name.startswith("qwq-")
    )

    if is_deepseek_v4 or is_legacy_deepseek:
        return CLIModelCapabilities(
            reasoning=is_reasoning,
            context_window=1_000_000,
            max_tokens=384_000,
        )
    if is_qwen_37:
        return CLIModelCapabilities(
            reasoning=is_reasoning,
            context_window=1_000_000,
            max_tokens=65_536,
        )
    return CLIModelCapabilities(reasoning=is_reasoning)