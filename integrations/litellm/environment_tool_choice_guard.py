# SPDX-License-Identifier: Apache-2.0
# Copyright (C) 2026, The Exgentic organization and its contributors.

from __future__ import annotations

import json
import os
from typing import Any

from litellm.integrations.custom_logger import CustomLogger


BACKEND_MODEL_ENV = "EXGENTIC_LITELLM_BACKEND_MODEL"

_TERMINAL_MARKERS = (
    "###STOP###",
    "###TRANSFER###",
    "###OUT-OF-SCOPE###",
)


def _resolve_backend_model(
    data: dict[str, Any],
) -> str:
    configured_model = os.environ.get(
        BACKEND_MODEL_ENV
    )

    if configured_model:
        return configured_model.strip().casefold()

    request_model = data.get("model")

    if isinstance(request_model, str):
        return request_model.strip().casefold()

    return ""


def _model_leaf(model: str) -> str:
    return model.rsplit("/", maxsplit=1)[-1]


def _is_deepseek_model(model: str) -> bool:
    return _model_leaf(model).startswith(
        "deepseek"
    )


def _is_qwen_model(model: str) -> bool:
    return _model_leaf(model).startswith(
        (
            "qwen",
            "qwq",
            "qvq",
        )
    )


def _tool_name(
    tool: object,
) -> str | None:
    if not isinstance(tool, dict):
        return None

    function = tool.get("function")

    if isinstance(function, dict):
        name = function.get("name")

        if isinstance(name, str):
            return name

    name = tool.get("name")

    if isinstance(name, str):
        return name

    return None


def _has_environment_tools(
    data: dict[str, Any],
) -> bool:
    tools = data.get("tools")

    if not isinstance(tools, list):
        return False

    return any(
        (
            name is not None
            and name.startswith("environment_")
        )
        for tool in tools
        for name in (_tool_name(tool),)
    )


def _is_terminal_content(
    content: object,
) -> bool:
    if content is None:
        return True

    if isinstance(content, str):
        normalized = content.strip()

        if normalized.casefold() == "null":
            return True

        return any(
            marker in normalized
            for marker in _TERMINAL_MARKERS
        )

    try:
        serialized = json.dumps(
            content,
            ensure_ascii=False,
        )
    except (TypeError, ValueError):
        return False

    return any(
        marker in serialized
        for marker in _TERMINAL_MARKERS
    )


def _latest_tool_result_is_terminal(
    data: dict[str, Any],
) -> bool:
    messages = data.get("messages")

    if not isinstance(messages, list):
        return False

    if not messages:
        return False

    latest_message = messages[-1]

    if not isinstance(latest_message, dict):
        return False

    if latest_message.get("role") != "tool":
        return False

    return _is_terminal_content(
        latest_message.get("content")
    )


def _is_specific_tool_choice(
    tool_choice: object,
) -> bool:
    return isinstance(tool_choice, dict)


def _disable_deepseek_thinking(
    data: dict[str, Any],
) -> None:
    thinking = {
        "type": "disabled",
    }

    data.pop("reasoning_effort", None)
    data["thinking"] = thinking

    existing_extra_body = data.get(
        "extra_body"
    )

    if isinstance(existing_extra_body, dict):
        extra_body = dict(existing_extra_body)
    else:
        extra_body = {}

    extra_body.pop(
        "reasoning_effort",
        None,
    )
    extra_body["thinking"] = thinking
    data["extra_body"] = extra_body


class EnvironmentToolChoiceGuard(
    CustomLogger
):
    async def async_pre_call_hook(
        self,
        user_api_key_dict: Any,
        cache: Any,
        data: dict[str, Any],
        call_type: Any,
    ) -> dict[str, Any] | None:
        if not _has_environment_tools(data):
            return None

        if _latest_tool_result_is_terminal(data):
            return None

        backend_model = _resolve_backend_model(
            data
        )
        current_tool_choice = data.get(
            "tool_choice"
        )

        if _is_deepseek_model(
            backend_model
        ):
            _disable_deepseek_thinking(data)

            if not _is_specific_tool_choice(
                current_tool_choice
            ):
                data["tool_choice"] = "required"

            return data

        if _is_qwen_model(
            backend_model
        ):
            if current_tool_choice == "auto":
                return None

            data["tool_choice"] = "auto"
            return data

        if _is_specific_tool_choice(
            current_tool_choice
        ):
            return None

        if current_tool_choice == "required":
            return None

        data["tool_choice"] = "required"
        return data


environment_tool_choice_guard = (
    EnvironmentToolChoiceGuard()
)
