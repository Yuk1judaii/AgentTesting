# SPDX-License-Identifier: Apache-2.0
# Copyright (C) 2026, The Exgentic organization and its contributors.

from __future__ import annotations

import pytest

from exgentic.integrations.litellm.environment_tool_choice_guard import (
    BACKEND_MODEL_ENV,
    environment_tool_choice_guard,
)


@pytest.mark.asyncio
async def test_forces_required_for_environment_tools() -> None:
    data = {
        "messages": [{"role": "user", "content": "Run the task"}],
        "tools": [
            {
                "type": "function",
                "function": {
                    "name": "environment_message",
                    "parameters": {"type": "object"},
                },
            }
        ],
        "tool_choice": "auto",
    }

    result = await environment_tool_choice_guard.async_pre_call_hook(
        None,
        None,
        data,
        "completion",
    )

    assert result is data
    assert data["tool_choice"] == "required"


@pytest.mark.asyncio
async def test_does_not_modify_request_without_environment_tools() -> None:
    data = {
        "messages": [{"role": "user", "content": "Create a title"}],
        "tools": [],
        "tool_choice": "auto",
    }

    result = await environment_tool_choice_guard.async_pre_call_hook(
        None,
        None,
        data,
        "completion",
    )

    assert result is None
    assert data["tool_choice"] == "auto"


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "terminal_content",
    [
        "null",
        "###STOP###",
        '{"sender":"user","message":"###STOP###"}',
        "###TRANSFER###",
        "###OUT-OF-SCOPE###",
    ],
)
async def test_allows_cli_to_stop_after_terminal_result(
    terminal_content: str,
) -> None:
    data = {
        "messages": [
            {
                "role": "tool",
                "tool_call_id": "call_123",
                "content": terminal_content,
            }
        ],
        "tools": [
            {
                "type": "function",
                "function": {
                    "name": "environment_message",
                    "parameters": {"type": "object"},
                },
            }
        ],
        "tool_choice": "auto",
    }

    result = await environment_tool_choice_guard.async_pre_call_hook(
        None,
        None,
        data,
        "completion",
    )

    assert result is None
    assert data["tool_choice"] == "auto"


@pytest.mark.asyncio
async def test_preserves_specific_tool_choice() -> None:
    specific_choice = {
        "type": "function",
        "function": {"name": "environment_message"},
    }
    data = {
        "messages": [{"role": "user", "content": "Continue"}],
        "tools": [
            {
                "type": "function",
                "function": {
                    "name": "environment_message",
                    "parameters": {"type": "object"},
                },
            }
        ],
        "tool_choice": specific_choice,
    }

    result = await environment_tool_choice_guard.async_pre_call_hook(
        None,
        None,
        data,
        "completion",
    )

    assert result is None
    assert data["tool_choice"] == specific_choice

def _environment_tools() -> list[dict[str, object]]:
    return [
        {
            "type": "function",
            "function": {
                "name": "environment_message",
                "description": "Send a message",
                "parameters": {
                    "type": "object",
                    "properties": {},
                },
            },
        }
    ]


@pytest.mark.asyncio
async def test_deepseek_thinking_is_disabled_before_forcing_tools(
    monkeypatch,
) -> None:
    monkeypatch.setenv(
        BACKEND_MODEL_ENV,
        "deepseek/deepseek-v4-pro",
    )

    data = {
        "model": "backend",
        "tools": _environment_tools(),
        "tool_choice": "auto",
        "reasoning_effort": "max",
        "thinking": {
            "type": "enabled",
        },
        "extra_body": {
            "thinking": {
                "type": "enabled",
            },
            "reasoning_effort": "max",
        },
    }

    result = await (
        environment_tool_choice_guard.async_pre_call_hook(
            user_api_key_dict=None,
            cache=None,
            data=data,
            call_type="acompletion",
        )
    )

    assert result["tool_choice"] == "required"
    assert result["thinking"] == {
        "type": "disabled"
    }
    assert result["extra_body"]["thinking"] == {
        "type": "disabled"
    }
    assert "reasoning_effort" not in result
    assert (
        "reasoning_effort"
        not in result["extra_body"]
    )


@pytest.mark.asyncio
async def test_qwen_uses_automatic_tool_choice(
    monkeypatch,
) -> None:
    monkeypatch.setenv(
        BACKEND_MODEL_ENV,
        "dashscope/qwen3.7-max",
    )

    data = {
        "model": "backend",
        "tools": _environment_tools(),
        "tool_choice": "required",
    }

    result = await (
        environment_tool_choice_guard.async_pre_call_hook(
            user_api_key_dict=None,
            cache=None,
            data=data,
            call_type="acompletion",
        )
    )

    assert result["tool_choice"] == "auto"


@pytest.mark.asyncio
async def test_openai_still_requires_environment_tool(
    monkeypatch,
) -> None:
    monkeypatch.setenv(
        BACKEND_MODEL_ENV,
        "openai/gpt-4.1",
    )

    data = {
        "model": "backend",
        "tools": _environment_tools(),
    }

    result = await (
        environment_tool_choice_guard.async_pre_call_hook(
            user_api_key_dict=None,
            cache=None,
            data=data,
            call_type="acompletion",
        )
    )

    assert result["tool_choice"] == "required"
    assert "thinking" not in result
