# SPDX-License-Identifier: Apache-2.0
# Copyright (C) 2026, The Exgentic organization and its contributors.

from __future__ import annotations

import json

from exgentic.integrations.litellm import LitellmProxy
from exgentic.integrations.litellm.proxy import (
    ENVIRONMENT_TOOL_CHOICE_CALLBACK,
    ENVIRONMENT_TOOL_CHOICE_CALLBACK_MODULE,
    TRACE_CALLBACK,
    TRACE_CALLBACK_MODULE,
    TRACE_CALLBACK_SOURCE,
)


def test_proxy_writes_exgentic_trace_callback_to_litellm_settings_config(
    tmp_path,
    monkeypatch,
) -> None:
    import exgentic.integrations.litellm.proxy as proxy_mod

    class _DummyProc:
        def poll(self):
            return None

        def terminate(self) -> None:
            return None

        def wait(self, timeout=None) -> int:
            return 0

        def kill(self) -> None:
            return None

    def _fake_popen(*args, **kwargs):
        return _DummyProc()

    monkeypatch.setattr(
        proxy_mod.subprocess,
        "Popen",
        _fake_popen,
    )
    monkeypatch.setattr(
        proxy_mod,
        "_is_port_open",
        lambda *_args, **_kwargs: True,
    )
    monkeypatch.setattr(
        proxy_mod,
        "_is_proxy_ready",
        lambda *_args, **_kwargs: True,
    )

    log_path = tmp_path / "litellm.log"

    with LitellmProxy(
        model="openai/gpt-4o-mini",
        port=49999,
        log_path=str(log_path),
        startup_timeout=1.0,
    ):
        config_path = log_path.with_name("litellm_config.json")
        trace_callback_path = config_path.with_name(
            f"{TRACE_CALLBACK_MODULE}.py"
        )

        assert config_path.exists()
        assert trace_callback_path.exists()

        config_data = json.loads(
            config_path.read_text(encoding="utf-8")
        )
        litellm_settings = config_data["litellm_settings"]

        assert TRACE_CALLBACK == "exgentic_trace_logger.trace_logger"
        assert litellm_settings["success_callback"] == [
            TRACE_CALLBACK
        ]
        assert litellm_settings["failure_callback"] == [
            TRACE_CALLBACK
        ]
        assert "callbacks" not in litellm_settings

        assert (
            trace_callback_path.read_text(encoding="utf-8")
            == TRACE_CALLBACK_SOURCE
        )


def test_proxy_enables_environment_tool_choice_callback_when_requested() -> None:
    proxy = LitellmProxy(
        model="openai/gpt-4o-mini",
        force_environment_tool_choice=True,
    )

    config_data = proxy._build_config_data()
    litellm_settings = config_data["litellm_settings"]

    assert (
        litellm_settings["callbacks"]
        == ENVIRONMENT_TOOL_CHOICE_CALLBACK
    )


def test_proxy_writes_environment_tool_choice_callback_shim(
    tmp_path,
) -> None:
    log_path = tmp_path / "litellm_proxy.log"

    proxy = LitellmProxy(
        model="openai/gpt-4o-mini",
        log_path=str(log_path),
        force_environment_tool_choice=True,
    )

    config_path = proxy._write_config_file()
    callback_path = config_path.with_name(
        f"{ENVIRONMENT_TOOL_CHOICE_CALLBACK_MODULE}.py"
    )
    trace_callback_path = config_path.with_name(
        f"{TRACE_CALLBACK_MODULE}.py"
    )

    assert config_path.exists()
    assert callback_path.exists()
    assert trace_callback_path.exists()

    config_data = json.loads(
        config_path.read_text(encoding="utf-8")
    )

    assert (
        config_data["litellm_settings"]["callbacks"]
        == ENVIRONMENT_TOOL_CHOICE_CALLBACK
    )
    assert config_data["litellm_settings"]["success_callback"] == [
        TRACE_CALLBACK
    ]
    assert config_data["litellm_settings"]["failure_callback"] == [
        TRACE_CALLBACK
    ]

    callback_source = callback_path.read_text(
        encoding="utf-8"
    )
    assert (
        "environment_tool_choice_guard import "
        "environment_tool_choice_guard"
        in callback_source
    )

    assert (
        trace_callback_path.read_text(encoding="utf-8")
        == TRACE_CALLBACK_SOURCE
    )

def test_proxy_disables_deepseek_v4_thinking_when_tool_choice_is_forced() -> None:
    for model in (
        "deepseek/deepseek-v4-pro",
        "deepseek/deepseek-v4-flash",
    ):
        proxy = LitellmProxy(
            model=model,
            force_environment_tool_choice=True,
            litellm_params_extra={
                "reasoning_effort": "max",
                "thinking": {
                    "type": "enabled",
                },
            },
        )

        config_data = proxy._build_config_data()
        model_config = config_data["model_list"][0]
        litellm_params = model_config["litellm_params"]
        litellm_settings = config_data[
            "litellm_settings"
        ]

        assert litellm_params["thinking"] == {
            "type": "disabled"
        }
        assert "reasoning_effort" not in litellm_params
        assert (
            litellm_settings["callbacks"]
            == ENVIRONMENT_TOOL_CHOICE_CALLBACK
        )


def test_proxy_does_not_force_required_tool_choice_for_qwen() -> None:
    for model in (
        "qwen/qwen3-max",
        "dashscope/qwen3-max",
        "dashscope/qwen-plus",
    ):
        proxy = LitellmProxy(
            model=model,
            force_environment_tool_choice=True,
        )

        config_data = proxy._build_config_data()
        litellm_settings = config_data[
            "litellm_settings"
        ]

        assert "callbacks" not in litellm_settings
