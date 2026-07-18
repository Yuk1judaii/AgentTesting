# SPDX-License-Identifier: Apache-2.0
# Copyright (C) 2026, The Exgentic organization and its contributors.

from __future__ import annotations

import json
from pathlib import Path

from ..base import BaseCLIConfig, BaseCLIWrapper, ExecutionBackend
from ..command_runner import ContainerRunner

_EVALUATOR_PROMPT = """You are an Exgentic benchmark evaluation agent operating in solo mode.

Follow the benchmark policy and task instructions provided in the user prompt.

You must use only tools whose names start with environment_.
Never call bash, edit, read, write, grep, glob, task, webfetch, skill, or any other non-environment tool.

Never produce ordinary assistant text.
Every message intended for the simulated user must be sent by calling environment_message with a content argument.
If you need to ask the user for information, call environment_message.
If you need to provide information to the user, call environment_message.
If an environment action is required, call the corresponding environment_ tool.

Make exactly one environment tool call at a time.
After receiving the next observation, continue with the next appropriate environment tool call.
Do not stop until the benchmark environment indicates that the task is finished."""

class OpenCodeCLIConfig(BaseCLIConfig):
    """Runtime configuration for a headless OpenCode benchmark turn."""

    backend_model: str
    model_alias: str = "backend"
    provider_id: str = "exgentic"
    agent_name: str = "exgentic-evaluator"
    max_steps: int = 150
    mcp_timeout_ms: int = 600_000
    image: str = "exgentic-opencode:dev"

    @property
    def model_ref(self) -> str:
        return f"{self.provider_id}/{self.model_alias}"


class OpenCodeCLI(BaseCLIWrapper):
    """Run OpenCode non-interactively against Exgentic's MCP environment."""

    def __init__(
        self,
        env: dict[str, str] | None = None,
        log_path: Path | None = None,
        config_dir: Path | None = None,
        logger=None,
        runner: ExecutionBackend = ExecutionBackend.PROCESS,
    ) -> None:
        super().__init__(
            env=env,
            log_path=log_path,
            config_dir=config_dir,
            logger=logger,
            runner=runner,
        )
        self.config_prefix = "opencode_cli_"
        self.spawn_error_message = "Failed to start OpenCode CLI"

    def build_env(self, *, cfg_root: Path, prompt: str, config: OpenCodeCLIConfig) -> dict[str, str]:
        env = self.env.copy()
        runtime_root = self._runtime_root(cfg_root, config)
        env["HOME"] = str(runtime_root)
        env["XDG_CONFIG_HOME"] = str(runtime_root / ".config")
        env["XDG_DATA_HOME"] = str(runtime_root / ".local" / "share")
        env["OPENCODE_CONFIG"] = str(runtime_root / "opencode.json")
        env["EXGENTIC_OPENCODE_API_KEY"] = "dummy-api-key"
        self._include_container_host_in_no_proxy(env)
        return env

    def build_command(self, *, cfg_root: Path, prompt: str, config: OpenCodeCLIConfig) -> list[str]:
        mcp_host = self._container_host(config.mcp_host)
        provider_url = self._container_url(config.provider_url)
        mcp_url = f"http://{mcp_host}:{config.mcp_port}/mcp"

        opencode_config = {
            "$schema": "https://opencode.ai/config.json",
            "model": config.model_ref,
            "provider": {
                config.provider_id: {
                    "npm": "@ai-sdk/openai-compatible",
                    "name": "Exgentic LiteLLM Proxy",
                    "options": {
                        "baseURL": self._openai_base_url(provider_url),
                        "apiKey": "{env:EXGENTIC_OPENCODE_API_KEY}",
                    },
                    "models": {
                        config.model_alias: {
                            "name": f"Exgentic backend ({config.backend_model})",
                        }
                    },
                }
            },
            "mcp": {
                "environment": {
                    "type": "remote",
                    "url": mcp_url,
                    "enabled": True,
                    "oauth": False,
                    "timeout": config.mcp_timeout_ms,
                }
            },
            "agent": {
                config.agent_name: {
                    "description": "Execute one Exgentic benchmark task using only environment MCP actions.",
                    "mode": "primary",
                    "model": config.model_ref,
                    "prompt": _EVALUATOR_PROMPT,
                    "steps": config.max_steps,
                    # OpenCode evaluates matching permission rules in order;
                    # the final, more-specific environment rule wins.
                    "tools": {
                        "*": False,
                        "environment_*": True,
                    },
                }
            },
        }
        config_path = cfg_root / "opencode.json"
        config_path.parent.mkdir(parents=True, exist_ok=True)
        config_path.write_text(json.dumps(opencode_config, indent=2), encoding="utf-8")

        return [
            "opencode",
            "--print-logs",
            "--log-level",
            "DEBUG",
            "run",
            "--pure",
            "--model",
            config.model_ref,
            "--agent",
            config.agent_name,
            "--format",
            "json",
            prompt,
        ]

    def _runtime_root(self, cfg_root: Path, config: OpenCodeCLIConfig) -> Path:
        if isinstance(self.runner, ContainerRunner):
            return Path(config.image_workdir)
        return cfg_root

    def _container_host(self, host: str) -> str:
        if isinstance(self.runner, ContainerRunner) and host in ("0.0.0.0", "127.0.0.1", "localhost"):
            return self.runner.host_gateway
        return host

    def _container_url(self, url: str) -> str:
        if not isinstance(self.runner, ContainerRunner):
            return url
        for local in ("://127.0.0.1:", "://localhost:"):
            if local in url:
                return url.replace(local, f"://{self.runner.host_gateway}:")
        return url

    def _include_container_host_in_no_proxy(self, env: dict[str, str]) -> None:
        if not isinstance(self.runner, ContainerRunner):
            return
        for key in ("NO_PROXY", "no_proxy"):
            entries = [value.strip() for value in env.get(key, "").split(",") if value.strip()]
            if self.runner.host_gateway not in entries:
                entries.append(self.runner.host_gateway)
            env[key] = ",".join(entries)

    @staticmethod
    def _openai_base_url(url: str) -> str:
        normalized = url.rstrip("/")
        return normalized if normalized.endswith("/v1") else f"{normalized}/v1"
