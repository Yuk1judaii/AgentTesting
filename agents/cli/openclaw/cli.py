# SPDX-License-Identifier: Apache-2.0
# Copyright (C) 2026, The Exgentic organization and its contributors.

from __future__ import annotations

import json
from pathlib import Path

from pydantic import Field

from ..base import BaseCLIConfig, BaseCLIWrapper, ExecutionBackend
from ..command_runner import ContainerRunner


class OpenClawCLIConfig(BaseCLIConfig):
    """Runtime configuration for one embedded OpenClaw benchmark turn."""

    backend_model: str
    model_alias: str = "backend"
    provider_id: str = "exgentic"
    agent_id: str = "main"
    session_key: str
    timeout_seconds: int = 0
    mcp_timeout_ms: int = 600_000
    mcp_connect_timeout_ms: int = 30_000
    allowed_tools: list[str] = Field(default_factory=list)
    image: str = "exgentic-openclaw:dev"

    @property
    def model_ref(self) -> str:
        return f"{self.provider_id}/{self.model_alias}"


class OpenClawCLI(BaseCLIWrapper):
    """Run OpenClaw's embedded agent with Exgentic as its only tool source."""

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
        self.config_prefix = "openclaw_cli_"
        self.spawn_error_message = "Failed to start OpenClaw CLI"

    def build_env(self, *, cfg_root: Path, prompt: str, config: OpenClawCLIConfig) -> dict[str, str]:
        env = self.env.copy()
        runtime_root = self._runtime_root(cfg_root, config)
        env["HOME"] = str(runtime_root)
        self._include_container_host_in_no_proxy(env)
        return env

    def build_command(self, *, cfg_root: Path, prompt: str, config: OpenClawCLIConfig) -> list[str]:
        runtime_root = self._runtime_root(cfg_root, config)
        state_dir = cfg_root / ".openclaw"
        workspace_dir = cfg_root / "workspace"
        state_dir.mkdir(parents=True, exist_ok=True)
        workspace_dir.mkdir(parents=True, exist_ok=True)

        task_path = cfg_root / "task.md"
        task_path.write_text(prompt, encoding="utf-8")

        mcp_host = self._container_host(config.mcp_host)
        provider_url = self._container_url(config.provider_url)
        mcp_url = f"http://{mcp_host}:{config.mcp_port}/mcp"
        model_ref = config.model_ref

        openclaw_config = {
            "models": {
                "mode": "replace",
                "providers": {
                    config.provider_id: {
                        "baseUrl": self._openai_base_url(provider_url),
                        "apiKey": "dummy-api-key",
                        "api": "openai-completions",
                        "models": [
                            {
                                "id": config.model_alias,
                                "name": f"Exgentic backend ({config.backend_model})",
                                "reasoning": False,
                                "input": ["text"],
                                "cost": {
                                    "input": 0,
                                    "output": 0,
                                    "cacheRead": 0,
                                    "cacheWrite": 0,
                                },
                                "contextWindow": 200_000,
                                "maxTokens": 32_768,
                            }
                        ],
                    }
                },
            },
            "agents": {
                "defaults": {
                    "model": {"primary": model_ref},
                    "models": {model_ref: {}},
                    "workspace": str(runtime_root / "workspace"),
                    "memorySearch": {"enabled": False},
                    "skipBootstrap": True,
                    "contextInjection": "never",
                },
                "list": [
                    {
                        "id": config.agent_id,
                        "name": "Exgentic Benchmark Agent",
                        "model": model_ref,
                        "skills": [],
                        "tools": {"allow": ["bundle-mcp"]},
                    }
                ],
            },
            # Restrict the embedded agent to tools materialized from mcp.servers.
            "tools": {
                "profile": "coding",
                "allow": ["bundle-mcp"],
            },
            "mcp": {
                "servers": {
                    "environment": {
                        "url": mcp_url,
                        "transport": "streamable-http",
                        "enabled": True,
                        "requestTimeoutMs": config.mcp_timeout_ms,
                        "connectionTimeoutMs": config.mcp_connect_timeout_ms,
                        "supportsParallelToolCalls": False,
                        "toolFilter": {"include": config.allowed_tools},
                    }
                }
            },
        }
        config_path = state_dir / "openclaw.json"
        config_path.write_text(json.dumps(openclaw_config, indent=2), encoding="utf-8")

        return [
            "openclaw",
            "agent",
            "--agent",
            config.agent_id,
            "--session-key",
            config.session_key,
            "--message-file",
            str(runtime_root / "task.md"),
            "--model",
            model_ref,
            "--local",
            "--json",
            "--timeout",
            str(config.timeout_seconds),
        ]

    def _runtime_root(self, cfg_root: Path, config: OpenClawCLIConfig) -> Path:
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
