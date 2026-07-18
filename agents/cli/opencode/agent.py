# SPDX-License-Identifier: Apache-2.0
# Copyright (C) 2026, The Exgentic organization and its contributors.

from __future__ import annotations

import os
from typing import Any, ClassVar

from ....core.types import ModelSettings
from ..base import ExecutionBackend, ProxyBackedAgent, ProxyBackedMCPAgentInstance
from .cli import OpenCodeCLI, OpenCodeCLIConfig


class OpenCodeAgentInstance(ProxyBackedMCPAgentInstance):
    """OpenCode CLI agent routed through an Exgentic LiteLLM proxy."""
    force_environment_tool_choice = True

    def __init__(
        self,
        session_id: str,
        model_id: str,
        max_steps: int = 150,
        execution_backend: ExecutionBackend = ExecutionBackend.DOCKER,
        model_settings: ModelSettings | None = None,
        litellm_params_extra: dict[str, object] | None = None,
    ) -> None:
        self._opencode_model_alias = "backend"
        super().__init__(
            session_id,
            model_id,
            max_steps=max_steps,
            model_alias=self._opencode_model_alias,
            execution_backend=execution_backend,
            model_settings=model_settings,
            litellm_params_extra=litellm_params_extra,
        )
        self._opencode_log = self.paths.agent_dir / "opencode_cli.log"

    @property
    def cli_display_name(self) -> str:
        return "OpenCode CLI"

    def _build_cli(self) -> OpenCodeCLI:
        return OpenCodeCLI(
            env=os.environ.copy(),
            log_path=self._opencode_log,
            config_dir=self.paths.agent_dir / "opencode_config",
            logger=self.logger,
            runner=self.execution_backend,
        )

    def _run_cli(
        self,
        cli: OpenCodeCLI,
        prompt: str,
        mcp_host: str,
        mcp_port: int,
        proxy: Any,
    ) -> Any:
        config = OpenCodeCLIConfig(
            mcp_host=mcp_host,
            mcp_port=mcp_port,
            provider_url=proxy.base_url,
            backend_model=self.model_id,
            model_alias=self._opencode_model_alias,
            max_steps=self.max_steps,
        )
        return cli.run(prompt=prompt, config=config).stdout

    def _stringify_empty_output(self) -> bool:
        return True


class OpenCodeAgent(ProxyBackedAgent):
    display_name: ClassVar[str] = "OpenCode CLI"
    slug_name: ClassVar[str] = "opencode_cli"
    execution_backend: ExecutionBackend = ExecutionBackend.DOCKER

    @classmethod
    def _get_instance_class(cls):
        return OpenCodeAgentInstance
