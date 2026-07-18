# SPDX-License-Identifier: Apache-2.0
# Copyright (C) 2026, The Exgentic organization and its contributors.

from __future__ import annotations

import os
import uuid
from typing import Any, ClassVar

from ....core.types import ModelSettings
from ..base import ExecutionBackend, ProxyBackedAgent, ProxyBackedMCPAgentInstance
from .cli import OpenClawCLI, OpenClawCLIConfig


class OpenClawAgentInstance(ProxyBackedMCPAgentInstance):
    """OpenClaw embedded agent routed through an Exgentic LiteLLM proxy."""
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
        self._openclaw_model_alias = "backend"
        super().__init__(
            session_id,
            model_id,
            max_steps=max_steps,
            model_alias=self._openclaw_model_alias,
            execution_backend=execution_backend,
            model_settings=model_settings,
            litellm_params_extra=litellm_params_extra,
        )
        self._openclaw_session_key = (
            f"exgentic-{session_id}-{uuid.uuid4().hex}"
        )
        self._openclaw_log = self.paths.agent_dir / "openclaw_cli.log"

    @property
    def cli_display_name(self) -> str:
        return "OpenClaw CLI"

    def _build_cli(self) -> OpenClawCLI:
        return OpenClawCLI(
            env=os.environ.copy(),
            log_path=self._openclaw_log,
            config_dir=self.paths.agent_dir / "openclaw_config",
            logger=self.logger,
            runner=self.execution_backend,
        )

    def _run_cli(
        self,
        cli: OpenClawCLI,
        prompt: str,
        mcp_host: str,
        mcp_port: int,
        proxy: Any,
    ) -> Any:
        config = OpenClawCLIConfig(
            mcp_host=mcp_host,
            mcp_port=mcp_port,
            provider_url=proxy.base_url,
            backend_model=self.model_id,
            model_alias=self._openclaw_model_alias,
            session_key=self._openclaw_session_key,
            allowed_tools=[action.name for action in self.actions],
        )
        return cli.run(prompt=prompt, config=config).stdout

    def _stringify_empty_output(self) -> bool:
        return True


class OpenClawAgent(ProxyBackedAgent):
    display_name: ClassVar[str] = "OpenClaw CLI"
    slug_name: ClassVar[str] = "openclaw_cli"
    execution_backend: ExecutionBackend = ExecutionBackend.DOCKER

    @classmethod
    def _get_instance_class(cls):
        return OpenClawAgentInstance
