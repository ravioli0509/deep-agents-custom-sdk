"""Load ``.env`` at the composition root."""

from __future__ import annotations

import os
from pathlib import Path

from dotenv import dotenv_values, load_dotenv

from deep_agents_sdk.monitoring.langsmith_upload import configure_langsmith_upload
from deep_agents_sdk.utils.logger import get_logger

logger = get_logger(__name__)

ENV_DIR: Path | None = None
"""Override for tests; otherwise the working directory."""


def load_env() -> None:
    """Load ``.env`` from the working directory if present, letting the file win."""
    env_path = (ENV_DIR or Path.cwd()) / ".env"
    if not env_path.is_file():
        logger.debug("No .env at %s; using the ambient environment", env_path)
    else:
        overridden = sorted(
            key
            for key, value in dotenv_values(env_path).items()
            if value is not None and key in os.environ and os.environ[key] != value
        )
        load_dotenv(env_path, override=True)
        if overridden:
            logger.info(
                "Using .env over the ambient environment for: %s",
                ", ".join(overridden),
            )
        logger.debug("Loaded environment from %s", env_path)
    configure_langsmith_upload()
