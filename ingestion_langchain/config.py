"""
Centralized configuration for the LangChain ingestion pipeline.
All parameters are loaded from config.json; no hardcoded defaults.
"""

import json
import logging
from pathlib import Path
from typing import Any

logger = logging.getLogger(__name__)


def load_config(config_path: str = "config.json") -> dict[str, Any]:
    """
    Load configuration from a JSON file. Path is resolved relative to project root
    (parent of ingestion_langchain) if not absolute.
    """
    path = Path(config_path)
    if not path.is_absolute():
        project_root = Path(__file__).resolve().parent.parent
        path = project_root / config_path
    if not path.exists():
        raise FileNotFoundError(f"Config file not found: {path}")
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def get_datos_path(config: dict[str, Any]) -> Path:
    """Resolve datos_path to an absolute Path (relative to project root if needed)."""
    raw = config["datos_path"]
    path = Path(raw)
    if not path.is_absolute():
        project_root = Path(__file__).resolve().parent.parent
        path = project_root / raw
    return path
