"""
CLI entry point for the LangChain ingestion pipeline.
Usage:
  python -m ingestion_langchain.main --config config.json [--build | --rebuild]
LangSmith: set LANGCHAIN_TRACING_V2=true and LANGCHAIN_API_KEY for observability.
"""

import argparse
import logging
import sys
from pathlib import Path

# Ensure project root is on path when run as script
_project_root = Path(__file__).resolve().parent.parent
if str(_project_root) not in sys.path:
    sys.path.insert(0, str(_project_root))

from ingestion_langchain.config import load_config
from ingestion_langchain.pipeline import run_ingestion

logger = logging.getLogger(__name__)


def setup_logging(log_level: str = "INFO", log_file: str | None = None) -> None:
    handlers: list[logging.Handler] = [logging.StreamHandler()]
    if log_file:
        handlers.append(logging.FileHandler(log_file, encoding="utf-8"))
    logging.basicConfig(
        level=getattr(logging, log_level.upper(), logging.INFO),
        format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
        handlers=handlers,
    )


def main() -> None:
    parser = argparse.ArgumentParser(
        description="LangChain ingestion pipeline: load documents, chunk, embed, store in Chroma."
    )
    parser.add_argument(
        "--config",
        type=str,
        default="config.json",
        help="Path to config.json (relative to project root)",
    )
    parser.add_argument(
        "--build",
        action="store_true",
        help="Run ingestion (skip if collection already has data)",
    )
    parser.add_argument(
        "--rebuild",
        action="store_true",
        help="Force rebuild: delete collection and run full ingestion",
    )
    parser.add_argument(
        "--log-level",
        type=str,
        default="INFO",
        choices=["DEBUG", "INFO", "WARNING", "ERROR"],
        help="Logging level",
    )
    parser.add_argument(
        "--log-file",
        type=str,
        default=None,
        help="Optional log file path",
    )
    args = parser.parse_args()

    # Load config for logging settings (path relative to project root)
    config_path = args.config
    if not Path(config_path).is_absolute():
        config_path = str(_project_root / args.config)
    config = load_config(config_path)
    log_cfg = config["logging"]
    log_level = log_cfg["level"]
    log_file = log_cfg["log_file"]
    setup_logging(log_level=log_level, log_file=log_file)

    if not args.build and not args.rebuild:
        print("Use --build to run ingestion or --rebuild to force a full rebuild.", file=sys.stderr)
        sys.exit(0)

    result = run_ingestion(config_path=args.config, force_rebuild=args.rebuild)
    if "error" in result:
        logger.error("Ingestion failed: %s", result["error"])
        sys.exit(1)
    print("Ingestion summary:", result)


if __name__ == "__main__":
    main()
