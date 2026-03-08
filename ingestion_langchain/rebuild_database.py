import os
import sys
import logging
from pathlib import Path

# Add the project root to the Python path
project_root = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(project_root))

from ingestion_langchain.config import load_config
from ingestion_langchain.pipeline import run_ingestion
from ingestion_langchain.main import setup_logging

def main():
    print("🚀 Inicia el proceso de recarga de la base de datos (Vectorización)...")
    config_path = str(project_root / "config.json")
    
    # Load config to setup logging
    config = load_config(config_path)
    log_cfg = config.get("logging", {})
    setup_logging(
        log_level=log_cfg.get("level", "INFO"), 
        log_file=log_cfg.get("log_file")
    )

    # force_rebuild=True -> Deletes old ChromaDB collection and vectorize everything again
    result = run_ingestion(config_path=config_path, force_rebuild=True)
    
    if "error" in result:
        print(f"❌ Error durante la ingestión: {result['error']}")
        sys.exit(1)
        
    print("✅ Base de datos reconstruida con éxito!")
    print(f"📊 Resumen: {result}")

if __name__ == "__main__":
    main()
