import json
from pathlib import Path
from langchain_openai import ChatOpenAI

def get_llm():
    # Load from central config
    config_path = Path(__file__).resolve().parent.parent.parent / "config.json"
    try:
        with open(config_path, "r", encoding="utf-8") as f:
            config = json.load(f).get("llm", {})
    except Exception:
        config = {}
        
    model_name = config.get("model_name", "gpt-4o-mini")
    temperature = config.get("temperature", 0)

    return ChatOpenAI(
        model=model_name,
        temperature=temperature
    )
