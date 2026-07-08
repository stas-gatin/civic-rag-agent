import os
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

    base_url = config.get("api_base")
    api_key_val = config.get("api_key")
    max_tokens = config.get("max_tokens")
    top_p = config.get("top_p")
    
    if api_key_val and api_key_val.startswith("env:"):
        api_key = os.environ.get(api_key_val.replace("env:", ""))
    else:
        api_key = api_key_val

    kwargs = {
        "model": model_name,
        "temperature": temperature,
        "timeout": 120.0,
        "max_retries": 2
    }
    
    if base_url:
        kwargs["base_url"] = base_url
    if api_key:
        kwargs["api_key"] = api_key
    if max_tokens:
        kwargs["max_tokens"] = max_tokens
    if top_p is not None:
        kwargs["model_kwargs"] = {"top_p": top_p}

    kwargs["streaming"] = False

    return ChatOpenAI(**kwargs)
