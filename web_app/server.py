import os
import sys

# Add the parent directory to Python path so we can import query_langchain
current_dir = os.path.dirname(os.path.abspath(__file__))
parent_dir = os.path.dirname(current_dir)
if parent_dir not in sys.path:
    sys.path.append(parent_dir)

from fastapi import FastAPI
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse
from pydantic import BaseModel
from dotenv import load_dotenv
import json
from pathlib import Path

load_dotenv()
os.environ["LANGCHAIN_PROJECT"] = "civic-rag-agent-User-Queries"

# Import the orchestrator agent securely
from query_langchain.agents import create_orchestrator
agent = create_orchestrator()

app = FastAPI(title="civic-rag-agent API")

@app.get("/api/config")
async def get_config():
    config_path = Path(parent_dir) / "config.json"
    try:
        with open(config_path, "r", encoding="utf-8") as f:
            cfg = json.load(f)
            bot_name = cfg.get("llm", {}).get("bot_name", "civic-rag-agent")
            return {"bot_name": bot_name}
    except Exception:
        return {"bot_name": "civic-rag-agent"}

class ChatRequest(BaseModel):
    user_id: str
    question: str
    region: str = "Madrid"
    category: str = "Salud"

@app.post("/api/chat")
async def chat_endpoint(request: ChatRequest):
    # Pass a unique session_id for each user to track history gracefully
    response = await agent.ainvoke(
        {
            "input": request.question,
            "region": request.region,
            "category": request.category
        },
        config={"configurable": {"session_id": request.user_id}}
    )
    
    # Extract the 'output' if the response is a dictionary
    if isinstance(response, dict):
        reply = response.get("output", "")
    else:
        reply = str(response)
        
    return {"reply": reply}

# Mount static files directly covering index.html, JS and CSS
static_dir = os.path.join(current_dir, "static")
os.makedirs(static_dir, exist_ok=True)
app.mount("/static", StaticFiles(directory=static_dir), name="static")

@app.get("/")
async def serve_index():
    return FileResponse(os.path.join(static_dir, "index.html"))

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8086)
