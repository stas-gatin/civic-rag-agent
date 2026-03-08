from dotenv import load_dotenv
load_dotenv()

import os
os.environ["LANGCHAIN_PROJECT"] = "civic-rag-agent-User-Queries"

import asyncio
from .agents import create_orchestrator

agent = create_orchestrator()

async def ask(question: str):
    response = await agent.ainvoke(
        {
            "input": question,
            "region": "Madrid",
            "category": "Salud"    
        },
        config={"configurable": {"session_id": "user_abc123"}}
    )
    return response

async def main():
    loop = asyncio.get_event_loop()
    while True:
        q = await loop.run_in_executor(None, input, "User: ")
        if q.lower() in {"exit", "quit"}:
            break
        response = await ask(q)
        print("\nAgent:", response, "\n")

if __name__ == "__main__":
    asyncio.run(main())
