from langchain_classic.agents import create_react_agent
from langchain_classic.agents import create_tool_calling_agent
from ..llm import get_llm
from ..tools import rag_search
from ..memory import add_memory
from ..executor import create_executor
from ..prompt_library import basic_prompt, advanced_prompt, tool_calling_prompt

avaible_tools = [rag_search]

def create_orchestrator():
  # Load LLM model
  llm = get_llm()

  # Create a react agent
  agent = create_tool_calling_agent(llm=llm, tools=avaible_tools, prompt=tool_calling_prompt) # Move tools to config.json

  # Create agent executor class
  agent_executor = create_executor(agent=agent, tools=avaible_tools, verbose=True, handle_parsing_errors=True)

  # Add memory to agent executor
  agent_with_memory = add_memory(agent_executor)

  return agent_with_memory