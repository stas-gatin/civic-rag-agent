from langchain_classic.agents import AgentExecutor

def fix_parser_error(error: Exception) -> str:
    return f"Error: {str(error)}. PLEASE RECOVER: You answered naturally but missed the format. You MUST start your response with 'Final Answer:'."

def create_executor(agent: object, tools: list, verbose: bool, handle_parsing_errors: bool) -> object:
    agent_executor = AgentExecutor(
        agent=agent,
        tools=tools,
        verbose=verbose,
        handle_parsing_errors=fix_parser_error
    )

    return agent_executor
