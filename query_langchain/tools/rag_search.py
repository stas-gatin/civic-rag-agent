import json
import asyncio
from langchain_core.tools import tool
from ingestion_langchain import RAGSearchService
from pydantic import BaseModel, Field
from ..llm.model import get_llm

class SubQueries(BaseModel):
    """Schema to break down a complex query into targeted sub-queries."""
    queries: list[str] = Field(
        description="List of 1 to 3 simple, targeted search queries optimized for a vector database search engine. Break down multi-part questions."
    )
    refined_category: str = Field(
        description="If the user query relates to university ('universidad', 'grado', etc.), output 'Educación Universitaria'. If it relates to school ('colegio', 'instituto', 'enseñanza media', etc.), output 'Educación Escolar'. Otherwise output the original category. For health ('Salud'), just output 'Salud'."
    )

retriever = RAGSearchService("")
# Lazily initialize or initialize here. However, get_llm() might need env vars loaded first in app.py
# If app.py loads dotenv, it's safer to instantiate inside the function or lazily.
# To be completely safe against early instantiation without API keys, we'll instantiate inside the run or via a getter.

@tool
async def rag_search(
    query_info: str
) -> str:
    """
    Semantic RAG search over the Citizen Knowledge Base (BCC).

    Use this tool to retrieve official, factual, or legal information
    (healthcare, education, social services, administrative procedures).

    Input:
        query_info (str):
            Either:
            - JSON string with keys:
              - search_query (required)
              - region (optional, default: "Madrid")
              - category (optional, default: "Salud")
            - Plain text query (fallback, uses default region and category)

    Returns:
        Plain text excerpts from relevant documents, including
        source, region, category, and content.
    """

    try:
        params = json.loads(query_info)
        search_query = params["search_query"]
        region = params.get("region", "Madrid")
        category = params.get("category", "Salud")
    except:
        search_query = query_info  # fallback, if not JSON
        region = "Madrid"
        category = "Salud"

    # 1. Break down the query using LLM
    llm = get_llm()
    structured_llm = llm.with_structured_output(SubQueries)
    
    prompt = (
        f"Analyze the following user search intent and break it down into 1 to 3 smaller, "
        f"very specific search queries for a vector-based RAG system. "
        f"Also, deduce the specific subcategory (e.g., 'Educación Universitaria' or 'Educación Escolar') if this is an education query.\n"
        f"Query: {search_query}\nOriginal Category: {category}"
    )
    
    try:
        sub_queries_result = await structured_llm.ainvoke(prompt)
        queries_to_run = sub_queries_result.queries
        # Use refined category if it's different and original was Educación
        if category == "Educación" and sub_queries_result.refined_category in ["Educación Universitaria", "Educación Escolar"]:
            category = sub_queries_result.refined_category
    except Exception as e:
        # Fallback to the original query if LLM structuring fails
        print(f"Sub-query generation failed: {e}")
        queries_to_run = [search_query]

    # 2. Run searches concurrently (thread-safe now via vector_store deepcopy)
    search_tasks = [
        asyncio.to_thread(retriever.search, q, region, category)
        for q in queries_to_run
    ]
    
    results = await asyncio.gather(*search_tasks)
    
    # 3. Deduplicate results
    seen_content = set()
    unique_docs = []
    
    for docs in results:
        if hasattr(docs, '__iter__'):
            for doc in docs:
                # Simple deduplication by content to avoid redundancy
                if doc.page_content not in seen_content:
                    seen_content.add(doc.page_content)
                    unique_docs.append(doc)

    # If no results, let the agent know
    if not unique_docs:
        return "No relevant documents found for this query in the specified region and category."

    # 4. Format the final output
    return "\n\n".join(
        f"[Source: {doc.metadata.get('source')}, "
        f"Region: {doc.metadata.get('region')}, "
        f"Category: {doc.metadata.get('category')}]\n"
        f"{doc.page_content}"
        for doc in unique_docs
    )