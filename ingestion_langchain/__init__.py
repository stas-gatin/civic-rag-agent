"""
LangChain-based ingestion pipeline for the RAG system.
Modular stages: loaders -> splitters -> embedders -> storage.
"""

from .config import load_config, get_datos_path
from .rag_search_service import RAGSearchService

__all__ = ["load_config", "get_datos_path", "RAGSearchService"]
