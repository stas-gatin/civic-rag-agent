"""
Vector store stage: ChromaDB via LangChain. Persists document chunks with embeddings.
All settings (collection name, persist directory) come from config.
"""

import json
import logging
from pathlib import Path
from typing import Any

from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings
from langchain_classic.storage import LocalFileStore
from langchain_classic.storage import create_kv_docstore
from langchain_classic.retrievers import ParentDocumentRetriever

logger = logging.getLogger(__name__)

Chroma = None


def get_parent_document_retriever(
    vector_store: Any,
    parent_splitter: Any,
    child_splitter: Any,
    persist_directory: str
) -> ParentDocumentRetriever:
    """
    Create a ParentDocumentRetriever using the given vector store and splitters.
    """
    # Create directory for parent cache if it doesn't exist
    parent_cache_path = Path(persist_directory) / "parent_cache"
    parent_cache_path.mkdir(parents=True, exist_ok=True)
    
    # Create a local file store for parent documents
    fs = LocalFileStore(str(parent_cache_path))
    store = create_kv_docstore(fs)
    
    retriever = ParentDocumentRetriever(
        vectorstore=vector_store,
        docstore=store,
        child_splitter=child_splitter,
        parent_splitter=parent_splitter,
    )
    return retriever

def _get_chroma():
    global Chroma
    if Chroma is None:
        try:
            from langchain_chroma import Chroma as _Chroma
            Chroma = _Chroma
        except ImportError:
            try:
                from langchain_community.vectorstores import Chroma as _Chroma
                Chroma = _Chroma
            except ImportError as e:
                raise ImportError(
                    "Chroma vector store requires langchain-chroma or langchain-community. "
                    "Install: pip install langchain-chroma chromadb"
                ) from e
    return Chroma


def _sanitize_metadata(metadata: dict[str, Any]) -> dict[str, Any]:
    """Chroma accepts only str, int, float, bool. Convert or drop invalid values."""
    if not metadata:
        return {}
    out: dict[str, Any] = {}
    for k, v in metadata.items():
        if v is None:
            continue
        if isinstance(v, (bool, int, float, str)):
            out[k] = v
            continue
        try:
            if isinstance(v, (dict, list, tuple, set)):
                out[k] = json.dumps(v, ensure_ascii=False, default=str)
            else:
                out[k] = str(v)
        except Exception:
            out[k] = str(v)
    return out


def _sanitize_documents(documents: list[Document]) -> list[Document]:
    """Return new documents with sanitized metadata so Chroma accepts them."""
    return [
        Document(
            page_content=doc.page_content,
            metadata=_sanitize_metadata(doc.metadata),
        )
        for doc in documents
    ]


def get_vector_store(
    persist_directory: str,
    collection_name: str,
    embedding: Embeddings,
    *,
    force_recreate: bool = False,
) -> Any:
    """
    Create or load a Chroma vector store. Uses LangChain Chroma integration.
    Persist directory and collection name come from config.
    """
    ChromaCls = _get_chroma()
    persist_path = Path(persist_directory)
    persist_path.mkdir(parents=True, exist_ok=True)
    collection_metadata = {"hnsw:space": "cosine"}

    if force_recreate:
        try:
            import chromadb
            client = chromadb.PersistentClient(path=str(persist_path))
            client.delete_collection(name=collection_name)
            logger.info("Deleted existing collection %s for rebuild", collection_name)
        except Exception as e:
            logger.warning("Could not delete existing collection: %s", e)

    store = ChromaCls(
        collection_name=collection_name,
        embedding_function=embedding,
        persist_directory=str(persist_path),
        collection_metadata=collection_metadata,
    )
    logger.info(
        "Chroma vector store ready: collection=%s, path=%s",
        collection_name,
        persist_path,
    )
    return store


def add_documents_to_store(
    store: Any,
    documents: list[Document],
    batch_size: int = 100,
) -> None:
    """
    Add document chunks to the vector store in batches. Embeddings are computed
    by the store's embedding function (LangChain standard). Optional batch_size
    from config for large corpora.
    """
    if not documents:
        logger.warning("No documents to add to vector store")
        return
    docs = _sanitize_documents(documents)
    total = len(docs)
    for i in range(0, total, batch_size):
        batch = docs[i : i + batch_size]
        store.add_documents(batch)
        logger.debug("Added batch %d-%d of %d", i + 1, min(i + batch_size, total), total)
    logger.info("Added %d chunks to vector store", total)

def query_documents(
    retriever: ParentDocumentRetriever, 
    query: str, 
    top_k: int = 4,
    category: str = None,
    region: str = None
) -> list[Document]:
    """
    Professional search with dynamic metadata filtering.
    
    1. Orchestrates child-chunk vector search via Chroma.
    2. Applies $and logic for multiple metadata filters.
    3. Returns full parent documents from the DocStore.
    """
    if not query.strip():
        logger.warning("Empty query received.")
        return []

    # 1. Build the list of active filters
    final_filter = None
    category_filter = None
    if category:
        if category == "Educación Universitaria":
            category_filter = {
                "$or": [
                    {"category": "Educación Universitaria"},
                    {"category": "Educación"}
                ]
            }
        elif category == "Educación Escolar":
            category_filter = {
                "$or": [
                    {"category": "Educación Escolar"},
                    {"category": "Educación"}
                ]
            }
        elif category == "Educación":
            category_filter = {
                "$or": [
                    {"category": "Educación"},
                    {"category": "Educación Universitaria"},
                    {"category": "Educación Escolar"}
                ]
            }
        else:
            category_filter = {"category": category}
    
    region_filter = None
    if region:
        # If the requested region is already Estado, single filter
        if region.lower() == "estado":
            region_filter = {"region": "Estado"}
        else:
            # Include both the specific region and Estado (national level docs)
            region_filter = {
                "$or": [
                    {"region": region},
                    {"region": "Estado"}
                ]
            }

    # 2. Construct the 'where' structure for ChromaDB
    if category_filter and region_filter:
        final_filter = {"$and": [category_filter, region_filter]}
    elif category_filter:
        final_filter = category_filter
    elif region_filter:
        final_filter = region_filter

    # 3. Configure search parameters
    search_kwargs = {"k": top_k}
    if final_filter:
        search_kwargs["filter"] = final_filter

    logger.info(f"Querying retriever with kwargs: {search_kwargs}")
    
    # Create a lightweight copy of the retriever to be thread-safe for concurrent queries
    import copy
    thread_safe_retriever = copy.copy(retriever)
    thread_safe_retriever.search_kwargs = search_kwargs
    
    # Execute retrieval
    try:
        docs = thread_safe_retriever.invoke(
            query, 
            config={
                "run_name": "Retrieval",
                "metadata": {
                    "region_filter": region,
                    "category_filter": category
                },
                "tags": ["user_interaction"]
            }
        )
        logger.info(f"Successfully retrieved {len(docs)} parent documents.")
        return docs
    except Exception as e:
        logger.error(f"Error during retrieval process: {e}")
        return []