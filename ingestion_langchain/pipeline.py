"""
Ingestion pipeline: orchestrates load -> split -> embed -> store.
Runs offline; all parameters come from config.json. LangSmith observability
works out of the box when LANGCHAIN_TRACING_V2 and LANGCHAIN_API_KEY are set.
"""
from dotenv import load_dotenv
load_dotenv()
import os
os.environ["LANGCHAIN_PROJECT"] = "civic-rag-agent-Ingestion-DB"

import logging
from typing import Any
from tqdm import tqdm

from .config import load_config, get_datos_path
from .loaders import load_documents_from_path
from .embedders import create_embeddings
from .storage import get_vector_store

from .splitters import create_splitters
from .storage import get_vector_store, get_parent_document_retriever

logger = logging.getLogger(__name__)


def run_ingestion(
    config_path: str = "config.json",
    force_rebuild: bool = False,
) -> dict[str, Any]:
    """
    Run the full ingestion pipeline:
    1. Load config from config_path
    2. Load documents from datos_path (LangChain loaders)
    3. Split documents into chunks (LangChain text splitter)
    4. Create embeddings and Chroma vector store from config
    5. Add chunks to the vector store in batches

    Returns a small summary dict (e.g. num_documents, num_chunks, errors).
    """
    # --- Stage 0: Config ---
    config = load_config(config_path)
    datos_path = get_datos_path(config)
    if not datos_path.exists():
        logger.error("Data path does not exist: %s", datos_path)
        return {"error": "datos_path does not exist", "path": str(datos_path)}

    ingestion_config = config["ingestion"]
    chunking_config = config["chunking"]
    embeddings_config = config["embeddings"]
    database_config = config["database"]
    supported_extensions = ingestion_config["supported_extensions"]
    vector_store_batch_size = ingestion_config["vector_store_batch_size"]

    # --- Stage 1: Document loading ---
    logger.info("Stage 1: Loading documents from %s", datos_path)
    documents = load_documents_from_path(datos_path, supported_extensions)
    if not documents:
        logger.warning("No documents loaded; nothing to ingest")
        return {"num_documents": 0, "num_chunks": 0}

    # --- Stage 2: Text splitting (hierarchical: child + parent chunks) ---
    logger.info("Stage 2: Preparing parent and child splitters")
    parent_splitter, child_splitter = create_splitters(chunking_config)

    # --- Stage 3: Embeddings and vector store ---
    logger.info("Stage 3: Initializing Vector Store and DocStore")
    embedding = create_embeddings(embeddings_config)

    # Get or create the Chroma vector store
    vector_store = get_vector_store(
        persist_directory=config["database"]["persist_directory"],
        collection_name=config["database"]["collection_name"],
        embedding=embedding,
        force_recreate=force_rebuild,
    )

    # Create hierarchical retriever to handle parent-child chunking
    retriever = get_parent_document_retriever(
        vector_store=vector_store,
        parent_splitter=parent_splitter,
        child_splitter=child_splitter,
        persist_directory=database_config["persist_directory"]
    )

    # --- Stage 4: Ingest into vector store ---
    logger.info("Stage 4: Adding chunks to vector store (batch_size=%d)", vector_store_batch_size)

    # IMPORTANT: We feed WHOLE documents. The retriever will split them itself.
    # To make tqdm work, we will iterate over the list of documents
    for doc in tqdm(documents, desc="Ingesting documents"):
        retriever.add_documents(
            [doc], 
            ids=None,
            config={
                "run_name": f"Ingestion",
                "metadata": {
                    "source_file": doc.metadata.get('source'),
                },
                "tags": ["database_management"]
            }
        )

    logger.info("Ingestion complete.")

    # Count number of the chunks
    num_chunks = vector_store._collection.count()

    return {
            "num_documents": len(documents),
            "num_chunks": num_chunks,
            "persist_directory": config["database"]["persist_directory"]
        }