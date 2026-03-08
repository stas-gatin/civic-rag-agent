from .config import load_config
from .embedders import create_embeddings
from .reranker import create_reranker
from .splitters import create_splitters
from .storage import (
    get_vector_store,
    get_parent_document_retriever,
    query_documents
)


class RAGSearchService:
    """
    Service responsible for executing RAG-based document search.
    Initialized once and reused across multiple queries.
    """

    def __init__(self, config_path: str = "config.json"):
        # 1. Load configuration
        self.config = load_config("config.json")

        # 2. Initialize embeddings
        self.embedding_model = create_embeddings(
            self.config["embeddings"]
        )

        # 3. Initialize vector store
        self.vector_store = get_vector_store(
            persist_directory=self.config["database"]["persist_directory"],
            collection_name=self.config["database"]["collection_name"],
            embedding=self.embedding_model
        )

        # 4. Initialize splitters
        parent_splitter, child_splitter = create_splitters(
            self.config["chunking"]
        )

        # 5. Initialize retriever
        self.retriever = get_parent_document_retriever(
            vector_store=self.vector_store,
            parent_splitter=parent_splitter,
            child_splitter=child_splitter,
            persist_directory=self.config["database"]["persist_directory"]
        )

        # 6. Initialize reranker (optional, configurable)
        self.reranker = create_reranker(self.config.get("reranker"))

    def search(
        self,
        query: str,
        region: str | None = None,
        category: str | None = None,
        top_k: int = 3
    ):
        """
        Executes a RAG search query.

        :param query: user query text
        :param region: region filter (e.g., "Madrid")
        :param category: category filter (e.g., "Health")
        :param top_k: number of results to return
        :return: list of Document objects
        """
        reranker_cfg = self.config.get("reranker", {})
        retrieval_top_k = int(reranker_cfg.get("retrieval_top_k", max(top_k, 3)))

        retrieved_docs = query_documents(
            retriever=self.retriever,
            query=query,
            region=region,
            category=category,
            top_k=retrieval_top_k
        )

        return self.reranker.rerank(
            query=query,
            docs=retrieved_docs,
            top_n=top_k,
        )
