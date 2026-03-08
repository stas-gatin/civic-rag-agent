"""
Embedding stage: LangChain Embeddings implementation for E5-style models.
Uses sentence-transformers with optional "passage:" / "query:" prefix for E5,
and configurable normalization and batch size.
"""

import logging
import threading
from typing import Any

from langchain_core.embeddings import Embeddings

logger = logging.getLogger(__name__)

# E5-style models expect a prefix for retrieval quality
E5_PASSPAGE_PREFIX = "passage: "
E5_QUERY_PREFIX = "query: "


class E5Embeddings(Embeddings):
    """
    LangChain Embeddings wrapper for E5 / sentence-transformers models.
    Adds "passage: " prefix for document embeddings and "query: " for query embedding,
    and supports L2 normalization. Compatible with LangSmith observability.
    """

    def __init__(
        self,
        model_name: str,
        normalize: bool,
        encode_batch_size: int,
        use_e5_prefix: bool,
        device: str = "cpu",
        trust_remote_code: bool = True,
    ):
        # model_name is the full HuggingFace model ID (e.g. intfloat/multilingual-e5-large)
        self.model_name = model_name
        self.normalize = normalize
        self.encode_batch_size = encode_batch_size
        self.use_e5_prefix = use_e5_prefix
        self.device = device
        self.trust_remote_code = trust_remote_code
        self._model = None

    def _get_model(self):
        if self._model is not None:
            return self._model
        try:
            from langchain_huggingface import HuggingFaceEmbeddings
        except ImportError:
            raise ImportError(
                "HuggingFace embeddings require langchain-huggingface. "
                "Install: pip install langchain-huggingface"
            ) from None
        encode_kwargs: dict[str, Any] = {
            "normalize_embeddings": self.normalize,
            "batch_size": self.encode_batch_size,
        }
        self._model = HuggingFaceEmbeddings(
            model_name=self.model_name,
            encode_kwargs=encode_kwargs,
            model_kwargs={"trust_remote_code": self.trust_remote_code, "device": self.device},
        )
        logger.info("Loaded embedding model: %s (normalize=%s)", self.model_name, self.normalize)
        return self._model

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        """Embed a list of documents (passages). For E5, prefixes with 'passage:'."""
        if not texts:
            return []
        model = self._get_model()
        if self.use_e5_prefix:
            texts = [E5_PASSPAGE_PREFIX + t for t in texts]
        return model.embed_documents(texts)

    def embed_query(self, text: str) -> list[float]:
        """Embed a single query. For E5, prefixes with 'query:'."""
        model = self._get_model()
        if self.use_e5_prefix:
            text = E5_QUERY_PREFIX + text
        return model.embed_query(text)


class ThreadSafeEmbeddingsWrapper(Embeddings):
    """
    Wraps an Embeddings instance with a threading.Lock to ensure thread-safe 
    PyTorch inference during concurrent RAG queries.
    """
    def __init__(self, base_embeddings: Embeddings):
        self.base_embeddings = base_embeddings
        self._lock = threading.Lock()

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        with self._lock:
            return self.base_embeddings.embed_documents(texts)

    def embed_query(self, text: str) -> list[float]:
        with self._lock:
            return self.base_embeddings.embed_query(text)


def create_embeddings(embeddings_config: dict[str, Any]) -> Embeddings:
    """
    Build a LangChain Embeddings instance from config.
    model_name in config is the full HuggingFace model ID.
    Uses E5Embeddings (with passage/query prefix) when model name contains "e5".
    Wraps the resulting Embeddings in a ThreadSafe lock to prevent PyTorch crashes.
    """
    model_name = embeddings_config["model_name"]
    normalize = embeddings_config["normalize"]
    batch_size = embeddings_config["batch_size"]
    device = embeddings_config.get("device", "cpu")
    trust_remote_code = embeddings_config.get("trust_remote_code", True)
    use_e5_prefix = "e5" in model_name.lower()
    
    if use_e5_prefix:
        base_emb = E5Embeddings(
            model_name=model_name,
            normalize=normalize,
            encode_batch_size=batch_size,
            use_e5_prefix=True,
            device=device,
            trust_remote_code=trust_remote_code,
        )
        return ThreadSafeEmbeddingsWrapper(base_emb)
        
    try:
        from langchain_huggingface import HuggingFaceEmbeddings
    except ImportError:
        raise ImportError(
            "HuggingFace embeddings require langchain-huggingface. "
            "Install: pip install langchain-huggingface"
        ) from None
        
    base_emb = HuggingFaceEmbeddings(
        model_name=model_name,
        encode_kwargs={"normalize_embeddings": normalize},
        model_kwargs={"trust_remote_code": trust_remote_code, "device": device},
    )
    return ThreadSafeEmbeddingsWrapper(base_emb)
