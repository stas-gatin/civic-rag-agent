import logging
from typing import Any

from langchain_core.documents import Document

logger = logging.getLogger(__name__)


class NoOpReranker:
    """Fallback reranker that keeps retrieval order."""

    def rerank(self, query: str, docs: list[Document], top_n: int) -> list[Document]:
        return docs[:top_n]


class CrossEncoderReranker:
    """Cross-encoder reranker using sentence-transformers."""

    def __init__(self, model_name: str, max_length: int = 512, batch_size: int = 16, device: str = "cpu", trust_remote_code: bool = True):
        from sentence_transformers import CrossEncoder

        self.model = CrossEncoder(
            model_name,
            max_length=max_length,
            device=device,
            trust_remote_code=trust_remote_code
        )
        self.batch_size = batch_size
        self.model_name = model_name

    def rerank(self, query: str, docs: list[Document], top_n: int) -> list[Document]:
        if not docs:
            return []

        pairs = [(query, doc.page_content) for doc in docs]
        scores = self.model.predict(pairs, batch_size=self.batch_size)
        ranked = sorted(
            zip(docs, scores),
            key=lambda item: float(item[1]),
            reverse=True,
        )
        return [doc for doc, _ in ranked[:top_n]]


def create_reranker(config: dict[str, Any] | None) -> Any:
    """
    Build reranker from config.

    Expected config structure:
    {
      "enabled": true,
      "provider": "sentence_transformers",
      "model_name": "BAAI/bge-reranker-v2-m3",
      "max_length": 512,
      "batch_size": 16
    }
    """
    if not config or not config.get("enabled", False):
        logger.info("Reranker disabled: using retrieval order.")
        return NoOpReranker()

    provider = config.get("provider", "sentence_transformers")
    if provider != "sentence_transformers":
        logger.warning(
            "Unsupported reranker provider '%s'. Falling back to NoOp.", provider
        )
        return NoOpReranker()

    model_name = config.get("model_name", "BAAI/bge-reranker-v2-m3")
    max_length = int(config.get("max_length", 512))
    batch_size = int(config.get("batch_size", 16))
    device = config.get("device", "cpu")
    trust_remote_code = config.get("trust_remote_code", True)

    try:
        reranker = CrossEncoderReranker(
            model_name=model_name,
            max_length=max_length,
            batch_size=batch_size,
            device=device,
            trust_remote_code=trust_remote_code
        )
        logger.info("Loaded reranker model: %s", model_name)
        return reranker
    except Exception as exc:
        logger.warning(
            "Failed to load reranker model '%s': %s. Falling back to NoOp.",
            model_name,
            exc,
        )
        return NoOpReranker()
