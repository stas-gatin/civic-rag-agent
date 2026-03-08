# LangChain Ingestion Pipeline

This folder contains the **LangChain-based ingestion pipeline** that replaces the custom/LlamaIndex implementation in `ingestion/`. It is modular, config-driven, and ready for LangSmith observability.

## Structure

- **`config.py`** — Loads all parameters from `config.json` (paths, chunking, embeddings, vector store, batch sizes). No hardcoded values.
- **`loaders/`** — Document loading with LangChain (`PyPDFLoader`, `TextLoader`). Discovers PDF/TXT under `datos_path` and attaches metadata (region, category, file_name).
- **`splitters/`** — Hierarchical chunking: child chunks (child_chunk_size, child_chunk_overlap) and parent chunks (parent_chunk_size, parent_chunk_overlap); separators from config.
- **`embedders/`** — Embedding generation via LangChain `Embeddings` (E5-compatible wrapper with optional `passage:`/`query:` prefix and normalization).
- **`storage/`** — ChromaDB via LangChain (`langchain-chroma` or `langchain_community.vectorstores.Chroma`). Persist directory and collection name from config.
- **`pipeline.py`** — Orchestrates: load → split → embed → store. Runs offline.
- **`main.py`** — CLI entry point.

## Usage

From the **project root**:

```bash
# Install dependencies (LangChain stack)
pip install -r requirements.txt

# Run ingestion (append to existing collection)
python -m ingestion_langchain.main --config config.json --build

# Force full rebuild (delete collection and re-ingest)
python -m ingestion_langchain.main --config config.json --rebuild

# Log level
python -m ingestion_langchain.main --build --log-level DEBUG
```

## Configuration (`config.json`)

All parameters are in the project root `config.json`; there are no defaults in code.

| Section       | Keys                         | Purpose |
|---------------|------------------------------|--------|
| `datos_path`  | —                            | Root directory for documents (e.g. `data`). |
| `chunking`   | `child_chunk_size`, `child_chunk_overlap`, `parent_chunk_size`, `parent_chunk_overlap`, `separators` | Child chunks (small), then parent chunks (group children); both stored. |
| `embeddings` | `model_name`, `normalize`, `batch_size` | `model_name` is the full HuggingFace model ID (e.g. `intfloat/multilingual-e5-large`). |
| `database`   | `collection_name`, `persist_directory` | Chroma collection and persist path. |
| `ingestion`  | `vector_store_batch_size`, `supported_extensions` | Batch size for adding to Chroma; file extensions to load. |
| `logging`    | `level`, `log_file`          | Log level and optional log file (null for no file). |

Paths in config can be relative; they are resolved relative to the project root.

## LangSmith Observability

Use LangChain’s standard tracing. No custom wrappers required:

```bash
export LANGCHAIN_TRACING_V2=true
export LANGCHAIN_API_KEY=your_api_key
python -m ingestion_langchain.main --build
```

Traces will appear in your LangSmith project for document loading, splitting, embedding, and vector store operations.

## Pipeline Stages (comments in code)

1. **Config** — Load and resolve paths from `config.json`.
2. **Document loading** — Discover files under `datos_path`, load with LangChain loaders, attach metadata.
3. **Text splitting** — Split documents into chunks with `RecursiveCharacterTextSplitter`.
4. **Embeddings & store** — Create embedding model and Chroma vector store from config.
5. **Ingest** — Add chunks to Chroma in batches (`vector_store_batch_size`).

Errors in loading or parsing a single file are logged and do not stop the pipeline; the run continues with the rest of the documents.
