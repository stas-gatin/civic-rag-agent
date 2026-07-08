# civic-rag-agent

A multilingual, RAG-based AI assistant that helps citizens find information from
official public sources. It answers questions about public services (healthcare,
education, administrative procedures) grounded **only** in the documents you ingest
into its knowledge base — it never accesses personal or private user data.

The assistant retrieves information through a Retrieval-Augmented Generation (RAG)
pipeline built on **LangChain** and **ChromaDB**, and exposes both a command-line
interface and a web chat UI.

## Features

- **RAG over your own documents** — ingest PDF/TXT/DOCX files into a local ChromaDB
  vector store.
- **Hierarchical chunking** — small child chunks for precise retrieval, larger parent
  chunks for context.
- **Multilingual embeddings & reranking** — `intfloat/multilingual-e5-large` for
  embeddings and `BAAI/bge-reranker-v2-m3` for reranking.
- **Agentic query flow** — a tool-calling agent decomposes complex questions into
  targeted sub-queries and searches the knowledge base by region and category.
- **Multiple frontends** — a CLI (`query_langchain/app.py`) and a FastAPI web app
  (`web_app/`).
- **Optional LangSmith tracing** for observability.

## Screenshots

Setup screen — pick your autonomous community and category before starting:

![Setup screen](docs/screenshots/setup.png)

Example conversation — grounded, step-by-step answers with the source cited:

![Chat interface](docs/screenshots/chat.png)

## Project structure

```
.
├── config.json              # Central configuration (chunking, embeddings, reranker, LLM, ...)
├── requirements.txt
├── ingestion_langchain/     # Offline ingestion pipeline: load → split → embed → store
├── query_langchain/         # Agent: LLM, RAG tool, orchestrator, memory, prompts + CLI
├── web_app/                 # FastAPI server + static chat UI
└── data/                    # Your source documents (not tracked in git)
```

## Requirements

- Python 3.10+
- [Tesseract OCR](https://github.com/tesseract-ocr/tesseract) (only if OCR is enabled
  in `config.json` for scanned PDFs)
- An OpenAI API key (the default LLM is `gpt-4o-mini`)

## Setup

1. Clone the repository and install dependencies:

   ```bash
   pip install -r requirements.txt
   ```

2. Configure environment variables:

   ```bash
   cp .env.example .env
   # then edit .env and set at least OPENAI_API_KEY
   ```

3. Add your documents under `data/`. Organize them by category and region, e.g.:

   ```
   data/
   ├── Salud/<Region>/...pdf
   └── Educacion/<Region>/...pdf
   ```

## Usage

### 1. Ingest documents (build the knowledge base)

From the project root:

```bash
# Append new documents to the existing collection
python -m ingestion_langchain.main --config config.json --build

# Force a full rebuild (delete the collection and re-ingest)
python -m ingestion_langchain.main --config config.json --rebuild
```

See [`ingestion_langchain/README.md`](ingestion_langchain/README.md) for details on the
ingestion pipeline.

### 2. Query from the command line

```bash
python -m query_langchain.app
```

### 3. Run the web app

```bash
python web_app/server.py
```

Then open http://localhost:8086 in your browser.

## Configuration

All parameters live in [`config.json`](config.json) — there are no hardcoded defaults in
code. Key sections:

| Section       | Purpose                                                            |
|---------------|-------------------------------------------------------------------|
| `chunking`    | Child/parent chunk sizes, overlaps, and separators.               |
| `embeddings`  | Embedding model, device, batch size, normalization.               |
| `reranker`    | Reranker model and retrieval `top_k`.                             |
| `database`    | ChromaDB collection name and persist directory.                   |
| `ingestion`   | Supported file extensions and batch size.                         |
| `parser`      | OCR settings for scanned documents.                               |
| `llm`         | Bot name, model name, temperature.                                |

### Using a custom OpenAI-compatible LLM

By default the agent uses OpenAI (`gpt-4o-mini`). To point it at any
OpenAI-compatible endpoint, add the following optional keys to the `llm` section of
`config.json`:

```json
"llm": {
  "bot_name": "civic-rag-agent",
  "model_name": "your-model-name",
  "temperature": 0.7,
  "api_base": "https://your-endpoint/v1",
  "api_key": "env:YOUR_API_KEY_ENV_VAR",
  "max_tokens": 512,
  "top_p": 0.9
}
```

Use the `env:` prefix on `api_key` to read the key from an environment variable instead
of storing it in the file. Remove these keys to fall back to the default OpenAI setup.

## Observability (optional)

Set the `LANGCHAIN_*` variables in `.env` to send traces to
[LangSmith](https://smith.langchain.com/). Set `LANGCHAIN_TRACING_V2=false` to disable.

## License

No license file is included yet. Add one before publishing if you intend to allow reuse.
