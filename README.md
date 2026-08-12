# **AGYRA**
# End-to-End Agentic Knowledge System for RAG, Graph Search, Memory, and Tool-Driven Reasoning

## Overview
This project is a hybrid Retrieval-Augmented Generation (RAG) system that combines:

- Vector retrieval (Qdrant + embedding + reranking)
- Graph retrieval (Neo4j + Graphiti)
- LangGraph orchestration for routing and answer generation
- Streamlit chat UI
- FastAPI ingestion/retrieval APIs
- LiteLLM proxy for model routing, fallback, caching, and Langfuse callbacks


## Runtime Architecture
1. `FastAPI` exposes ingestion + retrieval endpoints.
2. Ingestion pipeline extracts PDF chunks, embeds them, and writes to:
   - Qdrant (vector index)
   - Neo4j/Graphiti (graph facts)
3. `Streamlit` sends user queries to `ChatGraphApp`.
4. `ChatGraphApp` (LangGraph) runs route/grade/retrieve/generate nodes through `Chain`.
5. `Chain` queries LiteLLM proxy (`chat-primary`) and merges:
   - Ranked vector chunks
   - Graph facts
6. Answer is saved to short-term + long-term memory.

## Project Entrypoints
- API app factory: `app.py`
- API runner: `main.py`
- LiteLLM proxy runner: `litellm_server.py`
- Streamlit chat app: `streamlit_app.py`

## Prerequisites
- Python 3.11+
- Ollama running locally (for local models in `config/litellm_proxy.yaml`)
- Qdrant running on `http://localhost:6333`
- Neo4j running on `bolt://localhost:7687`
- Redis (for LiteLLM cache)
- Optional: Docker + Compose for local Langfuse (`langfuse-local/docker-compose.yml`)

## Setup
### 1) Create environment
```bash
python -m venv .venv
# Windows
.venv\Scripts\activate
```

### 2) Install dependencies

```bash
pip install -r requirements.txt
```

### 3) Environment variables
```bash
cp .env.example .env
```

Then update required values in `.env`:

- `EMBEDDING_BGE_M3`
- `BGE_RERANKER_V2_M3`
- `EMBEDDING_NOMIC`
- `LITELLM_PROXY_BASE_URL`
- `LITELLM_MASTER_KEY`
- `QDRANT_URL` (optional, defaults to localhost)
- `NEO4J_URI`, `NEO4J_USERNAME`, `NEO4J_PASSWORD`
- `REDIS_URL`

If you use external extractors:
- `MISTRAL_AI_OCR` / `MISTRAL_API_KEY`
- `LLAMAINDEX_PARSER` / `LLAMA_CLOUD_API_KEY`


## Run Order
### 1) Start infra
- Qdrant
- Neo4j
- Redis
- Ollama
- Optional Langfuse:
  ```bash
  docker compose -f langfuse-local/docker-compose.yml up -d
  ```

### 2) Start LiteLLM proxy
```bash
python litellm_server.py
```
Runs on `http://0.0.0.0:4000`.

### 3) Start FastAPI
```bash
python main.py
```
Runs on `http://127.0.0.1:8000`.

Swagger docs:
- `http://127.0.0.1:8000/docs`

### 4) Start Streamlit app
```bash
streamlit run streamlit_app.py --server.port 8502
```
UI:
- `http://localhost:8502`

## API Reference
Base API URL: `http://127.0.0.1:8000`

### Router Prefixes
- Ingestion/data routes: `/Data_Store`
- Retrieval routes: `/Querying/retrieval`

---

### Ingestion Endpoints
#### `POST /Data_Store/Upload_PDF`
Ingest PDF chunks into Qdrant vector collection.

Query params:
- `batch_size` (default `4`)
- `collection_name` (default `"base"`)

Form-data:
- `file` (supports multiple files)

Example:
```bash
curl -X POST "http://127.0.0.1:8000/Data_Store/Upload_PDF?batch_size=4&collection_name=base" \
  -F "file=@/absolute/path/file1.pdf" \
  -F "file=@/absolute/path/file2.pdf"
```

---

#### `POST /Data_Store/Graph/Ingest_PDF`
Extract + transform PDF chunks, then upsert graph episodes/facts to Graphiti/Neo4j.

Query params:
- `batch_size` (default `4`)
- `group_id` (default `"base"`)

Form-data:
- `file` (supports multiple files)

Example:
```bash
curl -X POST "http://127.0.0.1:8000/Data_Store/Graph/Ingest_PDF?batch_size=4&group_id=base" \
  -F "file=@/absolute/path/file1.pdf"
```

---

#### `POST /Data_Store/Graph/Init`
Initialize Graphiti indices/constraints.

```bash
curl -X POST "http://127.0.0.1:8000/Data_Store/Graph/Init"
```

---

#### `DELETE /Data_Store/Delete_Collection`
Delete full Qdrant collection.

Query params:
- `collection_name`

```bash
curl -X DELETE "http://127.0.0.1:8000/Data_Store/Delete_Collection?collection_name=base"
```

---

#### `DELETE /Data_Store/Delete_Source`
Delete all points for a source filename inside a collection.

Query params:
- `collection_name`
- `source_name`

```bash
curl -X DELETE "http://127.0.0.1:8000/Data_Store/Delete_Source?collection_name=base&source_name=example.pdf"
```

---

#### `GET /Data_Store/preview/collection`
Preview stored chunks in a collection.

Query params:
- `collection_name`
- `limit` (default `20`)

```bash
curl "http://127.0.0.1:8000/Data_Store/preview/collection?collection_name=base&limit=20"
```

---

#### `GET /Data_Store/preview/Source`
Preview stored chunks for one source.

Query params:
- `collection_name`
- `source_name`
- `limit` (default `20`)

```bash
curl "http://127.0.0.1:8000/Data_Store/preview/Source?collection_name=base&source_name=example.pdf&limit=20"
```

---

#### `DELETE /Data_Store/Graph/Delete_Group`
Delete graph data by `group_id`.

```bash
curl -X DELETE "http://127.0.0.1:8000/Data_Store/Graph/Delete_Group?group_id=base"
```

### Retrieval Endpoints
#### `POST /Querying/retrieval/Base_retriever`
Vector search only (embed query + Qdrant top-k).

Query params:
- `query`
- `top_k` (default `10`)
- `collection_name` (default `"base"`)

```bash
curl -X POST "http://127.0.0.1:8000/Querying/retrieval/Base_retriever?query=What%20is%20RAG%3F&top_k=10&collection_name=base"
```

---

#### `POST /Querying/retrieval/Ranked_Chunks`
Vector retrieval + HF reranker.

Query params:
- `query`
- `collection_name` (default `"base"`)
- `top_k` (default `10`)
- `top_rank` (default `3`)

```bash
curl -X POST "http://127.0.0.1:8000/Querying/retrieval/Ranked_Chunks?query=What%20is%20RAG%3F&collection_name=base&top_k=10&top_rank=3"
```

---

#### `POST /Querying/retrieval/Graph/Search`
Graph search only (Graphiti over `group_id`/graph name).

Query params:
- `query`
- `graph_name` (default `"base"`)
- `top_k` (default `10`)

```bash
curl -X POST "http://127.0.0.1:8000/Querying/retrieval/Graph/Search?query=Who%20is%20Alice%3F&graph_name=base&top_k=10"
```

## Streamlit Chat App
`streamlit_app.py` creates a chat UI with:

- `st.session_state.messages` for UI chat history
- `ChatGraphApp()` instance for orchestration
- `st.session_state.graph_messages` for LangGraph state messages

Flow per user message:
1. User input is appended to UI history.
2. `ChatGraphApp.invoke({"question": user_input, "messages": graph_messages})`
3. Graph returns `answer` and updated `messages`.
4. Assistant response is rendered and appended.

## Ingestion Flow (Internal)
For each uploaded file:
1. Temporary extraction cache is stored at:
   - `<tempdir>/Data/extracted_data/<file_name>/<file_name>.jsonl`
2. PDF is sliced and extracted (`Loading_document.Exctract_Data`).
3. Chunk payloads are normalized (`to_clean_chunks`).
4. Vector path:
   - Embed chunks (`Embedding_Chunks`)
   - Upsert points (`Qdrant_Store`)
5. Graph path:
   - Build graph payload (`graph_ingestion_upsert_payload`)
   - Upsert episodes (`Neo4j_Store.upsert_graph_records`)
6. State flags are updated in first JSONL line:
   - `ingest_pdf`
   - `ingest_graph`

## Core Module Map
### API Layer
- `app.py`: FastAPI app creation + router registration
- `main.py`: Uvicorn launcher
- `src/API/Ingestion.py`: PDF/vector/graph ingestion and deletion/preview APIs
- `src/API/retrieval.py`: retrieval APIs

### Retrieval and Storage
- `src/routes/retriever_router.py`: retrieval service class (Qdrant + reranker + Graphiti search)
- `src/Data_store/qdrant_db.py`: collection/point CRUD, preview, search
- `src/Data_store/neo4j.py`: Graphiti init/upsert/search/delete

### Extraction and Processing
- `src/pipelines/doc_processor.py`: PDF slicing, chunk cleaning, graph payload prep
- `src/fallback/extraction_model.py`: fallback order across extractors
- `src/models/Extraction_models/docling.py`: Docling extractor
- `src/models/Extraction_models/pypdf.py`: PyPDF extractor fallback
- `src/models/Extraction_models/mistral_ocr.py`: Mistral OCR extractor fallback
- `src/models/Extraction_models/llama_index.py`: LlamaParse extractor fallback

### Embedding and Reranking
- `src/models/Embedding_models/embedding_chunks.py`: embedding wrapper + Graphiti embed interface
- `src/models/Reranking_models/hf_reranker.py`: HuggingFace cross-encoder reranker

### Orchestration and Prompting
- `src/graph/graph_app.py`: LangGraph graph assembly + transitions
- `src/graph/node.py`: graph node implementations (route/retrieve/grade/generate)
- `src/graph/state.py`: graph typed state + structured output schemas
- `src/graph/tools.py`: tool registry (currently placeholder tool)
- `src/prompt_engineering/chainer.py`: runnable chains for memory/retrieval/answering
- `src/prompt_engineering/templates.py`: loads templates from YAML
- `config/prompt_templates.yaml`: prompts for route/grade/answer/memory

### Memory
- `src/memory/short_term.py`: window + summary memory
- `src/memory/long_term.py`: Chroma vector memory
- `src/memory/save_load_history.py`: unified save/load memory process

### LLM Proxy and Model Config
- `litellm_server.py`: starts LiteLLM proxy with `config/litellm_proxy.yaml`
- `config/litellm_proxy.yaml`: load balancing/fallback/cache/callback settings
- `config/model_config.yaml`: standalone model config schema target for `src/llm/model.py`

### UI
- `streamlit_app.py`: Streamlit chat frontend

### Test Utilities
- `src/test/function/*.py`: small runners for each chain/memory/retrieval function


## Known Notes
- Tool execution nodes are wired, but `src/graph/tools.py` currently has a placeholder tool (`search_tool`).
- `src/skills/*` and `src/vision_audio/*` are placeholders (empty modules).
- If your branch removed `src/configuration/app_config.py` or `config/app_config.yaml`, restore/create them before running ingestion.
