HR-RAG/
├── src/
│   └── hr_rag/
│       ├── __init__.py
│       ├── config.py              # pydantic-settings: env vars, model names, Qdrant URL
│       │
│       ├── ingestion/
│       │   ├── __init__.py
│       │   ├── parser.py          # docling → structured doc (headings, tables)
│       │   ├── chunker.py         # split by section + metadata (policy, section, effective date, role)
│       │   ├── hashing.py         # content hash → skip unchanged docs
│       │   └── pipeline.py        # parse → chunk → embed → upsert
│       │
│       ├── embeddings/
│       │   ├── __init__.py
│       │   ├── base.py            # Embedder protocol (swappable interface)
│       │   ├── openai_embedder.py # text-embedding-3-small
│       │   └── bge.py             # BAAI/bge-m3 (add later)
│       │
│       ├── retrieval/
│       │   ├── __init__.py
│       │   ├── vectorstore.py     # Qdrant client, collection setup
│       │   ├── hybrid.py          # BM25 + dense, RRF fusion
│       │   ├── reranker.py        # bge-reranker / Cohere
│       │   └── filters.py         # role-based access filters
│       │
│       ├── graph/                 # LangGraph flow
│       │   ├── __init__.py
│       │   ├── state.py           # graph state (TypedDict / Pydantic)
│       │   ├── nodes.py           # rewrite, retrieve, grade, answer, fallback
│       │   └── workflow.py        # wires nodes + edges
│       │
│       ├── llm/
│       │   ├── __init__.py
│       │   ├── client.py          # LiteLLM wrapper
│       │   ├── prompts.py         # system + grading + rewrite prompts
│       │   └── schemas.py         # Pydantic: Answer, Citation
│       │
│       ├── guardrails/
│       │   ├── __init__.py
│       │   ├── pii.py             # Presidio
│       │   └── injection.py       # prompt-injection check
│       │
│       ├── cache/
│       │   ├── __init__.py
│       │   ├── semantic_cache.py  # Redis semantic cache
│       │   └── history.py         # chat history
│       │
│       ├── observability/
│       │   ├── __init__.py
│       │   └── tracing.py         # Langfuse setup
│       │
│       └── api/
│           ├── __init__.py
│           ├── main.py            # FastAPI app factory
│           ├── deps.py            # dependency injection (user role, clients)
│           └── routes/
│               ├── __init__.py
│               ├── chat.py        # POST /chat (SSE streaming)
│               ├── ingest.py      # POST /ingest
│               └── health.py      # GET /health
│
├── ui/                            # Next.js chat UI (app/page.tsx, proxy in app/api/chat/route.ts)
│
├── eval/
│   ├── dataset/
│   │   └── golden.jsonl           # 50–100 labelled Q&A pairs
│   ├── run_eval.py                # RAGAS runner → metrics JSON
│   └── results/                   # before/after reranker numbers (gitignored except summaries)
│
├── tests/
│   ├── conftest.py
│   ├── unit/
│   │   ├── test_chunker.py
│   │   ├── test_hashing.py
│   │   └── test_filters.py
│   └── integration/
│       ├── test_retrieval.py
│       └── test_api.py
│
├── scripts/
│   ├── ingest.py                  # CLI: uv run scripts/ingest.py data/
│   └── create_collection.py
│
├── data/
│   ├── raw/                       # ⚠️ real HR docs: GITIGNORED
│   └── synthetic/                 # public/synthetic policies for the public repo
│
├── docs/
│   └── architecture.png
│
├── .github/
│   └── workflows/
│       ├── ci.yml                 # ruff, mypy, pytest
│       └── eval.yml               # RAGAS gate on PRs
│
├── docker-compose.yml             # qdrant + self-hosted Langfuse (web, worker, postgres, clickhouse, redis, minio)
├── Dockerfile
├── .env.example
├── .gitignore
├── pyproject.toml
└── README.md