# ArXiv RAG — Production Retrieval-Augmented Generation System

A production-grade RAG system for querying arXiv research papers, featuring hybrid retrieval (dense + BM25), Cohere reranking, automated LLM-as-judge evaluation, and full deployment pipeline with Docker + CI/CD.

## Problem Statement

Researchers and engineers need to quickly find and synthesize information across multiple academic papers. Traditional keyword search misses semantic relationships, while naive LLM approaches hallucinate without grounding. This system provides **accurate, citation-backed answers** from a corpus of arXiv papers.

## Architecture

```mermaid
graph LR
    Q[User Query] --> E[Embed Query]
    E --> D[Dense Search<br/>FAISS]
    Q --> S[BM25 Sparse<br/>Search]
    D --> RRF[Reciprocal Rank<br/>Fusion]
    S --> RRF
    RRF --> RR[Cohere<br/>Reranker]
    RR --> G[LLM Generation<br/>GPT-4o-mini]
    G --> A[Cited Answer<br/>with Sources]

    style Q fill:#e3f2fd
    style A fill:#e8f5e9
    style RRF fill:#fff3e0
    style RR fill:#fce4ec
```

```
Query → Embed → [FAISS Dense + BM25 Sparse] → RRF Fusion → Cohere Reranker → GPT-4o-mini → Cited Answer
```

### Pipeline Detail

| Stage | Component | Description |
|-------|-----------|-------------|
| 1. Ingestion | `PDFParser` + `RecursiveTokenChunker` | Parse arXiv PDFs, detect sections via font heuristics, split into 512-token chunks with 64-token overlap |
| 2. Embedding | `EmbeddingPipeline` | Batch embed chunks via OpenAI text-embedding-3-large (1536 dims) |
| 3. Indexing | `FAISSVectorStore` + `BM25Retriever` | L2-normalized FAISS IndexFlatIP + BM25Okapi sparse index |
| 4. Retrieval | `HybridRetriever` | Fetch top-60 from each, fuse via RRF (k=60) |
| 5. Reranking | `CohereReranker` | Cross-encoder rerank-english-v3.0, select top-5 |
| 6. Generation | `RAGGenerator` | GPT-4o-mini with structured prompt, inline [1][2] citations |
| 7. Evaluation | `EvalHarness` | 15-query test set, LLM-as-judge scoring (faithfulness, relevance, correctness) |

## Tech Stack

| Component | Technology | Rationale |
|-----------|-----------|-----------|
| PDF Parsing | PyMuPDF (fitz) | Fastest Python PDF lib, preserves font metadata for structure detection |
| Chunking | Custom recursive token chunker | Respects section boundaries, configurable overlap, tiktoken-based sizing |
| Embeddings | OpenAI text-embedding-3-large | Top MTEB benchmark performance, native dimension reduction support |
| Vector Store | FAISS (IndexFlatIP) | Exact cosine similarity search, zero config, fast for <10K vectors |
| Sparse Retrieval | rank-bm25 | Lightweight BM25 for keyword matching, complements dense retrieval |
| Reranking | Cohere rerank-english-v3.0 | Best-in-class cross-encoder reranker, dramatically improves precision@5 |
| Generation | GPT-4o-mini | Good balance of quality/cost/speed for RAG generation |
| Evaluation | LLM-as-Judge (RAGAS-style) | Automated faithfulness, relevance, correctness scoring |
| API | FastAPI | Async, auto-docs, Pydantic validation |
| UI | Streamlit | Rapid prototyping for search interface |
| Deployment | Docker + GitHub Actions | Containerized services, CI for linting + tests |

## Embedding Model Selection Rationale

Evaluated three leading embedding models:

| Model | MTEB Score | Dimensions | Cost (per 1M tokens) |
|-------|-----------|------------|---------------------|
| OpenAI text-embedding-3-large | 64.6 | 3072 (reducible) | $0.13 |
| Voyage AI voyage-large-2 | 68.3 | 1536 | $0.12 |
| Cohere embed-english-v3.0 | 64.5 | 1024 | $0.10 |

**Selected: OpenAI text-embedding-3-large** — best ecosystem integration, native dimension reduction (3072 → 1536 → 256), and top-tier retrieval quality. Reduced to 1536 dims for 2x storage savings with minimal quality loss.

## Quick Start

```bash
# Clone and install
git clone https://github.com/yourusername/arxiv-rag.git
cd arxiv-rag
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"

# Configure API keys
cp .env.example .env
# Edit .env with your OPENAI_API_KEY and COHERE_API_KEY

# Download sample papers + run ingestion + embedding
python scripts/download_papers.py
python scripts/run_ingestion.py
python scripts/run_embedding.py

# Run end-to-end test
python scripts/run_e2e_test.py

# Launch API
uvicorn src.api.app:app --reload

# Launch UI (separate terminal)
streamlit run src/api/streamlit_app.py
```

### Docker

```bash
docker compose up --build
# API:       http://localhost:8000/docs
# Streamlit: http://localhost:8501
```

## API Endpoints

| Method | Path | Description |
|--------|------|-------------|
| POST | `/query` | Ask a question, get cited answer |
| GET | `/health` | Health check + pipeline stats |

**Example request:**
```bash
curl -X POST http://localhost:8000/query \
  -H "Content-Type: application/json" \
  -d '{"question": "What is RAG?", "top_k": 5, "mode": "hybrid"}'
```

## Evaluation Results

<!-- TODO: Fill after running `python scripts/run_eval.py` -->

| Metric | Score |
|--------|-------|
| Faithfulness | — |
| Answer Relevance | — |
| Answer Correctness | — |

## Lessons Learned

<!-- TODO: Document after iteration -->

## Project Structure

```
arxiv-rag/
├── src/
│   ├── ingestion/          # PDF parsing + chunking
│   │   ├── pdf_parser.py   # PyMuPDF-based structured extractor
│   │   └── chunker.py      # Recursive 512-token chunker
│   ├── retrieval/          # Dense, sparse, hybrid retrieval
│   │   ├── embedder.py     # OpenAI embedding pipeline
│   │   ├── vector_store.py # FAISS index with metadata
│   │   ├── bm25_retriever.py # BM25 sparse retrieval
│   │   ├── hybrid_retriever.py # RRF fusion
│   │   └── reranker.py     # Cohere cross-encoder reranker
│   ├── generation/         # LLM generation with citations
│   │   ├── generator.py    # Prompt template + GPT-4o-mini
│   │   └── rag_pipeline.py # End-to-end orchestrator
│   ├── evaluation/         # Evaluation harness
│   │   └── eval_harness.py # 15-query test set + LLM-as-judge
│   └── api/                # API + UI
│       ├── app.py          # FastAPI backend
│       └── streamlit_app.py # Streamlit frontend
├── scripts/                # Pipeline runners
│   ├── download_papers.py  # Download arXiv PDFs
│   ├── run_ingestion.py    # Parse + chunk
│   ├── run_embedding.py    # Embed + index
│   ├── run_retrieval_test.py # Dense vs Hybrid comparison
│   ├── run_rerank_test.py  # Reranking evaluation
│   ├── run_e2e_test.py     # End-to-end smoke test
│   └── run_eval.py         # Full RAGAS-style evaluation
├── tests/
│   └── test_ingestion.py   # Unit tests
├── configs/
│   └── settings.py         # Centralized Pydantic settings
├── data/
│   ├── raw/                # Source PDFs
│   └── processed/          # Chunks, FAISS index, eval results
├── .github/workflows/ci.yml # GitHub Actions CI
├── Dockerfile
├── docker-compose.yml
├── pyproject.toml
└── README.md
```
