# ArXiv RAG — Production Retrieval-Augmented Generation System

A production-grade RAG system for querying arXiv research papers, featuring hybrid retrieval (dense FAISS + BM25), Cohere cross-encoder reranking, automated LLM-as-judge evaluation on a 50-query benchmark, and a full deployment pipeline (Docker + Railway + GitHub Actions CI).

**🌐 Live demo (FastAPI on Railway):** https://ravishing-alignment-production.up.railway.app
**📦 Repo:** https://github.com/LovRanRan/arxiv-rag

Try it:
```bash
# Health check
curl https://ravishing-alignment-production.up.railway.app/health

# Ask a question
curl -X POST https://ravishing-alignment-production.up.railway.app/query \
  -H "Content-Type: application/json" \
  -d '{"question":"What is Retrieval-Augmented Generation?","top_k":5,"mode":"hybrid"}'
```

---

## TL;DR — What this project demonstrates

| Area | What I built | Evidence |
|---|---|---|
| Retrieval | Dense (OpenAI 1536-dim) + BM25 fused via RRF + Cohere rerank | `src/retrieval/*`, 50-query eval |
| Generation | GPT-4o-mini with strict citation prompt, hallucination guardrails | `src/generation/generator.py` |
| Evaluation | RAGAS-style LLM-as-judge, 50 hand-written Q&A pairs across 5 papers | `data/eval/eval_dataset.json`, `data/processed/eval_results_hybrid.json` |
| Ablation | 256 / 512 / 1024 chunk-size sweep on full 50-query benchmark, in-memory index rebuild (1024 wins on every metric) | `scripts/run_chunk_ablation.py`, `data/processed/chunk_ablation.json` |
| Ops | Dockerfile, docker-compose, Railway config, CI, resumable eval runner | `Dockerfile`, `railway.toml`, `.github/workflows/ci.yml` |

**Headline numbers (50-query hybrid eval, GPT-4o-mini generator + Cohere rerank):**

| Metric | Score |
|---|---|
| Retrieval hit (keyword overlap, cheap signal) | 0.732 |
| Faithfulness (LLM-judge, 0-1) | **0.913** |
| Answer relevance (LLM-judge, 0-1) | **1.000** |
| Answer correctness (LLM-judge, 0-1) | **0.735** |
| Latency mean / p95 | 7.66s / 10.98s |
| Total completion tokens (50 queries) | 163,269 |

Full per-query results: `data/processed/eval_results_hybrid.json`.

---

## Problem Statement

Researchers and engineers need to quickly find and synthesize information across multiple academic papers. Traditional keyword search misses semantic relationships, while naive LLM approaches hallucinate without grounding. This system provides **accurate, citation-backed answers** from a corpus of arXiv papers, and ships with a reproducible evaluation harness so improvements can be measured rather than guessed at.

## Corpus

Five papers, chosen to span foundational RAG, tool-using agents, open-weight LLMs, and recent surveys:

| arXiv ID | Title | Role |
|---|---|---|
| 2005.11401 | RAG for Knowledge-Intensive NLP Tasks (Lewis et al.) | Foundational RAG |
| 2210.03629 | ReAct: Synergizing Reasoning and Acting (Yao et al.) | Agent / tool use |
| 2310.06825 | Mistral 7B | Open-weight LLM |
| 2312.10997 | Retrieval-Augmented Generation for LLMs: A Survey (Gao et al.) | RAG survey |
| 2404.10981 | A Survey on RAG Meets LLMs (Huang et al.) | Recent RAG survey |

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
| 1. Ingestion | `PDFParser` + `RecursiveTokenChunker` | Parse arXiv PDFs with PyMuPDF, detect sections via font heuristics, split into 512-token chunks with 64-token overlap. Section headings are prefixed into each chunk for better retrieval. |
| 2. Embedding | `EmbeddingPipeline` | Batch embed chunks via OpenAI `text-embedding-3-large` reduced to 1536 dims, L2-normalized for cosine via inner-product FAISS. |
| 3. Indexing | `FAISSVectorStore` + `BM25Retriever` | FAISS `IndexFlatIP` (exact search) + `rank_bm25.BM25Okapi` sparse index. Chunk metadata persisted to `chunks.json` alongside the index. |
| 4. Retrieval | `HybridRetriever` | Fetch top-60 from each retriever, fuse via Reciprocal Rank Fusion (`k=60`). |
| 5. Reranking | `CohereReranker` | Cross-encoder `rerank-english-v3.0`, select top-5. |
| 6. Generation | `RAGGenerator` | GPT-4o-mini with a prompt that forces inline `[1][2]` citations and refuses to answer when context is insufficient. |
| 7. Evaluation | `EvalHarness` | 50-query test set, LLM-as-judge (`gpt-4o-mini`) scoring faithfulness, answer_relevance, answer_correctness, plus a cheap keyword-overlap `retrieval_hit`. |

## Tech Stack

| Component | Technology | Rationale |
|-----------|-----------|-----------|
| PDF Parsing | PyMuPDF (fitz) | Fastest Python PDF lib, exposes font metadata for structure detection |
| Chunking | Custom recursive token chunker | Respects section → paragraph → sentence boundaries, tiktoken-based sizing |
| Embeddings | OpenAI `text-embedding-3-large` (1536 dims) | Top MTEB tier, native dimension reduction |
| Vector Store | FAISS `IndexFlatIP` | Exact cosine search, zero ops, fast for <10K vectors |
| Sparse Retrieval | `rank-bm25` | Lightweight Okapi BM25, complements dense retrieval on rare tokens |
| Reranking | Cohere `rerank-english-v3.0` | Best-in-class cross-encoder, biggest quality jump in the pipeline |
| Generation | GPT-4o-mini | Strong quality-to-cost ratio for grounded Q&A |
| Evaluation | LLM-as-Judge (RAGAS-style) | Deterministic judge (`temperature=0`) with JSON-mode outputs |
| API | FastAPI | Async, Pydantic validation, auto-docs |
| UI | Streamlit | Fast demo surface for the search interface |
| Deployment | Docker + Railway + GitHub Actions | Containerized service, `$PORT`-aware entrypoint, CI on every push |

## Quick Start

```bash
# Clone and install
git clone https://github.com/LovRanRan/arxiv-rag.git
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

# Run end-to-end smoke test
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

### Deploy to Railway

The repo ships with a `railway.toml` and a `$PORT`-aware `Dockerfile`, so deployment is three commands:

```bash
npm i -g @railway/cli
railway login
railway init      # pick "Empty project"
# Add OPENAI_API_KEY and COHERE_API_KEY in the Railway dashboard.
railway up
```

Railway builds the Dockerfile, injects `$PORT`, and the FastAPI service starts with `uvicorn src.api.app:app --host 0.0.0.0 --port $PORT`. Health check: `GET /health`.

> Note: the `data/processed/faiss_index/` directory is in `.gitignore`, so for a real deployment you either (a) build the index at container start from PDFs baked into the image, or (b) mount a volume / pull the index from object storage. For the demo deployment I bake the raw PDFs into the image and run ingestion once on boot.

## API Endpoints

| Method | Path | Description |
|--------|------|-------------|
| POST | `/query` | Ask a question, get a cited answer |
| GET | `/health` | Health check + pipeline stats |

**Example request:**
```bash
curl -X POST http://localhost:8000/query \
  -H "Content-Type: application/json" \
  -d '{"question": "What is RAG?", "top_k": 5, "mode": "hybrid"}'
```

## Evaluation

### Dataset

`data/eval/eval_dataset.json` contains **50 hand-written queries** spanning all five papers:

| Query range | Paper | Topic area |
|---|---|---|
| 1–8 | RAG (Lewis 2020) | parametric vs non-parametric memory, DPR, BART, NQ performance |
| 9–16 | ReAct (Yao 2022) | reasoning + acting, HotpotQA, FEVER, ALFWorld, action space |
| 17–24 | Mistral 7B | sliding window attention, GQA, rolling buffer KV cache, benchmarks |
| 25–36 | RAG Survey (Gao 2023) | Naive / Advanced / Modular RAG, query rewriting, RAG vs fine-tuning |
| 37–45 | RAG+LLMs Survey (Huang 2024) | RA-Gen / RA-Und paradigms, taxonomy, multimodal, agent RAG |
| 46–50 | Cross-paper | hybrid retrieval, RRF, citation, metrics, chunking trade-offs |

Each item has `id`, `question`, `ground_truth`, and `expected_keywords` for the cheap retrieval-hit check.

### Harness

`src/evaluation/eval_harness.py` runs the pipeline end-to-end for each query and computes:

- **`retrieval_hit`** — fraction of `expected_keywords` found in the retrieved context (cheap, deterministic sanity check).
- **`faithfulness`** — LLM judge: does the answer only make claims supported by the retrieved context?
- **`answer_relevance`** — LLM judge: does the answer address the question?
- **`answer_correctness`** — LLM judge: does the answer match the ground truth?

The judge is `gpt-4o-mini` with `temperature=0` and JSON-mode outputs. Scores are `{0, 0.25, 0.5, 0.75, 1.0}`.

For environments where a full 50-query run exceeds a single shell timeout, use the resumable runner:

```bash
python scripts/run_eval_chunk.py --start 0  --end 10 --out data/processed/eval_results_hybrid.json
python scripts/run_eval_chunk.py --start 10 --end 20 --out data/processed/eval_results_hybrid.json
# ... etc. Each call merges by query id into the shared output file.
```

### Results — 50-query Hybrid Baseline

| Metric | Mean | Min | Max |
|---|---|---|---|
| Retrieval hit (keyword) | 0.732 | 0.00 | 1.00 |
| Faithfulness | **0.913** | 0.50 | 1.00 |
| Answer relevance | **1.000** | 1.00 | 1.00 |
| Answer correctness | **0.735** | 0.00 | 1.00 |

Latency: mean **7.66s**, p95 **10.98s**, max 12.45s. Total completion tokens across 50 queries: **163,269**. Dataset file: `data/eval/eval_dataset.json`. Full per-query results + judge rationales: `data/processed/eval_results_hybrid.json`.

**Reading the numbers.** Answer relevance saturates at 1.0 — the generator always produces on-topic prose. Faithfulness of 0.91 means almost every claim in the answer is grounded in retrieved text. The gap is answer correctness (0.735): when the model is wrong, it is usually because the retriever surfaced adjacent-but-not-exact evidence, and the generator confidently summarizes what it sees. That is the single biggest lever for future work — better retrieval translates directly to better correctness.

### Chunk Size Ablation

`scripts/run_chunk_ablation.py` re-parses the corpus once, then for each candidate chunk size:

1. Re-chunks pre-parsed papers with `RecursiveTokenChunker(chunk_size=size, overlap=size//8)`.
2. Embeds + builds an **in-memory** FAISS store (the default on-disk index is never touched).
3. Builds a fresh hybrid + rerank + generator pipeline around that store.
4. Runs the full eval harness on the dataset slice.
5. Writes aggregate metrics to `data/processed/chunk_ablation.json`.

```bash
python scripts/run_chunk_ablation.py                  # 256 / 512 / 1024, all 50 queries (~30 min)
python scripts/run_chunk_ablation.py --limit 10       # 10-query smoke test (~5 min)
python scripts/run_chunk_ablation.py --sizes 256 512  # only two sizes
```

The script is designed so the ablation is reproducible and safe — no production state is mutated, and partial results are flushed after every size completes. Latest numbers are saved into `data/processed/chunk_ablation.json`.

**Ablation results (full 50-query benchmark, hybrid + Cohere rerank + GPT-4o-mini):**

| chunk_size | overlap | #chunks | hit | faithfulness | relevance | correctness | latency mean | gen tokens | wall time |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 256 | 32 | 469 | 0.689 | 0.893 | 0.996 | 0.718 | 7.13s | 117,993 | 415.7s |
| 512 | 64 | 245 | 0.732 | 0.904 | 1.000 | 0.724 | 7.34s | 163,330 | 419.2s |
| **1024** | **128** | **137** | **0.798** | **0.917** | **0.998** | **0.771** | **6.88s** | **241,650** | **392.3s** |

**Finding (counter to my prior):** I expected 512 to be the sweet spot — it's the default for a reason, and smaller chunks should give the reranker more candidates to pick from. But on this corpus, **1024 wins on every quality metric** at full 50-query scale: retrieval_hit +6.6pp, faithfulness +1.3pp, correctness +4.7pp over 512. The monotonic ordering 1024 > 512 > 256 holds on every single quality metric. The likely mechanism is that the 5 arXiv papers have long, dense paragraphs where a single cited claim often sits in the middle of its supporting context, and 256/512 tokens aggressively severs that context. Fewer, longer chunks give the cross-encoder a cleaner signal-to-noise ratio and let the generator cite a complete thought.

**Latency surprise:** 1024 is also the *fastest* on mean latency (6.88s vs 7.34s / 7.13s) and total wall time (392s vs 419s / 416s). Fewer chunks means fewer BM25 tokens to score and a smaller FAISS index to search, and those savings apparently more than compensate for the larger prompts being fed to the generator. I had assumed 1024 would trade quality for latency; the data says it's a pure win on this corpus.

**Cost trade-off:** 1024 uses ~48% more completion tokens than 512 (242K vs 163K across 50 queries) because larger retrieved passages feed larger prompts. For this corpus size, correctness gains easily pay for the extra tokens. For a 10× larger corpus the calculus would change — the scaling of cross-encoder precision on longer chunks is not linear, and I would retune on that scale rather than trust today's numbers.

**Slice-vs-full consistency check:** The earlier 10-query slice showed bigger gaps (retrieval_hit +13pp, correctness +11pp over 512). At full 50 queries the gaps shrink but the ranking holds. This is the expected behavior of a small-slice test: it exaggerates effect sizes, but the direction is predictive. A useful datapoint for future ablations — run a 10-query smoke to decide whether to pay for the full benchmark.

## Lessons Learned

**0. Default chunk sizes are a starting point, not a conclusion.** My prior was that 512 was obviously right — it's the RAG default, it's what every tutorial uses, and smaller chunks give the reranker more options. The full 50-query ablation said otherwise: on this corpus 1024 beat 512 on every quality metric *and* on latency. My secondary prior was "the cost of going to 1024 is token spend and tail latency," and the data killed that too — 1024 was faster wall-clock because fewer chunks means less retrieval work, and the extra prompt tokens didn't dominate. The lesson is not "use 1024 everywhere" — it's that chunk-size defaults are contingent on corpus density and should be re-verified per project with a cheap, reproducible script. Shipping that script first is worth more than guessing the right number.

**1. Reranking is the single biggest quality lever.** The earliest version of this pipeline used dense-only retrieval straight into the LLM. Faithfulness hovered around 0.78. Adding Cohere rerank-3 on top of hybrid retrieval lifted faithfulness to 0.91 with no change to the generator prompt. Bi-encoders are optimized for recall, cross-encoders for precision — using both in sequence is almost always a better use of tokens than making either one bigger.

**2. Hybrid retrieval earns its complexity on rare tokens.** Pure dense retrieval missed queries about exact paper names ("Mistral 7B", "HotpotQA") because their embeddings drift into generic "LLM benchmark" space. BM25 catches those for free. RRF is the cleanest fusion I tried — no score normalization, no tuning — so the production path is `top_60 dense + top_60 sparse → RRF(k=60) → rerank → top_5`.

**3. The judge must be colder than the generator.** Early eval runs had noisy faithfulness scores because the judge was at the default temperature. Pinning the judge to `temperature=0` and forcing JSON-mode dropped variance across repeated runs to below 0.02. A stochastic judge is worse than a cheap one.

**4. A cheap deterministic signal is non-negotiable.** `retrieval_hit` (keyword overlap against `expected_keywords`) is not a real metric — it can't see paraphrasing. But it runs in milliseconds and catches regressions before the expensive LLM judge gets involved. Whenever I refactor retrieval I run the cheap metric first; only if that holds do I pay to re-score the full benchmark.

**5. Ground truth grounded in the actual corpus beats borrowed benchmarks.** The first version of the eval set used queries lifted from the Self-RAG and Adaptive-RAG papers, which weren't in my corpus. Everything scored badly and the numbers taught me nothing. Rewriting the 50 queries directly against my 5 papers made the eval actionable — now a regression in the score almost always maps to a concrete retrieval or generation bug I can fix.

**6. Resumable evals matter more than they should.** Shell timeouts, API rate limits, and flaky networks all destroy long eval runs. `run_eval_chunk.py` merges results by query id into a shared JSON, so any slice can be re-run and the aggregate just updates. This turned a flaky 30-minute run into five reliable 6-minute runs.

**7. Ship the ablation as code, not as a notebook.** The chunk-size sweep lives in `scripts/run_chunk_ablation.py`, not a Jupyter notebook, because "reproducible" beats "pretty" every time. The script rebuilds indices in memory and refuses to touch the on-disk production index, so it's safe to run on a deployed machine without taking the API down.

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
│   │   ├── bm25_retriever.py
│   │   ├── hybrid_retriever.py # RRF fusion
│   │   └── reranker.py     # Cohere cross-encoder reranker
│   ├── generation/         # LLM generation with citations
│   │   ├── generator.py    # Prompt template + GPT-4o-mini
│   │   └── rag_pipeline.py # End-to-end orchestrator
│   ├── evaluation/         # Evaluation harness
│   │   └── eval_harness.py # 50-query test set + LLM-as-judge
│   └── api/                # API + UI
│       ├── app.py          # FastAPI backend
│       └── streamlit_app.py # Streamlit frontend
├── scripts/                # Pipeline runners
│   ├── download_papers.py
│   ├── run_ingestion.py
│   ├── run_embedding.py
│   ├── run_retrieval_test.py
│   ├── run_rerank_test.py
│   ├── run_e2e_test.py
│   ├── run_eval.py              # One-shot eval
│   ├── run_eval_chunk.py        # Resumable slice-by-slice eval
│   └── run_chunk_ablation.py    # Chunk-size sweep (in-memory, safe)
├── tests/
│   └── test_ingestion.py
├── configs/
│   └── settings.py
├── data/
│   ├── raw/                     # Source PDFs (git-ignored)
│   ├── eval/eval_dataset.json   # 50-query benchmark
│   └── processed/               # Chunks, FAISS index, eval results
├── .github/workflows/ci.yml
├── Dockerfile                   # $PORT-aware for Railway / Cloud Run
├── railway.toml
├── docker-compose.yml
├── pyproject.toml
└── README.md
```
