"""FastAPI backend for the ArXiv RAG system.

Endpoints:
    POST /query    — Ask a question, get a cited answer
    GET  /health   — Health check
    POST /ingest   — Trigger re-ingestion (placeholder)
"""

from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException
from loguru import logger
from pydantic import BaseModel, Field

from src.generation.rag_pipeline import RAGPipeline

# Global pipeline instance
_pipeline: RAGPipeline | None = None


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Load pipeline on startup."""
    global _pipeline
    logger.info("Loading RAG pipeline...")
    _pipeline = RAGPipeline.from_saved()
    logger.info("Pipeline ready.")
    yield
    logger.info("Shutting down.")


app = FastAPI(
    title="ArXiv RAG API",
    description="Query arXiv research papers with hybrid retrieval, reranking, and cited answers.",
    version="0.1.0",
    lifespan=lifespan,
)


# ── Request / Response Models ─────────────────────────

class QueryRequest(BaseModel):
    question: str = Field(..., min_length=3, max_length=500, description="Your question about AI research")
    top_k: int = Field(5, ge=1, le=20, description="Number of source chunks to use")
    mode: str = Field("hybrid", description="Retrieval mode: hybrid, dense_only, sparse_only")


class SourceItem(BaseModel):
    id: int
    paper_title: str
    section: str
    pages: list[int]
    rerank_score: float


class QueryResponse(BaseModel):
    question: str
    answer: str
    sources: list[SourceItem]
    model: str
    usage: dict


class HealthResponse(BaseModel):
    status: str
    vector_store_size: int
    model: str


# ── Endpoints ─────────────────────────────────────────

@app.get("/")
async def root():
    """Landing page — brief project description and pointers to other endpoints."""
    return {
        "name": "arxiv-rag",
        "description": (
            "Production RAG over 5 arXiv papers. Hybrid retrieval "
            "(FAISS + BM25) → Cohere rerank → GPT-4o-mini with citations."
        ),
        "corpus": [
            "2005.11401 — RAG for Knowledge-Intensive NLP Tasks (Lewis et al.)",
            "2210.03629 — ReAct: Synergizing Reasoning and Acting (Yao et al.)",
            "2310.06825 — Mistral 7B",
            "2312.10997 — Retrieval-Augmented Generation for LLMs: A Survey (Gao et al.)",
            "2404.10981 — A Survey on RAG Meets LLMs (Huang et al.)",
        ],
        "endpoints": {
            "GET  /health": "Health check + pipeline stats",
            "POST /query":  "Ask a question, get a cited answer",
            "GET  /docs":   "Interactive Swagger UI — try queries in the browser",
            "GET  /redoc":  "ReDoc alternative API docs",
        },
        "try_it": (
            "curl -X POST "
            "https://ravishing-alignment-production.up.railway.app/query "
            "-H 'Content-Type: application/json' "
            "-d '{\"question\":\"What is RAG?\",\"top_k\":5,\"mode\":\"hybrid\"}'"
        ),
        "repo": "https://github.com/LovRanRan/arxiv-rag",
    }


@app.post("/query", response_model=QueryResponse)
async def query(request: QueryRequest):
    """Ask a question and get a cited answer from arXiv papers."""
    if _pipeline is None:
        raise HTTPException(status_code=503, detail="Pipeline not loaded")

    try:
        result = _pipeline.query(
            question=request.question,
            rerank_top_k=request.top_k,
            mode=request.mode,
        )

        sources = []
        for s in result["sources"]:
            sources.append(SourceItem(
                id=s["id"],
                paper_title=s["paper_title"],
                section=s["section"],
                pages=s.get("pages", []),
                rerank_score=s.get("rerank_score", 0.0),
            ))

        return QueryResponse(
            question=result["question"],
            answer=result["answer"],
            sources=sources,
            model=result["model"],
            usage=result["usage"],
        )
    except Exception as e:
        logger.error(f"Query failed: {e}")
        raise HTTPException(status_code=500, detail=str(e)) from e


@app.get("/health", response_model=HealthResponse)
async def health():
    """Health check endpoint."""
    if _pipeline is None:
        raise HTTPException(status_code=503, detail="Pipeline not loaded")

    return HealthResponse(
        status="healthy",
        vector_store_size=_pipeline.retriever.dense_store.size,
        model=_pipeline.generator.model,
    )
