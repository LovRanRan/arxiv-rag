"""Chunk-size ablation study for the ArXiv RAG system.

For each candidate chunk size (default 256 / 512 / 1024):
  1. Re-parse the raw PDFs once.
  2. Re-chunk with the target size (and proportional overlap).
  3. Embed chunks and build an in-memory FAISS index (does NOT
     touch the default on-disk index at data/processed/faiss_index).
  4. Run the evaluation harness on a slice of the dataset.
  5. Record aggregate metrics into ``data/processed/chunk_ablation.json``.

Running all three sizes with 50 queries takes ~30 minutes and costs a
few dollars of API credit. For a quick signal, pass ``--limit 10``.

Usage::

    python scripts/run_chunk_ablation.py                  # 256 / 512 / 1024, all queries
    python scripts/run_chunk_ablation.py --limit 10       # 10-query smoke test
    python scripts/run_chunk_ablation.py --sizes 256 512
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

PROJECT_ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from configs.settings import PROCESSED_DATA_DIR, RAW_DATA_DIR, settings  # noqa: E402
from src.evaluation.eval_harness import EvalHarness, load_eval_dataset  # noqa: E402
from src.generation.generator import RAGGenerator  # noqa: E402
from src.generation.rag_pipeline import RAGPipeline  # noqa: E402
from src.ingestion.chunker import RecursiveTokenChunker  # noqa: E402
from src.ingestion.pdf_parser import PDFParser  # noqa: E402
from src.retrieval.bm25_retriever import BM25Retriever  # noqa: E402
from src.retrieval.embedder import EmbeddingPipeline  # noqa: E402
from src.retrieval.hybrid_retriever import HybridRetriever  # noqa: E402
from src.retrieval.reranker import CohereReranker  # noqa: E402
from src.retrieval.vector_store import FAISSVectorStore  # noqa: E402


def _parse_all_papers() -> list:
    """Parse every PDF in data/raw exactly once.

    Returns the list of ParsedPaper objects so callers can re-chunk
    them with different settings without re-reading PDFs from disk.
    """
    parser = PDFParser()
    papers = []
    for pdf_path in sorted(RAW_DATA_DIR.glob("*.pdf")):
        papers.append(parser.parse(pdf_path))
    print(f"[ablation] parsed {len(papers)} papers from {RAW_DATA_DIR}")
    return papers


def _build_store_for_size(papers: list, chunk_size: int, overlap: int) -> tuple[FAISSVectorStore, int]:
    """Re-chunk pre-parsed papers, embed, and build an in-memory FAISS store.

    Does NOT save anything to disk, so the default production index
    remains untouched.
    """
    chunker = RecursiveTokenChunker(chunk_size=chunk_size, overlap=overlap)
    all_chunks = []
    for paper in papers:
        all_chunks.extend(chunker.chunk_paper(paper))
    print(f"[ablation] chunk_size={chunk_size} overlap={overlap} -> {len(all_chunks)} chunks")

    embedder = EmbeddingPipeline()
    texts = [c.text for c in all_chunks]
    vectors = embedder.embed_texts(texts)

    store = FAISSVectorStore()
    store.add(all_chunks, vectors)
    return store, len(all_chunks)


def _build_pipeline_from_store(store: FAISSVectorStore) -> RAGPipeline:
    sparse_retriever = BM25Retriever()
    sparse_retriever.build_index(store.chunks)
    embedder = EmbeddingPipeline()
    retriever = HybridRetriever(
        dense_store=store,
        sparse_retriever=sparse_retriever,
        embedder=embedder,
    )
    return RAGPipeline(
        retriever=retriever,
        reranker=CohereReranker(),
        generator=RAGGenerator(),
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--sizes",
        type=int,
        nargs="+",
        default=[256, 512, 1024],
        help="Chunk sizes to test",
    )
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument(
        "--out",
        type=str,
        default=str(PROCESSED_DATA_DIR / "chunk_ablation.json"),
    )
    args = parser.parse_args()

    papers = _parse_all_papers()

    dataset = load_eval_dataset()
    if args.limit:
        dataset = dataset[: args.limit]

    runs = []
    for size in args.sizes:
        # Scale overlap with chunk size so each config keeps ~12.5% context bleed
        overlap = max(32, size // 8)
        t0 = time.time()
        store, n_chunks = _build_store_for_size(papers, chunk_size=size, overlap=overlap)

        pipeline = _build_pipeline_from_store(store)
        harness = EvalHarness(pipeline)
        result = harness.run_eval(dataset=dataset)
        total_time = time.time() - t0

        agg = result["aggregate"]
        runs.append({
            "chunk_size": size,
            "overlap": overlap,
            "num_chunks": n_chunks,
            "num_queries": result["num_queries"],
            "retrieval_hit": agg["retrieval_hit"]["mean"],
            "faithfulness": agg["faithfulness"]["mean"],
            "answer_relevance": agg["answer_relevance"]["mean"],
            "answer_correctness": agg["answer_correctness"]["mean"],
            "latency_mean_s": agg["latency"]["mean_s"],
            "total_tokens": agg["total_generation_tokens"],
            "wall_time_s": round(total_time, 1),
        })
        print(
            f"[ablation] chunk_size={size}  "
            f"chunks={n_chunks}  "
            f"hit={agg['retrieval_hit']['mean']:.3f}  "
            f"faith={agg['faithfulness']['mean']:.3f}  "
            f"rel={agg['answer_relevance']['mean']:.3f}  "
            f"corr={agg['answer_correctness']['mean']:.3f}"
        )

        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(
            json.dumps(
                {"runs": runs, "dataset_size": len(dataset)},
                indent=2,
                ensure_ascii=False,
            )
        )

    print("\n=== Chunk Ablation Summary ===")
    print(
        f"{'size':>6}  {'chunks':>7}  {'hit':>6}  {'faith':>6}  "
        f"{'rel':>6}  {'corr':>6}  {'latency':>8}"
    )
    for r in runs:
        print(
            f"{r['chunk_size']:>6}  {r['num_chunks']:>7}  "
            f"{r['retrieval_hit']:>6.3f}  {r['faithfulness']:>6.3f}  "
            f"{r['answer_relevance']:>6.3f}  {r['answer_correctness']:>6.3f}  "
            f"{r['latency_mean_s']:>7.2f}s"
        )


if __name__ == "__main__":
    main()
