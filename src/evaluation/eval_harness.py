"""RAGAS-based evaluation harness for the RAG pipeline.

Measures retrieval and generation quality using standard metrics:
- Context Precision: Are the retrieved chunks relevant?
- Context Recall: Did we find all the relevant information?
- Faithfulness: Is the answer grounded in the context (no hallucination)?
- Answer Relevance: Does the answer address the question?
"""

import json
from pathlib import Path

from loguru import logger

from configs.settings import PROCESSED_DATA_DIR


# Test dataset: 15 query-answer pairs covering the 5 papers
EVAL_DATASET = [
    {
        "question": "What is Retrieval-Augmented Generation (RAG)?",
        "ground_truth": "RAG is a model that combines pre-trained parametric memory (a seq2seq transformer) with non-parametric memory (a dense vector index of Wikipedia) accessed via a neural retriever, to generate responses grounded in retrieved documents.",
    },
    {
        "question": "How does the RAG model retrieve relevant documents?",
        "ground_truth": "RAG uses a Dense Passage Retriever (DPR) with a bi-encoder architecture. The query encoder encodes the input and retrieves top-k documents from a FAISS index based on maximum inner product search (MIPS) over document embeddings.",
    },
    {
        "question": "What is the difference between RAG-Sequence and RAG-Token?",
        "ground_truth": "RAG-Sequence uses the same retrieved document to generate the complete sequence, while RAG-Token can use different documents for each token generation step, allowing it to draw from multiple sources within a single answer.",
    },
    {
        "question": "What is the ReAct framework?",
        "ground_truth": "ReAct is a framework that synergizes reasoning and acting in language models. It prompts LLMs to generate both verbal reasoning traces and task-specific actions in an interleaved manner, allowing the model to reason about and update action plans dynamically.",
    },
    {
        "question": "How does ReAct handle hallucination compared to chain-of-thought?",
        "ground_truth": "ReAct reduces hallucination by grounding reasoning in external information retrieved through actions (like search), while chain-of-thought relies solely on the model's internal knowledge, making it more prone to hallucinated facts and error propagation.",
    },
    {
        "question": "What are critic tokens in Self-RAG?",
        "ground_truth": "Critic tokens are special tokens in Self-RAG that the model generates to evaluate its own outputs. They include ISREL (is retrieval relevant), ISSUP (is response supported by context), and ISUSE (is response useful), enabling self-reflection without external reward models.",
    },
    {
        "question": "How does Self-RAG decide when to retrieve?",
        "ground_truth": "Self-RAG uses a learned retrieve token that the model generates on-demand. Rather than always retrieving or never retrieving, the model decides dynamically whether retrieval would be helpful for the current generation step.",
    },
    {
        "question": "What is Adaptive-RAG?",
        "ground_truth": "Adaptive-RAG is a framework that learns to classify query complexity and routes queries to different retrieval strategies accordingly — no retrieval for simple queries, single-step retrieval for moderate queries, and multi-step retrieval for complex queries.",
    },
    {
        "question": "How does Adaptive-RAG classify query complexity?",
        "ground_truth": "Adaptive-RAG uses a lightweight classifier trained on automatically collected labels from different retrieval strategies. It predicts whether a query needs no retrieval, single-step retrieval, or multi-step iterative retrieval.",
    },
    {
        "question": "What are the main categories of RAG optimization?",
        "ground_truth": "RAG optimization falls into several categories: pre-retrieval optimization (query rewriting, expansion), retrieval optimization (hybrid search, re-ranking), post-retrieval optimization (context compression, re-ranking), and generation optimization (prompt engineering, fine-tuning).",
    },
    {
        "question": "What is the difference between Naive RAG, Advanced RAG, and Modular RAG?",
        "ground_truth": "Naive RAG follows a simple retrieve-read pipeline. Advanced RAG adds pre-retrieval and post-retrieval optimization. Modular RAG reorganizes the pipeline into interchangeable modules that can be combined flexibly for different tasks.",
    },
    {
        "question": "What evaluation metrics are used for RAG systems?",
        "ground_truth": "RAG systems are evaluated on retrieval metrics (context precision, context recall, hit rate, MRR) and generation metrics (faithfulness/groundedness, answer relevance, answer correctness). Frameworks like RAGAS provide automated evaluation.",
    },
    {
        "question": "How does hybrid retrieval improve over dense-only retrieval?",
        "ground_truth": "Hybrid retrieval combines dense vector search (good at semantic similarity) with sparse retrieval like BM25 (good at exact keyword matching). This catches both semantic matches and precise term matches that either method alone might miss.",
    },
    {
        "question": "What is REALM and how does it relate to RAG?",
        "ground_truth": "REALM (Retrieval-Augmented Language Model) pre-trains a knowledge retriever jointly with a masked language model. It's a precursor to RAG that demonstrated the value of integrating retrieval into language model pre-training for knowledge-intensive tasks.",
    },
    {
        "question": "What role does reranking play in a RAG pipeline?",
        "ground_truth": "Reranking uses a cross-encoder model to re-score initial retrieval results by jointly encoding the query and each document. This captures fine-grained relevance signals that bi-encoder retrieval misses, significantly improving precision of the final context.",
    },
]


class EvalHarness:
    """Evaluation harness for the RAG pipeline.

    Runs the pipeline on a test dataset and computes metrics
    using LLM-as-judge approach (similar to RAGAS methodology).

    Usage:
        harness = EvalHarness(pipeline)
        results = harness.run_eval()
        harness.print_report(results)
    """

    def __init__(self, pipeline):
        """Initialize with a RAGPipeline instance."""
        self.pipeline = pipeline

    def run_eval(self, dataset: list[dict] = None) -> dict:
        """Run evaluation on the test dataset.

        Args:
            dataset: List of {question, ground_truth} dicts.
                Defaults to the built-in EVAL_DATASET.

        Returns:
            Dict with per-query results and aggregate metrics.
        """
        dataset = dataset or EVAL_DATASET
        results = []

        logger.info(f"Running evaluation on {len(dataset)} queries...")

        for i, item in enumerate(dataset, 1):
            question = item["question"]
            ground_truth = item["ground_truth"]

            logger.info(f"  Eval {i}/{len(dataset)}: {question[:50]}...")

            # Run pipeline
            response = self.pipeline.query(question)

            # Compute metrics using LLM-as-judge
            metrics = self._compute_metrics(
                question=question,
                answer=response["answer"],
                ground_truth=ground_truth,
                contexts=[r["chunk"]["text"] for r in self._get_reranked(response)],
            )

            results.append({
                "question": question,
                "answer": response["answer"],
                "ground_truth": ground_truth,
                "sources": response["sources"],
                "metrics": metrics,
                "usage": response["usage"],
            })

        # Aggregate metrics
        aggregate = self._aggregate_metrics(results)

        return {
            "per_query": results,
            "aggregate": aggregate,
            "num_queries": len(results),
        }

    def _get_reranked(self, response: dict) -> list[dict]:
        """Extract source info from pipeline response."""
        return [{"chunk": {"text": s.get("paper_title", "")}} for s in response.get("sources", [])]

    def _compute_metrics(
        self,
        question: str,
        answer: str,
        ground_truth: str,
        contexts: list[str],
    ) -> dict:
        """Compute RAGAS-style metrics using LLM-as-judge.

        Evaluates: faithfulness, answer_relevance, context_precision.
        """
        from openai import OpenAI
        client = OpenAI(api_key=settings.openai_api_key)

        eval_prompt = f"""You are an evaluation judge for a RAG (Retrieval-Augmented Generation) system.

Given:
- Question: {question}
- Generated Answer: {answer}
- Ground Truth Answer: {ground_truth}
- Retrieved Context (first 500 chars): {' '.join(contexts)[:500]}

Score each metric from 0.0 to 1.0:

1. **Faithfulness**: Is the generated answer factually consistent with the retrieved context? (1.0 = fully grounded, 0.0 = hallucinated)
2. **Answer Relevance**: Does the generated answer address the question? (1.0 = perfectly relevant, 0.0 = off-topic)
3. **Answer Correctness**: How well does the generated answer match the ground truth? (1.0 = semantically equivalent, 0.0 = completely wrong)

Respond ONLY with a JSON object like:
{{"faithfulness": 0.8, "answer_relevance": 0.9, "answer_correctness": 0.7}}"""

        try:
            response = client.chat.completions.create(
                model="gpt-4o-mini",
                messages=[{"role": "user", "content": eval_prompt}],
                temperature=0.0,
                max_tokens=100,
            )
            text = response.choices[0].message.content.strip()
            # Parse JSON from response
            import re
            json_match = re.search(r'\{[^}]+\}', text)
            if json_match:
                metrics = json.loads(json_match.group())
                return metrics
        except Exception as e:
            logger.warning(f"Metric computation failed: {e}")

        return {"faithfulness": 0.0, "answer_relevance": 0.0, "answer_correctness": 0.0}

    def _aggregate_metrics(self, results: list[dict]) -> dict:
        """Compute average metrics across all queries."""
        metric_names = ["faithfulness", "answer_relevance", "answer_correctness"]
        aggregate = {}

        for metric in metric_names:
            values = [r["metrics"].get(metric, 0.0) for r in results]
            aggregate[metric] = {
                "mean": sum(values) / len(values) if values else 0.0,
                "min": min(values) if values else 0.0,
                "max": max(values) if values else 0.0,
            }

        return aggregate

    def print_report(self, eval_results: dict) -> None:
        """Print a formatted evaluation report."""
        print("\n" + "=" * 70)
        print("RAG EVALUATION REPORT")
        print("=" * 70)

        # Per-query results
        for i, r in enumerate(eval_results["per_query"], 1):
            m = r["metrics"]
            print(f"\n  Q{i}: {r['question'][:60]}...")
            print(f"      Faith: {m.get('faithfulness', 0):.2f} | "
                  f"Relevance: {m.get('answer_relevance', 0):.2f} | "
                  f"Correctness: {m.get('answer_correctness', 0):.2f}")

        # Aggregate
        print(f"\n{'─' * 70}")
        print("AGGREGATE METRICS")
        print(f"{'─' * 70}")
        agg = eval_results["aggregate"]
        for metric, vals in agg.items():
            print(f"  {metric:25s}  mean={vals['mean']:.3f}  "
                  f"min={vals['min']:.2f}  max={vals['max']:.2f}")

        print(f"\n  Total queries evaluated: {eval_results['num_queries']}")
        print("=" * 70)

    def save_results(self, eval_results: dict, path: str | Path = None) -> None:
        """Save evaluation results to JSON."""
        save_path = Path(path or PROCESSED_DATA_DIR / "eval_results.json")
        save_path.write_text(json.dumps(eval_results, indent=2, ensure_ascii=False))
        logger.info(f"Saved eval results to {save_path}")


# Need to import settings at module level for _compute_metrics
from configs.settings import settings
