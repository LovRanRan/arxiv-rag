"""RAGAS-style evaluation harness for the RAG pipeline.

Measures retrieval and generation quality using LLM-as-judge plus
a lightweight keyword-based retrieval-hit signal.

Metrics:
- retrieval_hit: does the reranked context contain the expected keywords? (0..1)
- faithfulness: is the answer grounded in the retrieved context? (0..1)
- answer_relevance: does the answer address the question? (0..1)
- answer_correctness: does the answer match the ground truth? (0..1)

Per-query latency and generation token counts are tracked for
production visibility.
"""

from __future__ import annotations

import json
import re
import time
from pathlib import Path

from loguru import logger
from openai import OpenAI

from configs.settings import PROCESSED_DATA_DIR, PROJECT_ROOT, settings


# ---------------------------------------------------------------------------
# Dataset loading
# ---------------------------------------------------------------------------

DEFAULT_DATASET_PATH = PROJECT_ROOT / "data" / "eval" / "eval_dataset.json"


def load_eval_dataset(path: str | Path | None = None) -> list[dict]:
    """Load the evaluation dataset from a JSON file.

    The file must contain a top-level ``queries`` list, where each entry has
    at least ``id``, ``question``, ``ground_truth``. Optional fields:
    ``paper``, ``expected_keywords``.
    """
    dataset_path = Path(path or DEFAULT_DATASET_PATH)
    if not dataset_path.exists():
        raise FileNotFoundError(
            f"Eval dataset not found at {dataset_path}. "
            f"Create it or pass a custom path."
        )
    data = json.loads(dataset_path.read_text())
    queries = data.get("queries", [])
    if not queries:
        raise ValueError(f"No queries found in {dataset_path}")
    logger.info(f"Loaded {len(queries)} eval queries from {dataset_path}")
    return queries


# ---------------------------------------------------------------------------
# LLM-as-judge prompt
# ---------------------------------------------------------------------------

JUDGE_SYSTEM_PROMPT = (
    "You are a strict, impartial evaluation judge for a RAG system. "
    "You will be given a question, the generated answer, the ground-truth "
    "answer, and the retrieved context. Score each metric from 0.0 to 1.0 "
    "and respond ONLY with a JSON object with keys: faithfulness, "
    "answer_relevance, answer_correctness. No extra text."
)

JUDGE_USER_TEMPLATE = """Question:
{question}

Generated Answer:
{answer}

Ground Truth Answer:
{ground_truth}

Retrieved Context (truncated):
{context}

Scoring guide:
- faithfulness: 1.0 if every factual claim in the generated answer is directly supported by the retrieved context; 0.0 if the answer invents facts not present in the context.
- answer_relevance: 1.0 if the generated answer directly addresses the question; 0.0 if it is off-topic.
- answer_correctness: 1.0 if the generated answer is semantically equivalent to the ground truth; 0.5 if partially correct; 0.0 if wrong.

Respond ONLY with JSON like:
{{"faithfulness": 0.85, "answer_relevance": 0.90, "answer_correctness": 0.75}}"""


_JSON_RE = re.compile(r"\{[^{}]*\}", re.DOTALL)


def _extract_json(text: str) -> dict | None:
    """Extract the first JSON object from a string."""
    match = _JSON_RE.search(text)
    if not match:
        return None
    try:
        return json.loads(match.group())
    except json.JSONDecodeError:
        return None


# ---------------------------------------------------------------------------
# Eval harness
# ---------------------------------------------------------------------------


class EvalHarness:
    """Evaluation harness for a RAG pipeline.

    Usage::

        harness = EvalHarness(pipeline)
        results = harness.run_eval()
        harness.print_report(results)
        harness.save_results(results)
    """

    def __init__(
        self,
        pipeline,
        judge_model: str = "gpt-4o-mini",
        max_context_chars: int = 2500,
    ):
        self.pipeline = pipeline
        self.judge_model = judge_model
        self.max_context_chars = max_context_chars
        self._judge_client = OpenAI(api_key=settings.openai_api_key)

    # ------------------------------------------------------------------
    # Main loop
    # ------------------------------------------------------------------
    def run_eval(
        self,
        dataset: list[dict] | None = None,
        limit: int | None = None,
        mode: str = "hybrid",
    ) -> dict:
        """Run evaluation on the dataset.

        Args:
            dataset: List of query dicts. Defaults to ``DEFAULT_DATASET_PATH``.
            limit: Optional cap on number of queries (for smoke tests).
            mode: Retrieval mode passed to the pipeline
                (``hybrid``, ``dense_only``, ``sparse_only``).

        Returns:
            Dict with per_query results, aggregate metrics, and run metadata.
        """
        dataset = dataset or load_eval_dataset()
        if limit is not None:
            dataset = dataset[:limit]

        results: list[dict] = []
        t_start = time.time()

        for i, item in enumerate(dataset, 1):
            question = item["question"]
            ground_truth = item["ground_truth"]
            expected_keywords = item.get("expected_keywords", [])

            logger.info(f"[{i}/{len(dataset)}] {question[:70]}")

            t0 = time.time()
            try:
                response = self.pipeline.query(question, mode=mode)
            except Exception as e:
                logger.error(f"Pipeline failed on query {i}: {e}")
                results.append({
                    "id": item.get("id", i),
                    "question": question,
                    "ground_truth": ground_truth,
                    "answer": f"[PIPELINE ERROR: {e}]",
                    "sources": [],
                    "metrics": {
                        "retrieval_hit": 0.0,
                        "faithfulness": 0.0,
                        "answer_relevance": 0.0,
                        "answer_correctness": 0.0,
                    },
                    "latency_s": round(time.time() - t0, 3),
                    "usage": {},
                })
                continue

            pipeline_latency = time.time() - t0

            reranked = response.get("reranked_results", [])
            context_texts = [r["chunk"]["text"] for r in reranked if r.get("chunk")]
            joined_context = "\n\n".join(context_texts)

            retrieval_hit = self._retrieval_hit(joined_context, expected_keywords)
            judge_metrics = self._judge(
                question=question,
                answer=response["answer"],
                ground_truth=ground_truth,
                context=joined_context,
            )

            results.append({
                "id": item.get("id", i),
                "question": question,
                "ground_truth": ground_truth,
                "answer": response["answer"],
                "sources": [
                    {
                        "paper_title": s.get("paper_title", ""),
                        "section": s.get("section", ""),
                        "pages": s.get("pages", []),
                    }
                    for s in response.get("sources", [])
                ],
                "metrics": {
                    "retrieval_hit": retrieval_hit,
                    **judge_metrics,
                },
                "latency_s": round(pipeline_latency, 3),
                "usage": response.get("usage", {}),
            })

        total_latency = time.time() - t_start
        aggregate = self._aggregate(results)

        return {
            "per_query": results,
            "aggregate": aggregate,
            "num_queries": len(results),
            "mode": mode,
            "total_latency_s": round(total_latency, 2),
            "judge_model": self.judge_model,
        }

    # ------------------------------------------------------------------
    # Metric helpers
    # ------------------------------------------------------------------
    @staticmethod
    def _retrieval_hit(context: str, expected_keywords: list[str]) -> float:
        """Fraction of expected keywords found in the retrieved context.

        Case-insensitive substring match. Returns 0.0 if there are no
        expected keywords or the context is empty.
        """
        if not expected_keywords or not context:
            return 0.0
        ctx_lower = context.lower()
        hits = sum(1 for kw in expected_keywords if kw.lower() in ctx_lower)
        return hits / len(expected_keywords)

    def _judge(
        self,
        question: str,
        answer: str,
        ground_truth: str,
        context: str,
    ) -> dict:
        """Call the judge LLM to score faithfulness / relevance / correctness."""
        prompt = JUDGE_USER_TEMPLATE.format(
            question=question,
            answer=answer,
            ground_truth=ground_truth,
            context=context[: self.max_context_chars],
        )
        try:
            resp = self._judge_client.chat.completions.create(
                model=self.judge_model,
                messages=[
                    {"role": "system", "content": JUDGE_SYSTEM_PROMPT},
                    {"role": "user", "content": prompt},
                ],
                temperature=0.0,
                max_tokens=120,
            )
            text = resp.choices[0].message.content.strip()
            parsed = _extract_json(text)
            if parsed is None:
                logger.warning(f"Judge returned non-JSON: {text[:120]}")
                return {
                    "faithfulness": 0.0,
                    "answer_relevance": 0.0,
                    "answer_correctness": 0.0,
                }
            return {
                "faithfulness": float(parsed.get("faithfulness", 0.0)),
                "answer_relevance": float(parsed.get("answer_relevance", 0.0)),
                "answer_correctness": float(parsed.get("answer_correctness", 0.0)),
            }
        except Exception as e:
            logger.warning(f"Judge call failed: {e}")
            return {
                "faithfulness": 0.0,
                "answer_relevance": 0.0,
                "answer_correctness": 0.0,
            }

    @staticmethod
    def _aggregate(results: list[dict]) -> dict:
        """Compute mean/min/max for every metric across all queries."""
        metric_names = [
            "retrieval_hit",
            "faithfulness",
            "answer_relevance",
            "answer_correctness",
        ]
        agg: dict = {}
        n = max(len(results), 1)
        for metric in metric_names:
            values = [r["metrics"].get(metric, 0.0) for r in results]
            agg[metric] = {
                "mean": round(sum(values) / n, 4),
                "min": round(min(values), 4) if values else 0.0,
                "max": round(max(values), 4) if values else 0.0,
            }
        latencies = [r.get("latency_s", 0) for r in results]
        total_tokens = sum(
            r.get("usage", {}).get("total_tokens", 0) for r in results
        )
        if latencies:
            sorted_lat = sorted(latencies)
            p95_idx = max(0, int(0.95 * (len(sorted_lat) - 1)))
            p95 = sorted_lat[p95_idx]
            mean_lat = sum(latencies) / n
            max_lat = max(latencies)
        else:
            p95 = mean_lat = max_lat = 0.0
        agg["latency"] = {
            "mean_s": round(mean_lat, 3),
            "p95_s": round(p95, 3),
            "max_s": round(max_lat, 3),
        }
        agg["total_generation_tokens"] = total_tokens
        return agg

    # ------------------------------------------------------------------
    # Reporting
    # ------------------------------------------------------------------
    def print_report(self, eval_results: dict) -> None:
        print("\n" + "=" * 78)
        print(
            f"RAG EVALUATION REPORT   "
            f"({eval_results['num_queries']} queries, mode={eval_results['mode']})"
        )
        print("=" * 78)

        for r in eval_results["per_query"]:
            m = r["metrics"]
            print(
                f"  #{r['id']:02d}  hit={m['retrieval_hit']:.2f}  "
                f"faith={m['faithfulness']:.2f}  "
                f"rel={m['answer_relevance']:.2f}  "
                f"corr={m['answer_correctness']:.2f}  "
                f"{r['question'][:48]}"
            )

        print("\n" + "-" * 78)
        print("AGGREGATE")
        print("-" * 78)
        agg = eval_results["aggregate"]
        for metric in [
            "retrieval_hit",
            "faithfulness",
            "answer_relevance",
            "answer_correctness",
        ]:
            v = agg[metric]
            print(
                f"  {metric:22s}  mean={v['mean']:.3f}  "
                f"min={v['min']:.2f}  max={v['max']:.2f}"
            )
        lat = agg["latency"]
        print(
            f"\n  latency               "
            f"mean={lat['mean_s']:.2f}s  p95={lat['p95_s']:.2f}s  max={lat['max_s']:.2f}s"
        )
        print(f"  total gen tokens     {agg['total_generation_tokens']}")
        print(f"  total run latency    {eval_results['total_latency_s']:.1f}s")
        print("=" * 78)

    def save_results(
        self, eval_results: dict, path: str | Path | None = None
    ) -> None:
        save_path = Path(path or PROCESSED_DATA_DIR / "eval_results.json")
        save_path.parent.mkdir(parents=True, exist_ok=True)
        save_path.write_text(json.dumps(eval_results, indent=2, ensure_ascii=False))
        logger.info(f"Saved eval results to {save_path}")
