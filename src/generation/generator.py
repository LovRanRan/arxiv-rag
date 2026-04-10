"""RAG Generation Layer with source citations.

Takes reranked retrieval results and generates an answer
grounded in the retrieved context, with inline citations
linking back to specific papers and sections.
"""

from openai import OpenAI
from loguru import logger

from configs.settings import settings


SYSTEM_PROMPT = """You are an expert AI research assistant. Answer the user's question based ONLY on the provided context from arXiv papers.

Rules:
1. Only use information from the provided context. If the context doesn't contain enough information, say so.
2. Cite your sources using [1], [2], etc. corresponding to the context chunks provided.
3. Be precise and technical. Use the exact terminology from the papers.
4. Structure your answer clearly. Start with a direct answer, then provide details.
5. If multiple papers discuss the same topic, synthesize their perspectives.
6. Do NOT make up information or cite sources not in the context."""

CONTEXT_TEMPLATE = """Context chunks (use [N] to cite):

{context}

---
Question: {question}

Provide a detailed, well-cited answer:"""


class RAGGenerator:
    """Generate cited answers from retrieved context.

    Combines retrieved chunks into a prompt, sends to an LLM,
    and returns the answer with structured source metadata.

    Usage:
        generator = RAGGenerator()
        response = generator.generate(query, reranked_results)
        print(response["answer"])
        for src in response["sources"]:
            print(f"  [{src['id']}] {src['paper_title']} — {src['section']}")
    """

    def __init__(
        self,
        model: str = settings.llm_model,
        temperature: float = settings.llm_temperature,
    ):
        """Initialize the generator.

        Args:
            model: OpenAI model for generation.
            temperature: Sampling temperature (low = more factual).
        """
        self.client = OpenAI(api_key=settings.openai_api_key)
        self.model = model
        self.temperature = temperature

    def generate(
        self,
        query: str,
        results: list[dict],
        max_context_chunks: int = 5,
    ) -> dict:
        """Generate a cited answer from retrieval results.

        Args:
            query: User's question.
            results: Reranked retrieval results (list of dicts with 'chunk' and 'metadata').
            max_context_chunks: Max number of context chunks to include.

        Returns:
            Dict with keys:
                - answer: Generated text with inline citations
                - sources: List of source metadata dicts
                - model: Model used
                - usage: Token usage stats
        """
        # Build context string with numbered citations
        context_parts = []
        sources = []

        for i, result in enumerate(results[:max_context_chunks], 1):
            chunk = result["chunk"]
            meta = result["metadata"]

            context_parts.append(
                f"[{i}] Paper: {meta.get('paper_title', 'Unknown')}\n"
                f"    Section: {meta.get('section_heading', 'Unknown')}\n"
                f"    Pages: {meta.get('page_numbers', [])}\n"
                f"    Content: {chunk['text']}\n"
            )

            sources.append({
                "id": i,
                "chunk_id": meta.get("chunk_id", ""),
                "paper_title": meta.get("paper_title", ""),
                "section": meta.get("section_heading", ""),
                "pages": meta.get("page_numbers", []),
                "paper_path": meta.get("paper_path", ""),
                "rerank_score": result.get("rerank_score", result.get("score", 0)),
            })

        context = "\n".join(context_parts)
        user_message = CONTEXT_TEMPLATE.format(context=context, question=query)

        # Call LLM
        try:
            response = self.client.chat.completions.create(
                model=self.model,
                messages=[
                    {"role": "system", "content": SYSTEM_PROMPT},
                    {"role": "user", "content": user_message},
                ],
                temperature=self.temperature,
                max_tokens=1024,
            )

            answer = response.choices[0].message.content
            usage = {
                "prompt_tokens": response.usage.prompt_tokens,
                "completion_tokens": response.usage.completion_tokens,
                "total_tokens": response.usage.total_tokens,
            }

            logger.info(
                f"Generated answer: {len(answer)} chars, "
                f"{usage['total_tokens']} tokens used"
            )

            return {
                "answer": answer,
                "sources": sources,
                "model": self.model,
                "usage": usage,
            }

        except Exception as e:
            logger.error(f"Generation failed: {e}")
            return {
                "answer": f"Error generating answer: {e}",
                "sources": sources,
                "model": self.model,
                "usage": {},
            }
