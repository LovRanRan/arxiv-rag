"""Streamlit UI for the ArXiv RAG system.

Usage:
    streamlit run src/api/streamlit_app.py
"""

import sys
from pathlib import Path

# Add project root to path
PROJECT_ROOT = Path(__file__).parent.parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

import streamlit as st

from src.generation.rag_pipeline import RAGPipeline

st.set_page_config(
    page_title="ArXiv RAG",
    page_icon="📚",
    layout="wide",
)

st.title("📚 ArXiv Research Assistant")
st.markdown("Ask questions about AI research papers. Powered by hybrid retrieval + reranking.")

# Session state init — must happen before the text_input reads from it
if "query_text" not in st.session_state:
    st.session_state.query_text = ""


def _set_query(q: str) -> None:
    """Callback used by example-question buttons to populate the text input."""
    st.session_state.query_text = q


@st.cache_resource
def load_pipeline():
    """Load the RAG pipeline (cached across reruns)."""
    return RAGPipeline.from_saved()


# Sidebar settings
with st.sidebar:
    st.header("Settings")
    mode = st.selectbox("Retrieval Mode", ["hybrid", "dense_only", "sparse_only"], index=0)
    top_k = st.slider("Number of Sources", min_value=1, max_value=10, value=5)
    st.markdown("---")
    st.markdown("**Pipeline Info**")
    pipeline = load_pipeline()
    st.write(f"Vector store: {pipeline.retriever.dense_store.size} chunks")
    st.write(f"LLM: {pipeline.generator.model}")

# Main query interface — bound to st.session_state.query_text via key
query = st.text_input(
    "🔍 Ask a question",
    placeholder="e.g., What is the difference between RAG-Sequence and RAG-Token?",
    key="query_text",
)

if query:
    with st.spinner("Searching papers and generating answer..."):
        result = pipeline.query(question=query, rerank_top_k=top_k, mode=mode)

    # Display answer
    st.markdown("### Answer")
    st.markdown(result["answer"])

    # Display sources
    st.markdown("### Sources")
    for source in result["sources"]:
        with st.expander(f"[{source['id']}] {source['paper_title'][:70]}..."):
            st.write(f"**Section:** {source['section']}")
            st.write(f"**Pages:** {source['pages']}")
            st.write(f"**Relevance Score:** {source['rerank_score']:.4f}")

    # Token usage
    with st.sidebar:
        st.markdown("---")
        st.markdown("**Last Query Stats**")
        if result["usage"]:
            st.write(f"Tokens used: {result['usage'].get('total_tokens', 'N/A')}")
        st.write(f"Sources retrieved: {result['retrieval_count']}")
        st.write(f"After reranking: {result['reranked_count']}")

# Example queries
st.markdown("---")
st.markdown("### Example Questions")
st.caption("Click any example to populate the box above — it will run automatically.")
examples = [
    "What is Retrieval-Augmented Generation (RAG)?",
    "How does the ReAct framework interleave reasoning and acting?",
    "What is sliding window attention in Mistral 7B?",
    "What are the differences between Naive RAG, Advanced RAG, and Modular RAG?",
    "How does Reciprocal Rank Fusion combine dense and sparse retrieval?",
]
for i, ex in enumerate(examples):
    st.button(ex, key=f"ex_{i}", on_click=_set_query, args=(ex,))
