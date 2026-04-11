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

# Main query interface
query = st.text_input(
    "🔍 Ask a question",
    placeholder="e.g., What is the difference between RAG-Sequence and RAG-Token?",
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
examples = [
    "What is Retrieval-Augmented Generation (RAG)?",
    "How does Self-RAG use critic tokens?",
    "What is the ReAct framework?",
    "How does Adaptive-RAG classify query complexity?",
    "What are the differences between Naive RAG and Advanced RAG?",
]
for ex in examples:
    if st.button(ex, key=ex):
        st.rerun()
