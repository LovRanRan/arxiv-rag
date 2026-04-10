"""Centralized configuration for the ArXiv RAG system."""

from pathlib import Path

from pydantic_settings import BaseSettings


# Project root directory
PROJECT_ROOT = Path(__file__).parent.parent
DATA_DIR = PROJECT_ROOT / "data"
RAW_DATA_DIR = DATA_DIR / "raw"
PROCESSED_DATA_DIR = DATA_DIR / "processed"


class Settings(BaseSettings):
    """Application settings loaded from environment variables."""

    # OpenAI
    openai_api_key: str = ""
    embedding_model: str = "text-embedding-3-large"
    embedding_dimensions: int = 1536  # can reduce to 256/512 for cost savings
    llm_model: str = "gpt-4o-mini"
    llm_temperature: float = 0.1

    # Chunking
    chunk_size: int = 512  # tokens
    chunk_overlap: int = 64  # tokens
    min_chunk_size: int = 50  # tokens — discard chunks smaller than this

    # Vector Store
    vector_store_provider: str = "faiss"  # "faiss" or "pinecone"
    faiss_index_path: str = str(PROCESSED_DATA_DIR / "faiss_index")
    pinecone_api_key: str = ""
    pinecone_index_name: str = "arxiv-rag"
    pinecone_environment: str = "us-east-1"

    # Retrieval
    top_k_retrieval: int = 20  # initial retrieval count
    top_k_rerank: int = 5  # after reranking
    hybrid_alpha: float = 0.5  # weight for dense vs sparse (1.0 = pure dense)

    # Reranking
    cohere_api_key: str = ""
    rerank_model: str = "rerank-english-v3.0"

    # API
    api_host: str = "0.0.0.0"
    api_port: int = 8000

    model_config = {
        "env_file": str(PROJECT_ROOT / ".env"),
        "env_file_encoding": "utf-8",
        "extra": "ignore",
    }


settings = Settings()
