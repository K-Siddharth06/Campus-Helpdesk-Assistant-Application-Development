"""RAG indexing and retrieval package."""

from src.rag.indexer import ensure_indexed, index_documents
from src.rag.retriever import CampusPolicyRetriever

__all__ = ["CampusPolicyRetriever", "ensure_indexed", "index_documents"]
