"""RAG retriever returning structured passages with exact page & section citations."""

from __future__ import annotations

from typing import Any

from langchain_chroma import Chroma

from src.config import Settings, get_embeddings, get_settings
from src.models import RetrievedPassage
from src.rag.indexer import COLLECTION_NAME, ensure_indexed


class CampusPolicyRetriever:
    """Retrieves relevant policy chunks from ChromaDB with relevance scoring and citations."""

    def __init__(
        self,
        settings: Settings | None = None,
        embeddings: Any | None = None,
    ) -> None:
        self.settings = settings or get_settings()
        self.embeddings = embeddings or get_embeddings(self.settings)
        ensure_indexed(settings=self.settings, embeddings=self.embeddings)
        persist_dir = self.settings.resolve_path(self.settings.chroma_persist_dir)
        self.vectorstore = Chroma(
            collection_name=COLLECTION_NAME,
            embedding_function=self.embeddings,
            persist_directory=str(persist_dir),
        )

    def retrieve(
        self,
        queries: list[str],
        top_k: int | None = None,
        min_relevance: float | None = None,
    ) -> list[RetrievedPassage]:
        """Search across one or more queries, deduplicate by chunk_id, and return top_k."""
        k = top_k or self.settings.rag_top_k
        threshold = self.settings.rag_min_relevance if min_relevance is None else min_relevance

        best_by_chunk: dict[str, RetrievedPassage] = {}
        for query in queries:
            q = query.strip()
            if not q:
                continue
            # Chroma returns squared L2 distance (for unit-norm vectors: d^2 = 2*(1 - cos_sim) in [0, 4]).
            # Convert cleanly to bounded cosine relevance in [0.0, 1.0] without LangChain score warnings.
            results = self.vectorstore.similarity_search_with_score(q, k=k)
            for doc, distance in results:
                normalized_score = max(0.0, min(1.0, 1.0 - (float(distance) / 2.0)))
                meta = doc.metadata or {}
                chunk_id = str(meta.get("chunk_id", ""))
                passage = RetrievedPassage(
                    chunk_id=chunk_id,
                    source_file=str(meta.get("source_file", "unknown.pdf")),
                    doc_id=str(meta.get("doc_id", "UNKNOWN")),
                    doc_title=str(meta.get("doc_title", "Campus Policy Document")),
                    effective_date=str(meta.get("effective_date", "Unknown")),
                    page=int(meta.get("page", 1)),
                    section=str(meta.get("section", "General")),
                    text=doc.page_content,
                    relevance_score=round(normalized_score, 4),
                )
                prev = best_by_chunk.get(chunk_id)
                if prev is None or passage.relevance_score > prev.relevance_score:
                    best_by_chunk[chunk_id] = passage

        ranked = sorted(
            best_by_chunk.values(),
            key=lambda p: p.relevance_score,
            reverse=True,
        )
        filtered = [p for p in ranked if p.relevance_score >= threshold]
        return filtered[:k]
