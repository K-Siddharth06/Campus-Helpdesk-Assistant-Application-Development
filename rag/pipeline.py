"""CampusRAGPipeline: Page- and section-aware indexing, kb_manifest.json tracking,
dual-gate retrieval (cosine similarity + keyword_coverage), and KB management.
"""

from __future__ import annotations

import hashlib
import json
import re
import shutil
from pathlib import Path
from typing import Any

from langchain_chroma import Chroma
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter
from pypdf import PdfReader

from config import Settings, get_embeddings, get_settings
from models import RetrievedChunk, utc_now_iso
from utils import compute_keyword_coverage


COLLECTION_NAME = "campusos_policies"
SECTION_PATTERN = re.compile(r"(?m)^(Section\s+\d+(?:\.\d+)*[^\n]*)")
VERSION_PATTERN = re.compile(r"Version:\s*([^|\n]+)", re.IGNORECASE)
PUB_DATE_PATTERN = re.compile(r"Publication Date:\s*([^|\n]+)", re.IGNORECASE)
EFF_DATE_PATTERN = re.compile(r"Effective Date:\s*([^|\n]+)", re.IGNORECASE)


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(8192), b""):
            h.update(chunk)
    return h.hexdigest()


def _extract_doc_metadata(
    first_page_text: str,
    filename: str,
    override: dict[str, Any] | None = None,
) -> dict[str, str]:
    override = override or {}
    version = override.get("version") or (
        VERSION_PATTERN.search(first_page_text).group(1).strip()
        if VERSION_PATTERN.search(first_page_text)
        else ""
    )
    pub_date = override.get("publication_date") or (
        PUB_DATE_PATTERN.search(first_page_text).group(1).strip()
        if PUB_DATE_PATTERN.search(first_page_text)
        else ""
    )
    eff_date = override.get("effective_date") or (
        EFF_DATE_PATTERN.search(first_page_text).group(1).strip()
        if EFF_DATE_PATTERN.search(first_page_text)
        else ""
    )
    return {
        "version": version or "Unknown",
        "publication_date": pub_date or "Unknown",
        "effective_date": eff_date or "Unknown",
    }


def _split_page_by_sections(page_text: str, default_section: str) -> list[tuple[str, str]]:
    matches = list(SECTION_PATTERN.finditer(page_text))
    if not matches:
        return [(default_section, page_text.strip())]

    segments: list[tuple[str, str]] = []
    leading = page_text[: matches[0].start()].strip()
    if leading and len(leading) > 40:
        segments.append((default_section, leading))

    for idx, match in enumerate(matches):
        heading = match.group(1).strip()
        start = match.start()
        end = matches[idx + 1].start() if idx + 1 < len(matches) else len(page_text)
        body = page_text[start:end].strip()
        if body:
            segments.append((heading, body))
    return segments


class CampusRAGPipeline:
    """Page- and section-aware ChromaDB RAG pipeline with KB manifest and quality gates."""

    def __init__(
        self,
        settings: Settings | None = None,
        embeddings: Any | None = None,
        auto_index: bool = True,
    ) -> None:
        self.settings = settings or get_settings()
        self.embeddings = embeddings or get_embeddings(self.settings)
        self.docs_dir = self.settings.resolve_path(self.settings.documents_dir)
        self.persist_dir = self.settings.resolve_path(self.settings.chroma_persist_dir)
        self.manifest_path = self.settings.resolve_path(self.settings.kb_manifest_path)
        self.docs_dir.mkdir(parents=True, exist_ok=True)
        self.persist_dir.mkdir(parents=True, exist_ok=True)
        self._vectorstore: Chroma | None = None
        if auto_index:
            self.ensure_indexed()

    def _get_store(self) -> Chroma:
        if self._vectorstore is None:
            self._vectorstore = Chroma(
                collection_name=COLLECTION_NAME,
                embedding_function=self.embeddings,
                persist_directory=str(self.persist_dir),
            )
        return self._vectorstore

    def load_manifest(self) -> dict[str, Any]:
        if not self.manifest_path.exists():
            return {"health_status": "EMPTY", "documents": {}, "overrides": {}, "updated_at": ""}
        try:
            return json.loads(self.manifest_path.read_text(encoding="utf-8"))
        except Exception:
            return {"health_status": "WARNING", "documents": {}, "overrides": {}, "updated_at": ""}

    def save_manifest(self, manifest: dict[str, Any]) -> None:
        self.manifest_path.parent.mkdir(parents=True, exist_ok=True)
        self.manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    def set_document_metadata_override(
        self,
        filename: str,
        version: str | None = None,
        publication_date: str | None = None,
        effective_date: str | None = None,
    ) -> None:
        manifest = self.load_manifest()
        overrides = manifest.setdefault("overrides", {})
        entry = overrides.setdefault(filename, {})
        if version:
            entry["version"] = version.strip()
        if publication_date:
            entry["publication_date"] = publication_date.strip()
        if effective_date:
            entry["effective_date"] = effective_date.strip()
        self.save_manifest(manifest)

    def extract_file_chunks(
        self,
        file_path: Path,
        override: dict[str, Any] | None = None,
    ) -> tuple[list[Document], dict[str, Any]]:
        splitter = RecursiveCharacterTextSplitter(
            chunk_size=750,
            chunk_overlap=120,
            separators=["\n\n", "\n", ". ", " "],
        )
        chunks: list[Document] = []
        suffix = file_path.suffix.lower()
        page_count = 1

        if suffix == ".pdf":
            reader = PdfReader(str(file_path))
            page_count = len(reader.pages)
            first_text = reader.pages[0].extract_text() or "" if reader.pages else ""
            meta = _extract_doc_metadata(first_text, file_path.name, override=override)
            last_section = "General"

            for page_idx, page in enumerate(reader.pages):
                page_num = page_idx + 1
                raw_text = (page.extract_text() or "").strip()
                if not raw_text:
                    continue
                for seg_idx, (section_name, seg_text) in enumerate(
                    _split_page_by_sections(raw_text, default_section=last_section)
                ):
                    last_section = section_name
                    for piece_idx, piece in enumerate(splitter.split_text(seg_text)):
                        chunk_id = f"{file_path.stem}_p{page_num}_s{seg_idx}_c{piece_idx}"
                        chunks.append(
                            Document(
                                page_content=piece,
                                metadata={
                                    "chunk_id": chunk_id,
                                    "filename": file_path.name,
                                    "version": meta["version"],
                                    "page_number": page_num,
                                    "section_heading": section_name,
                                    "publication_date": meta["publication_date"],
                                    "effective_date": meta["effective_date"],
                                },
                            )
                        )
        elif suffix in {".txt", ".md"}:
            raw_text = file_path.read_text(encoding="utf-8").strip()
            meta = _extract_doc_metadata(raw_text, file_path.name, override=override)
            if raw_text:
                for seg_idx, (section_name, seg_text) in enumerate(
                    _split_page_by_sections(raw_text, default_section="General")
                ):
                    for piece_idx, piece in enumerate(splitter.split_text(seg_text)):
                        chunk_id = f"{file_path.stem}_p1_s{seg_idx}_c{piece_idx}"
                        chunks.append(
                            Document(
                                page_content=piece,
                                metadata={
                                    "chunk_id": chunk_id,
                                    "filename": file_path.name,
                                    "version": meta["version"],
                                    "page_number": 1,
                                    "section_heading": section_name,
                                    "publication_date": meta["publication_date"],
                                    "effective_date": meta["effective_date"],
                                },
                            )
                        )
        else:
            meta = {"version": "Unknown", "publication_date": "Unknown", "effective_date": "Unknown"}

        warnings: list[str] = []
        if meta["version"] == "Unknown" or meta["effective_date"] == "Unknown":
            warnings.append("Missing Version or Effective Date metadata")
        if "2025" in file_path.name or (meta["effective_date"].startswith("2025")):
            warnings.append("Historical/2025 policy version — check for 2026 overrides")
        if not chunks:
            warnings.append("No extractable text chunks found")

        doc_info = {
            "filename": file_path.name,
            "sha256": _sha256_file(file_path),
            "size_bytes": file_path.stat().st_size,
            "page_count": page_count,
            "chunk_count": len(chunks),
            "version": meta["version"],
            "publication_date": meta["publication_date"],
            "effective_date": meta["effective_date"],
            "warnings": warnings,
            "indexed_at": utc_now_iso(),
        }
        return chunks, doc_info

    def rebuild_index(self) -> dict[str, Any]:
        """Rebuild ChromaDB index from all files in DOCUMENTS_DIR and update kb_manifest.json."""
        prev_manifest = self.load_manifest()
        overrides = prev_manifest.get("overrides", {})

        self._vectorstore = None
        if self.persist_dir.exists():
            shutil.rmtree(self.persist_dir, ignore_errors=True)
        self.persist_dir.mkdir(parents=True, exist_ok=True)

        all_chunks: list[Document] = []
        docs_meta: dict[str, Any] = {}
        seen_hashes: dict[str, str] = {}

        for file_path in sorted(self.docs_dir.iterdir()):
            if not file_path.is_file() or file_path.suffix.lower() not in {".pdf", ".txt", ".md"}:
                continue
            chunks, info = self.extract_file_chunks(file_path, override=overrides.get(file_path.name))
            digest = info["sha256"]
            if digest in seen_hashes:
                info["warnings"].append(f"Duplicate content of {seen_hashes[digest]}")
            else:
                seen_hashes[digest] = file_path.name
            docs_meta[file_path.name] = info
            all_chunks.extend(chunks)

        if all_chunks:
            store = self._get_store()
            ids = [c.metadata["chunk_id"] for c in all_chunks]
            store.add_documents(documents=all_chunks, ids=ids)

        has_warnings = any(d["warnings"] for d in docs_meta.values())
        health = "EMPTY" if not all_chunks else ("WARNING" if has_warnings else "HEALTHY")
        manifest = {
            "health_status": health,
            "total_documents": len(docs_meta),
            "total_chunks": len(all_chunks),
            "embedding_model": self.settings.embedding_model,
            "updated_at": utc_now_iso(),
            "documents": docs_meta,
            "overrides": overrides,
        }
        self.save_manifest(manifest)
        return manifest

    def ensure_indexed(self) -> int:
        store = self._get_store()
        try:
            count = store._collection.count()
        except Exception:
            count = 0
        if count > 0 and self.manifest_path.exists():
            return count
        manifest = self.rebuild_index()
        return int(manifest.get("total_chunks", 0))

    def list_documents_manifest(self) -> dict[str, Any]:
        if not self.manifest_path.exists():
            return self.rebuild_index()
        return self.load_manifest()

    def get_document_chunks_preview(self, filename: str) -> list[dict[str, Any]]:
        file_path = self.docs_dir / filename
        if not file_path.exists():
            return []
        overrides = self.load_manifest().get("overrides", {})
        chunks, _ = self.extract_file_chunks(file_path, override=overrides.get(filename))
        return [
            {
                "chunk_id": c.metadata["chunk_id"],
                "page_number": c.metadata["page_number"],
                "section_heading": c.metadata["section_heading"],
                "text": c.page_content,
            }
            for c in chunks
        ]

    def retrieve(
        self,
        query: str,
        extra_queries: list[str] | None = None,
        top_k: int | None = None,
    ) -> tuple[list[RetrievedChunk], dict[str, Any]]:
        """Retrieve relevant chunks and compute dual-gate evidence sufficiency metrics."""
        k = top_k or self.settings.rag_top_k
        store = self._get_store()
        queries = [query] + [q for q in (extra_queries or []) if q and q.strip() != query.strip()]

        best_by_chunk: dict[str, RetrievedChunk] = {}
        for q in queries:
            q_clean = q.strip()
            if not q_clean:
                continue
            results = store.similarity_search_with_score(q_clean, k=k)
            for doc, distance in results:
                sim = max(0.0, min(1.0, 1.0 - (float(distance) / 2.0)))
                meta = doc.metadata or {}
                chunk_id = str(meta.get("chunk_id", ""))
                kw_cov = compute_keyword_coverage(query, [doc.page_content])
                chunk = RetrievedChunk(
                    chunk_id=chunk_id,
                    filename=str(meta.get("filename", "unknown.pdf")),
                    version=str(meta.get("version", "Unknown")),
                    page_number=int(meta.get("page_number", 1)),
                    section_heading=str(meta.get("section_heading", "General")),
                    publication_date=str(meta.get("publication_date", "Unknown")),
                    effective_date=str(meta.get("effective_date", "Unknown")),
                    text=doc.page_content,
                    similarity=round(sim, 4),
                    keyword_coverage=kw_cov,
                )
                prev = best_by_chunk.get(chunk_id)
                if prev is None or chunk.similarity > prev.similarity:
                    best_by_chunk[chunk_id] = chunk

        ranked = sorted(best_by_chunk.values(), key=lambda c: c.similarity, reverse=True)
        # Filter out low-similarity noise before computing aggregate sufficiency
        relevant = [c for c in ranked if c.similarity >= self.settings.rag_min_relevance][:k]

        max_sim = ranked[0].similarity if ranked else 0.0
        overall_kw_cov = compute_keyword_coverage(query, [c.text for c in relevant]) if relevant else 0.0

        evidence_sufficient = (
            len(relevant) > 0
            and max_sim >= self.settings.rag_min_relevance
            and overall_kw_cov >= self.settings.rag_min_keyword_coverage
        )

        insufficiency_reason = ""
        if not evidence_sufficient:
            insufficiency_reason = (
                f"Insufficient documentary evidence: retrieved={len(relevant)}, "
                f"max_similarity={max_sim:.2f} (min {self.settings.rag_min_relevance}), "
                f"keyword_coverage={overall_kw_cov:.2f} (min {self.settings.rag_min_keyword_coverage})."
            )

        metrics = {
            "retrieved_count": len(relevant),
            "max_similarity": round(max_sim, 4),
            "keyword_coverage": round(overall_kw_cov, 4),
            "evidence_sufficient": evidence_sufficient,
            "insufficiency_reason": insufficiency_reason,
        }
        return relevant, metrics
