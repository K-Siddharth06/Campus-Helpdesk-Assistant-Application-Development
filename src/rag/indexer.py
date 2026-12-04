"""Document loader and ChromaDB indexer preserving page & section metadata."""

from __future__ import annotations

import re
import shutil
from pathlib import Path
from typing import Any

from langchain_chroma import Chroma
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter
from pypdf import PdfReader

from src.config import Settings, get_embeddings, get_settings


COLLECTION_NAME = "campus_policies"
SECTION_PATTERN = re.compile(r"(?m)^(Section\s+\d+(?:\.\d+)*[^\n]*)")
META_PATTERN = re.compile(
    r"Document ID:\s*([^|\n]+)\s*\|\s*Effective Date:\s*([^|\n]+)",
    re.IGNORECASE,
)


def _extract_doc_header_metadata(first_page_text: str, filename: str) -> dict[str, str]:
    lines = [ln.strip() for ln in first_page_text.splitlines() if ln.strip()]
    doc_title = lines[0] if lines else filename
    doc_id = filename.replace(".pdf", "").upper()
    effective_date = "Unknown"
    match = META_PATTERN.search(first_page_text)
    if match:
        doc_id = match.group(1).strip()
        effective_date = match.group(2).strip()
    return {
        "doc_title": doc_title,
        "doc_id": doc_id,
        "effective_date": effective_date,
    }


def _split_page_by_sections(
    page_text: str,
    default_section: str,
) -> list[tuple[str, str]]:
    """Split a page into (section_heading, body_text) segments."""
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


def load_policy_documents(documents_dir: Path) -> list[Document]:
    """Load PDF and Markdown/text files into page- and section-tagged Documents."""
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=750,
        chunk_overlap=120,
        separators=["\n\n", "\n", ". ", " "],
    )
    all_chunks: list[Document] = []

    if not documents_dir.exists():
        return all_chunks

    for file_path in sorted(documents_dir.iterdir()):
        if not file_path.is_file():
            continue
        suffix = file_path.suffix.lower()
        if suffix == ".pdf":
            reader = PdfReader(str(file_path))
            first_text = reader.pages[0].extract_text() or "" if reader.pages else ""
            header_meta = _extract_doc_header_metadata(first_text, file_path.name)
            last_section = "General"

            for page_idx, page in enumerate(reader.pages):
                page_num = page_idx + 1
                raw_text = (page.extract_text() or "").strip()
                if not raw_text:
                    continue
                segments = _split_page_by_sections(raw_text, default_section=last_section)
                for seg_idx, (section_name, seg_text) in enumerate(segments):
                    last_section = section_name
                    pieces = splitter.split_text(seg_text)
                    for piece_idx, piece in enumerate(pieces):
                        chunk_id = f"{file_path.stem}_p{page_num}_s{seg_idx}_c{piece_idx}"
                        all_chunks.append(
                            Document(
                                page_content=piece,
                                metadata={
                                    "chunk_id": chunk_id,
                                    "source_file": file_path.name,
                                    "doc_id": header_meta["doc_id"],
                                    "doc_title": header_meta["doc_title"],
                                    "effective_date": header_meta["effective_date"],
                                    "page": page_num,
                                    "section": section_name,
                                },
                            )
                        )
        elif suffix in {".txt", ".md"}:
            raw_text = file_path.read_text(encoding="utf-8").strip()
            if not raw_text:
                continue
            header_meta = _extract_doc_header_metadata(raw_text, file_path.name)
            for seg_idx, (section_name, seg_text) in enumerate(
                _split_page_by_sections(raw_text, default_section="General")
            ):
                for piece_idx, piece in enumerate(splitter.split_text(seg_text)):
                    chunk_id = f"{file_path.stem}_p1_s{seg_idx}_c{piece_idx}"
                    all_chunks.append(
                        Document(
                            page_content=piece,
                            metadata={
                                "chunk_id": chunk_id,
                                "source_file": file_path.name,
                                "doc_id": header_meta["doc_id"],
                                "doc_title": header_meta["doc_title"],
                                "effective_date": header_meta["effective_date"],
                                "page": 1,
                                "section": section_name,
                            },
                        )
                    )
    return all_chunks


def index_documents(
    settings: Settings | None = None,
    embeddings: Any | None = None,
    force_rebuild: bool = False,
) -> int:
    """Index all documents from DOCUMENTS_DIR into ChromaDB."""
    cfg = settings or get_settings()
    docs_dir = cfg.resolve_path(cfg.documents_dir)
    persist_dir = cfg.resolve_path(cfg.chroma_persist_dir)

    if force_rebuild and persist_dir.exists():
        shutil.rmtree(persist_dir, ignore_errors=True)
    persist_dir.mkdir(parents=True, exist_ok=True)

    chunks = load_policy_documents(docs_dir)
    if not chunks:
        return 0

    emb = embeddings or get_embeddings(cfg)
    vectorstore = Chroma(
        collection_name=COLLECTION_NAME,
        embedding_function=emb,
        persist_directory=str(persist_dir),
    )
    ids = [chunk.metadata["chunk_id"] for chunk in chunks]
    vectorstore.add_documents(documents=chunks, ids=ids)
    return len(chunks)


def ensure_indexed(
    settings: Settings | None = None,
    embeddings: Any | None = None,
) -> int:
    """Index documents only if the Chroma collection is currently empty."""
    cfg = settings or get_settings()
    persist_dir = cfg.resolve_path(cfg.chroma_persist_dir)
    emb = embeddings or get_embeddings(cfg)
    if persist_dir.exists():
        store = Chroma(
            collection_name=COLLECTION_NAME,
            embedding_function=emb,
            persist_directory=str(persist_dir),
        )
        existing_count = store._collection.count()
        if existing_count > 0:
            return existing_count
    return index_documents(settings=cfg, embeddings=emb, force_rebuild=False)
