"""Centralized configuration and LLM/Embedding factories."""

from __future__ import annotations

import os
from functools import lru_cache
from pathlib import Path
from typing import Any

from dotenv import load_dotenv
from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


PROJECT_ROOT = Path(__file__).resolve().parent.parent
load_dotenv(PROJECT_ROOT / ".env", override=True)


def ensure_crewai_env() -> None:
    """Ensure CrewAI local storage points to a writable directory and telemetry is off."""
    os.environ.setdefault("CREWAI_DISABLE_TELEMETRY", "true")
    os.environ.setdefault("OTEL_SDK_DISABLED", "true")
    local_app = os.environ.get("LOCALAPPDATA", "")
    fallback_dir = PROJECT_ROOT / "data" / ".crewai_local"
    fallback_dir.mkdir(parents=True, exist_ok=True)
    if not local_app:
        os.environ["LOCALAPPDATA"] = str(fallback_dir)
        return
    try:
        probe_dir = Path(local_app) / "crewai" / "credentials"
        probe_dir.mkdir(parents=True, exist_ok=True)
        probe_file = probe_dir / ".write_test"
        probe_file.write_text("ok", encoding="utf-8")
        probe_file.unlink(missing_ok=True)
    except OSError:
        os.environ["LOCALAPPDATA"] = str(fallback_dir)


ensure_crewai_env()


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=str(PROJECT_ROOT / ".env"),
        env_file_encoding="utf-8",
        extra="ignore",
    )

    llm_provider: str = Field(default="openai", alias="LLM_PROVIDER")
    llm_model: str = Field(default="gpt-4o-mini", alias="LLM_MODEL")
    openai_api_key: str = Field(default="", alias="OPENAI_API_KEY")
    gemini_api_key: str = Field(default="", alias="GEMINI_API_KEY")
    groq_api_key: str = Field(default="", alias="GROQ_API_KEY")
    ollama_base_url: str = Field(default="http://localhost:11434", alias="OLLAMA_BASE_URL")

    embedding_provider: str = Field(default="openai", alias="EMBEDDING_PROVIDER")
    embedding_model: str = Field(default="text-embedding-3-small", alias="EMBEDDING_MODEL")
    chroma_persist_dir: str = Field(default="data/chroma_db", alias="CHROMA_PERSIST_DIR")
    documents_dir: str = Field(default="data/documents", alias="DOCUMENTS_DIR")
    rag_top_k: int = Field(default=6, alias="RAG_TOP_K")
    rag_min_relevance: float = Field(default=0.35, alias="RAG_MIN_RELEVANCE")

    a2a_specialist_host: str = Field(default="127.0.0.1", alias="A2A_SPECIALIST_HOST")
    a2a_specialist_port: int = Field(default=8001, alias="A2A_SPECIALIST_PORT")
    a2a_specialist_url: str = Field(default="http://127.0.0.1:8001", alias="A2A_SPECIALIST_URL")

    api_host: str = Field(default="127.0.0.1", alias="API_HOST")
    api_port: int = Field(default=8000, alias="API_PORT")
    sqlite_db_path: str = Field(default="data/helpdesk.db", alias="SQLITE_DB_PATH")

    approval_mode: str = Field(default="escalated_only", alias="APPROVAL_MODE")

    n8n_enquiry_webhook_url: str = Field(
        default="http://localhost:5678/webhook/campus-enquiry",
        alias="N8N_ENQUIRY_WEBHOOK_URL",
    )
    n8n_approval_webhook_url: str = Field(
        default="http://localhost:5678/webhook/campus-approval",
        alias="N8N_APPROVAL_WEBHOOK_URL",
    )
    n8n_log_dir: str = Field(default="evidence/n8n_logs", alias="N8N_LOG_DIR")

    smtp_host: str = Field(default="smtp.gmail.com", alias="SMTP_HOST")
    smtp_port: int = Field(default=587, alias="SMTP_PORT")
    smtp_user: str = Field(default="", alias="SMTP_USER")
    smtp_password: str = Field(default="", alias="SMTP_PASSWORD")
    test_inbox_email: str = Field(default="", alias="TEST_INBOX_EMAIL")
    imap_host: str = Field(default="imap.gmail.com", alias="IMAP_HOST")
    imap_port: int = Field(default=993, alias="IMAP_PORT")
    imap_user: str = Field(default="", alias="IMAP_USER")
    imap_password: str = Field(default="", alias="IMAP_PASSWORD")

    def resolve_path(self, rel_or_abs: str) -> Path:
        p = Path(rel_or_abs)
        return p if p.is_absolute() else (PROJECT_ROOT / p)


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    return Settings()


def get_crewai_llm(settings: Settings | None = None) -> Any:
    """Build a CrewAI LLM instance for the configured provider."""
    from crewai import LLM

    cfg = settings or get_settings()
    provider = cfg.llm_provider.lower().strip()
    if provider == "openai":
        return LLM(
            model=f"openai/{cfg.llm_model}" if "/" not in cfg.llm_model else cfg.llm_model,
            api_key=cfg.openai_api_key or os.environ.get("OPENAI_API_KEY"),
            temperature=0.1,
        )
    if provider == "gemini":
        return LLM(
            model=f"gemini/{cfg.llm_model}" if "/" not in cfg.llm_model else cfg.llm_model,
            api_key=cfg.gemini_api_key or os.environ.get("GEMINI_API_KEY"),
            temperature=0.1,
        )
    if provider == "groq":
        return LLM(
            model=f"groq/{cfg.llm_model}" if "/" not in cfg.llm_model else cfg.llm_model,
            api_key=cfg.groq_api_key or os.environ.get("GROQ_API_KEY"),
            temperature=0.1,
        )
    if provider == "ollama":
        return LLM(
            model=f"ollama/{cfg.llm_model}" if "/" not in cfg.llm_model else cfg.llm_model,
            base_url=cfg.ollama_base_url,
            temperature=0.1,
        )
    raise ValueError(f"Unsupported LLM_PROVIDER: {cfg.llm_provider}")


def get_embeddings(settings: Settings | None = None) -> Any:
    """Build a LangChain Embeddings instance for RAG indexing/retrieval."""
    cfg = settings or get_settings()
    provider = cfg.embedding_provider.lower().strip()
    if provider == "openai":
        from langchain_openai import OpenAIEmbeddings

        return OpenAIEmbeddings(
            model=cfg.embedding_model,
            api_key=cfg.openai_api_key or os.environ.get("OPENAI_API_KEY"),
        )
    if provider == "gemini":
        from langchain_google_genai import GoogleGenerativeAIEmbeddings

        model_name = cfg.embedding_model
        if not model_name.startswith("models/"):
            model_name = f"models/{model_name}"
        return GoogleGenerativeAIEmbeddings(
            model=model_name,
            google_api_key=cfg.gemini_api_key or os.environ.get("GEMINI_API_KEY"),
        )
    if provider in {"huggingface", "local", "sentence-transformers"}:
        from langchain_community.embeddings import HuggingFaceEmbeddings

        model_name = cfg.embedding_model
        if model_name == "text-embedding-3-small":
            model_name = "sentence-transformers/all-MiniLM-L6-v2"
        return HuggingFaceEmbeddings(model_name=model_name)
    raise ValueError(f"Unsupported EMBEDDING_PROVIDER: {cfg.embedding_provider}")
