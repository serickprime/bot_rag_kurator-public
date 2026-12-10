from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

from dotenv import load_dotenv


load_dotenv()


def _required(name: str) -> str:
    value = os.getenv(name, "").strip()
    if not value:
        raise RuntimeError(f"Environment variable {name} is required")
    return value


def _int(name: str, default: int) -> int:
    value = os.getenv(name, "").strip()
    return int(value) if value else default


def _float(name: str, default: float) -> float:
    value = os.getenv(name, "").strip()
    return float(value) if value else default


def _bool(name: str, default: bool) -> bool:
    value = os.getenv(name, "").strip().lower()
    if not value:
        return default
    return value in {"1", "true", "yes", "y", "on"}


def _list(name: str, default: list[str]) -> list[str]:
    value = os.getenv(name, "").strip()
    if not value:
        return default
    return [item.strip() for item in value.split(",") if item.strip()]


def _admin_ids() -> set[int]:
    raw = os.getenv("ADMIN_IDS", "").strip()
    if not raw:
        return set()
    return {int(item.strip()) for item in raw.split(",") if item.strip()}


def _ids(name: str) -> set[int]:
    raw = os.getenv(name, "").strip()
    if not raw:
        return set()
    return {int(item.strip()) for item in raw.split(",") if item.strip()}


@dataclass(frozen=True)
class Settings:
    telegram_bot_token: str
    admin_ids: set[int]
    owner_ids: set[int]
    default_workspace_id: str
    supabase_url: str
    supabase_service_role_key: str
    ollama_base_url: str
    ollama_embedding_model: str
    ollama_embedding_dim: int
    ollama_vision_model: str
    enable_image_vision: bool
    image_vision_provider: str
    gigachat_auth_key: str
    gigachat_scope: str
    gigachat_auth_url: str
    gigachat_api_url: str
    gigachat_model: str
    gigachat_lite_model: str
    gigachat_pro_model: str
    gigachat_max_model: str
    gigachat_vision_model: str
    gigachat_verify_ssl: bool
    openrouter_api_key: str
    openrouter_base_url: str
    openrouter_default_model: str
    openrouter_default_vision_model: str
    openrouter_site_url: str
    openrouter_app_name: str
    max_file_size_mb: int
    upload_dir: Path
    processed_dir: Path
    keep_local_ingest_files: bool
    rag_textify_pdf_with_vision: bool
    rag_textify_pdf_max_pages: int
    rag_textify_pdf_render_scale: float
    rag_textify_min_image_area_ratio: float
    rag_match_count: int
    rag_candidate_count: int
    rag_keyword_count: int
    rag_match_threshold: float
    rag_multi_query_count: int
    rag_llm_rerank_enabled: bool
    rag_llm_rerank_provider: str
    rag_llm_rerank_model: str
    rag_llm_rerank_top_n: int
    max_context_chars: int
    max_history_messages: int
    system_prompt_path: Path
    forwarded_batch_delay_seconds: int
    official_docs_enabled: bool
    official_docs_allowed_domains: list[str]
    official_docs_min_rag_score: float
    official_docs_max_pages: int
    official_docs_max_chars: int
    official_docs_cache_ttl_hours: int
    official_docs_timeout_seconds: int
    official_docs_refresh_interval_days: int
    official_docs_refresh_limit: int
    answer_verifier_provider: str = "auto"
    answer_verifier_gigachat_model: str = "GigaChat-Max"
    answer_verifier_openrouter_model: str = "openrouter/free"


def get_settings() -> Settings:
    return Settings(
        telegram_bot_token=_required("TELEGRAM_BOT_TOKEN"),
        admin_ids=_admin_ids(),
        owner_ids=_ids("OWNER_IDS") or _admin_ids(),
        default_workspace_id=os.getenv("DEFAULT_WORKSPACE_ID", "team").strip() or "team",
        supabase_url=_required("SUPABASE_URL"),
        supabase_service_role_key=_required("SUPABASE_SERVICE_ROLE_KEY"),
        ollama_base_url=os.getenv("OLLAMA_BASE_URL", "http://localhost:11434").rstrip("/"),
        ollama_embedding_model=os.getenv("OLLAMA_EMBEDDING_MODEL", "nomic-embed-text"),
        ollama_embedding_dim=_int("OLLAMA_EMEDDING_DIM", _int("OLLAMA_EMBEDDING_DIM", 768)),
        ollama_vision_model=os.getenv("OLLAMA_VISION_MODEL", "moondream"),
        enable_image_vision=_bool("ENABLE_IMAGE_VISION", True),
        image_vision_provider=os.getenv("IMAGE_VISION_PROVIDER", "gigachat").strip().lower(),
        gigachat_auth_key=_required("GIGACHAT_AUTH_KEY"),
        gigachat_scope=os.getenv("GIGACHAT_SCOPE", "GIGACHAT_API_PERS"),
        gigachat_auth_url=os.getenv(
            "GIGACHAT_AUTH_URL", "https://ngw.devices.sberbank.ru:9443/api/v2/oauth"
        ),
        gigachat_api_url=os.getenv("GIGACHAT_API_URL", "https://gigachat.devices.sberbank.ru/api/v1").rstrip("/"),
        gigachat_model=os.getenv("GIGACHAT_MODEL", "GigaChat-2"),
        gigachat_lite_model=os.getenv("GIGACHAT_LITE_MODEL", os.getenv("GIGACHAT_MODEL", "GigaChat-2")),
        gigachat_pro_model=os.getenv("GIGACHAT_PRO_MODEL", "GigaChat-Pro"),
        gigachat_max_model=os.getenv("GIGACHAT_MAX_MODEL", "GigaChat-Max"),
        gigachat_vision_model=os.getenv("GIGACHAT_VISION_MODEL", "GigaChat-Pro"),
        gigachat_verify_ssl=_bool("GIGACHAT_VERIFY_SSL", False),
        openrouter_api_key=os.getenv("OPENROUTER_API_KEY", "").strip(),
        openrouter_base_url=os.getenv("OPENROUTER_BASE_URL", "https://openrouter.ai/api/v1").rstrip("/"),
        openrouter_default_model=os.getenv("OPENROUTER_DEFAULT_MODEL", "openrouter/free"),
        openrouter_default_vision_model=os.getenv("OPENROUTER_DEFAULT_VISION_MODEL", "openrouter/free"),
        openrouter_site_url=os.getenv("OPENROUTER_SITE_URL", "").strip(),
        openrouter_app_name=os.getenv("OPENROUTER_APP_NAME", "AI kurator"),
        max_file_size_mb=_int("MAX_FILE_SIZE_MB", 20),
        upload_dir=Path(os.getenv("UPLOAD_DIR", "data/uploads")),
        processed_dir=Path(os.getenv("PROCESSED_DIR", "data/processed")),
        keep_local_ingest_files=_bool("KEEP_LOCAL_INGEST_FILES", False),
        rag_textify_pdf_with_vision=_bool("RAG_TEXTIFY_PDF_WITH_VISION", True),
        rag_textify_pdf_max_pages=_int("RAG_TEXTIFY_PDF_MAX_PAGES", 0),
        rag_textify_pdf_render_scale=_float("RAG_TEXTIFY_PDF_RENDER_SCALE", 1.4),
        rag_textify_min_image_area_ratio=_float("RAG_TEXTIFY_MIN_IMAGE_AREA_RATIO", 0.03),
        rag_match_count=_int("RAG_MATCH_COUNT", 6),
        rag_candidate_count=_int("RAG_CANDIDATE_COUNT", 20),
        rag_keyword_count=_int("RAG_KEYWORD_COUNT", 12),
        rag_match_threshold=_float("RAG_MATCH_THRESHOLD", 0.25),
        rag_multi_query_count=_int("RAG_MULTI_QUERY_COUNT", 8),
        rag_llm_rerank_enabled=_bool("RAG_LLM_RERANK_ENABLED", True),
        rag_llm_rerank_provider=os.getenv("RAG_LLM_RERANK_PROVIDER", "auto").strip().lower(),
        rag_llm_rerank_model=os.getenv("RAG_LLM_RERANK_MODEL", "openrouter/free").strip(),
        rag_llm_rerank_top_n=_int("RAG_LLM_RERANK_TOP_N", 12),
        max_context_chars=_int("MAX_CONTEXT_CHARS", 12000),
        max_history_messages=_int("MAX_HISTORY_MESSAGES", 8),
        system_prompt_path=Path(os.getenv("SYSTEM_PROMPT_PATH", "prompts/system_prompt.txt")),
        forwarded_batch_delay_seconds=_int("FORWARDED_BATCH_DELAY_SECONDS", 10),
        official_docs_enabled=_bool("OFFICIAL_DOCS_ENABLED", True),
        official_docs_allowed_domains=_list(
            "OFFICIAL_DOCS_ALLOWED_DOMAINS",
            [
                "docs.n8n.io",
                "supabase.com/docs",
                "docs.docker.com",
                "platform.openai.com/docs",
                "docs.anthropic.com",
                "code.claude.com/docs",
                "ai.google.dev",
                "developer.mozilla.org",
                "python.org",
                "help.tilda.cc",
                "docs.robokassa.ru",
                "docs.robokassa.kz",
                "yoomoney.ru/docs",
                "yookassa.ru/developers",
                "developers.sber.ru/docs/ru/gigachat",
                "yandex.cloud/ru/docs/ai-studio",
                "yandex.cloud/en/docs/ai-studio",
            ],
        ),
        official_docs_min_rag_score=_float("OFFICIAL_DOCS_MIN_RAG_SCORE", 0.72),
        official_docs_max_pages=_int("OFFICIAL_DOCS_MAX_PAGES", 3),
        official_docs_max_chars=_int("OFFICIAL_DOCS_MAX_CHARS", 9000),
        official_docs_cache_ttl_hours=_int("OFFICIAL_DOCS_CACHE_TTL_HOURS", 168),
        official_docs_timeout_seconds=_int("OFFICIAL_DOCS_TIMEOUT_SECONDS", 20),
        official_docs_refresh_interval_days=_int("OFFICIAL_DOCS_REFRESH_INTERVAL_DAYS", 14),
        official_docs_refresh_limit=_int("OFFICIAL_DOCS_REFRESH_LIMIT", 25),
        answer_verifier_provider=os.getenv("ANSWER_VERIFIER_PROVIDER", "auto").strip().lower(),
        answer_verifier_gigachat_model=os.getenv(
            "ANSWER_VERIFIER_GIGACHAT_MODEL",
            os.getenv("GIGACHAT_MAX_MODEL", "GigaChat-Max"),
        ).strip(),
        answer_verifier_openrouter_model=os.getenv("ANSWER_VERIFIER_OPENROUTER_MODEL", "openrouter/free").strip(),
    )
