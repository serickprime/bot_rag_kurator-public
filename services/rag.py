from __future__ import annotations

import asyncio
from datetime import datetime, timedelta, timezone
import hashlib
import json
import re
import time
from collections import Counter
from typing import Any
from urllib.parse import quote

from config import Settings
from services.chunker import chunk_text_with_metadata
from services.dialog_manager import DialogManager
from services.gigachat_client import GigaChatClient, GigaChatError
from services.ollama_embeddings import OllamaEmbeddings
from services.official_docs import OfficialDocPage, OfficialDocsClient
from services.openrouter_client import OpenRouterClient, OpenRouterError
from services.supabase_client import SupabaseRestClient


TOKEN_RE = re.compile(r"[a-zA-Zа-яА-ЯёЁ0-9_+#.-]+")

SPELLING_ALIAS_GROUPS: tuple[tuple[tuple[str, ...], tuple[str, ...]], ...] = (
    (("n8n", "н8н", "n 8 n", "н 8 н", "n-8-n", "н-8-н"), ("n8n", "н8н")),
    (("yoomoney", "yoo money", "юmoney", "ю money", "юмани", "ю мани"), ("yoomoney", "yoo money", "юmoney", "юмани")),
    (("yookassa", "yoo kassa", "юkassa", "ю kassa", "юкасса", "ю касса", "юкасс"), ("yookassa", "yoo kassa", "юkassa", "юкасса")),
    (("youtube", "you tube", "ютуб", "ю туб", "ютьюб"), ("youtube", "you tube", "ютуб")),
    (("telegram", "телеграм", "телега", "тг"), ("telegram", "телеграм")),
    (("supabase", "супабейс", "супабаза", "супабейз"), ("supabase", "супабейс")),
    (("openrouter", "open router", "опенроутер", "опен роутер"), ("openrouter", "опенроутер")),
    (("gigachat", "giga chat", "гигачат", "гига чат"), ("gigachat", "гигачат")),
    (("google sheets", "гугл таблицы", "гугл таблиц", "google таблицы"), ("google sheets", "гугл таблицы")),
    (("webhook", "web hook", "вебхук", "веб хук"), ("webhook", "вебхук")),
    (("http request", "httprequest", "хттп request", "http запрос"), ("http request", "httprequest")),
)


class RagService:
    def __init__(
        self,
        supabase: SupabaseRestClient,
        embeddings: OllamaEmbeddings,
        gigachat: GigaChatClient,
        openrouter: OpenRouterClient | None,
        official_docs: OfficialDocsClient | None,
        dialogs: DialogManager,
        settings: Settings,
    ) -> None:
        self.supabase = supabase
        self.embeddings = embeddings
        self.gigachat = gigachat
        self.openrouter = openrouter
        self.official_docs = official_docs
        self.dialogs = dialogs
        self.settings = settings
        self.system_prompt = self._load_system_prompt()
        self.answer_patterns = self._load_answer_patterns()

    def _workspace_id(self) -> str:
        return str(getattr(self.settings, "default_workspace_id", "team") or "team")

    def is_inventory_question(self, question: str) -> bool:
        stripped = " ".join(question.strip().split())
        lines = [line.strip() for line in question.splitlines() if line.strip()]
        # Inventory mode is only for a short direct question about the database contents.
        # Long messages can contain such a phrase as one item in a larger task, so they must go through normal RAG.
        if len(stripped) > 260 or len(lines) > 3 or question.count("?") + question.count("؟") > 1:
            return False
        text = stripped.lower()
        if ("в материалах" in text or "по материалам" in text) and "документац" in text:
            return False
        direct_inventory_phrases = (
            "что загружено",
            "что у тебя загружено",
            "что в базе",
            "что есть в базе",
            "материалы в базе",
            "какие материалы загружены",
            "какие документы загружены",
            "загружены в базе",
            "загружено в базе",
        )
        if any(phrase in text for phrase in direct_inventory_phrases):
            return True
        database_words = ("баз", "загружен", "загружено")
        inventory_words = ("что у тебя", "что есть", "что лежит", "что находится", "перескажи", "список", "какие")
        return any(word in text for word in database_words) and any(word in text for word in inventory_words)

    def answer_inventory_question(self, telegram_user_id: int, question: str) -> str:
        dialog = self.dialogs.get_or_create_current(telegram_user_id)
        dialog_id = dialog["dialog_id"]
        self.dialogs.update_title_if_default(dialog_id, question)
        self.dialogs.add_message(dialog_id, telegram_user_id, "user", question, [])

        documents = (
            self.supabase.table("documents")
            .select("id,filename,file_type,uploaded_at,metadata,document_key,version,status,workspace_id")
            .eq("workspace_id", self._workspace_id())
            .eq("status", "active")
            .order("uploaded_at", desc=True)
            .limit(200)
            .execute()
            .data
            or []
        )
        if not documents:
            answer = "Пока в базе нет загруженных материалов. Сначала загрузите txt, md, json или pdf через кнопку «Загрузить материалы»."
            self.dialogs.add_message(dialog_id, telegram_user_id, "assistant", answer)
            return answer

        chunks = (
            self.supabase.table("chunks")
            .select("document_id")
            .eq("workspace_id", self._workspace_id())
            .eq("is_active", True)
            .limit(10000)
            .execute()
            .data
            or []
        )
        chunk_counts = Counter(str(item.get("document_id")) for item in chunks if item.get("document_id"))
        material_documents = [item for item in documents if not self._is_official_docs_document(item)]
        official_documents = [item for item in documents if self._is_official_docs_document(item)]

        if not material_documents and official_documents:
            answer = self._format_inventory_answer(material_documents, official_documents, chunk_counts)
            self.dialogs.add_message(dialog_id, telegram_user_id, "assistant", answer)
            return answer

        type_counts = Counter((item.get("file_type") or "unknown") for item in material_documents)
        course_counts = Counter(
            (item.get("metadata") or {}).get("course") or "без группы" for item in material_documents
        )
        total_chunks = sum(chunk_counts.get(str(item.get("id")), 0) for item in material_documents)

        lines = [f"Материалы: {len(material_documents)} файлов, примерно {total_chunks} чанков."]
        if official_documents:
            official_chunks = sum(chunk_counts.get(str(item.get("id")), 0) for item in official_documents)
            lines.append(f"Кэш official docs: {len(official_documents)} страниц, примерно {official_chunks} чанков.")

        lines.extend(["", "Материалы"])
        if type_counts:
            lines.append("По типам: " + ", ".join(f"{file_type}: {count}" for file_type, count in type_counts.most_common()))
        if course_counts:
            lines.append("По группам: " + ", ".join(f"{course}: {count}" for course, count in course_counts.most_common(8)))

        lines.append("")
        lines.append("Последние загруженные материалы:")
        for index, item in enumerate(material_documents[:15], start=1):
            filename = item.get("filename") or "unknown"
            file_type = item.get("file_type") or "unknown"
            metadata = item.get("metadata") or {}
            course = metadata.get("course")
            uploaded_at = (item.get("uploaded_at") or "")[:10]
            chunks_for_doc = chunk_counts.get(str(item.get("id")), 0)
            course_text = f", группа: {course}" if course else ""
            date_text = f", {uploaded_at}" if uploaded_at else ""
            lines.append(f"{index}. {filename} ({file_type}, чанков: {chunks_for_doc}{course_text}{date_text})")

        if len(material_documents) > 15:
            lines.append(f"И ещё {len(material_documents) - 15} файлов. Для полного списка лучше сделать отдельную команду /materials.")

        if official_documents:
            domains = Counter((item.get("metadata") or {}).get("domain") or "unknown" for item in official_documents)
            lines.extend(["", "Кэш official docs"])
            lines.append("Это сохранённые страницы документации для сверки актуальных сервисных вопросов. Они не считаются вашими учебными материалами.")
            lines.append("Домены: " + ", ".join(f"{domain}: {count}" for domain, count in domains.most_common(8)))

        answer = "\n".join(lines)
        self.dialogs.add_message(dialog_id, telegram_user_id, "assistant", answer)
        return answer

    def _format_inventory_answer(
        self,
        material_documents: list[dict[str, Any]],
        official_documents: list[dict[str, Any]],
        chunk_counts: Counter[str],
    ) -> str:
        official_chunks = sum(chunk_counts.get(str(item.get("id")), 0) for item in official_documents)
        lines = [
            "Пользовательских материалов в базе пока нет.",
            f"Кэш official docs: {len(official_documents)} страниц, примерно {official_chunks} чанков.",
            "",
            "Это сохранённые страницы документации для сверки актуальных сервисных вопросов. Они не считаются вашими материалами для обучения RAG-базы.",
        ]
        if official_documents:
            domains = Counter((item.get("metadata") or {}).get("domain") or "unknown" for item in official_documents)
            lines.append("Домены: " + ", ".join(f"{domain}: {count}" for domain, count in domains.most_common(8)))
        return "\n".join(lines)

    def _embedding_search_text(self, question: str, course: str | None) -> str:
        text = question.strip()
        tokens = self._tokens(text)
        if tokens:
            text = " ".join(tokens[:120])
        if len(text) > 1600:
            text = f"{text[:1100]}\n\n...\n\n{text[-400:]}"
        prefix = f"Курс: {course}\n" if course else ""
        return f"{prefix}{text[:1800]}"

    def _keyword_search_text(self, question: str, course: str | None) -> str:
        text = self._embedding_search_text(question, course)
        tokens = self._tokens(text)
        if not tokens:
            return text[:2000]
        return " ".join(tokens[:80])

    async def ingest_document(
        self,
        telegram_user_id: int,
        filename: str,
        file_type: str,
        text: str,
        metadata: dict[str, Any] | None = None,
        document_key: str | None = None,
    ) -> dict[str, Any]:
        chunk_records = chunk_text_with_metadata(text)
        chunks = [str(item.get("content") or "") for item in chunk_records]
        if not chunks:
            raise ValueError("Файл не содержит извлекаемого текста")

        metadata = metadata or {}
        workspace_id = self._workspace_id()
        metadata.setdefault("workspace_id", workspace_id)
        document_key = self._normalize_document_key(
            document_key or metadata.get("material_key") or self._default_document_key(filename, metadata.get("course"))
        )
        content_hash = hashlib.sha256(text.encode("utf-8", errors="ignore")).hexdigest()
        current = self._get_active_document(document_key)
        if current and current.get("content_hash") == content_hash:
            return {
                "document": current,
                "chunks_count": 0,
                "skipped": True,
                "reason": "same_content",
                "document_key": document_key,
                "version": current.get("version") or 1,
            }

        embeddings = await self.embeddings.embed_many(chunks)
        new_version = int((current or {}).get("version") or 0) + 1
        if current:
            self._archive_document(document_key)
        metadata.setdefault("document_summary", self._document_summary(text))
        metadata.setdefault("document_keywords", self._document_keywords(text, filename))
        metadata["text_chars"] = len(text)
        metadata["chunk_count"] = len(chunks)
        metadata.update(
            {
                "material_key": document_key,
                "document_key": document_key,
                "version": new_version,
                "content_hash": content_hash,
            }
        )
        document = (
            self.supabase.table("documents")
            .insert(
                {
                    "filename": filename,
                    "file_type": file_type,
                    "workspace_id": workspace_id,
                    "telegram_user_id": telegram_user_id,
                    "document_key": document_key,
                    "version": new_version,
                    "status": "active",
                    "content_hash": content_hash,
                    "replaced_document_id": current.get("id") if current else None,
                    "metadata": metadata or {},
                }
            )
            .execute()
            .data[0]
        )

        rows = []
        for index, (chunk_record, embedding) in enumerate(zip(chunk_records, embeddings, strict=True)):
            chunk = str(chunk_record.get("content") or "")
            chunk_metadata = dict(metadata or {})
            record_metadata = chunk_record.get("metadata") or {}
            if isinstance(record_metadata, dict):
                chunk_metadata.update(record_metadata)
            rows.append(
                {
                    "document_id": document["id"],
                    "content": chunk,
                    "embedding": embedding,
                    "chunk_index": index,
                    "filename": filename,
                    "file_type": file_type,
                    "workspace_id": workspace_id,
                    "telegram_user_id": telegram_user_id,
                    "document_key": document_key,
                    "version": new_version,
                    "is_active": True,
                    "content_hash": content_hash,
                    "metadata": chunk_metadata,
                }
            )

        self.supabase.table("chunks").insert(rows).execute()
        return {
            "document": document,
            "chunks_count": len(rows),
            "skipped": False,
            "updated": bool(current),
            "document_key": document_key,
            "version": new_version,
            "replaced_document_id": current.get("id") if current else None,
        }

    def list_materials(self, telegram_user_id: int, limit: int = 30) -> list[dict[str, Any]]:
        rows = (
            self.supabase.table("documents")
            .select("id,filename,file_type,uploaded_at,metadata,document_key,version,status,workspace_id")
            .eq("workspace_id", self._workspace_id())
            .eq("status", "active")
            .order("uploaded_at", desc=True)
            .limit(max(limit * 5, 100))
            .execute()
            .data
            or []
        )
        return [item for item in rows if not self._is_official_docs_document(item)][:limit]

    def list_official_docs_cache(self, telegram_user_id: int, limit: int = 30) -> list[dict[str, Any]]:
        rows = (
            self.supabase.table("documents")
            .select("id,filename,file_type,uploaded_at,metadata,document_key,version,status,workspace_id")
            .eq("workspace_id", self._workspace_id())
            .eq("status", "active")
            .order("uploaded_at", desc=True)
            .limit(max(limit * 5, 100))
            .execute()
            .data
            or []
        )
        return [item for item in rows if (item.get("metadata") or {}).get("source_type") == "official_docs"][:limit]

    def _is_official_docs_document(self, item: dict[str, Any]) -> bool:
        metadata = item.get("metadata") or {}
        key = str(item.get("document_key") or "")
        filename = str(item.get("filename") or "")
        return (
            metadata.get("source_type") in {"official_docs", "official_docs_domain"}
            or key.startswith("official_docs::")
            or filename.startswith("official_docs_")
        )

    def _get_active_document(self, document_key: str) -> dict[str, Any] | None:
        rows = (
            self.supabase.table("documents")
            .select("id,filename,file_type,uploaded_at,metadata,document_key,version,status,content_hash")
            .eq("workspace_id", self._workspace_id())
            .eq("document_key", document_key)
            .eq("status", "active")
            .limit(1)
            .execute()
            .data
            or []
        )
        return rows[0] if rows else None

    def _archive_document(self, document_key: str) -> None:
        self.supabase.table("documents").update({"status": "archived"}).eq("workspace_id", self._workspace_id()).eq(
            "document_key", document_key
        ).eq("status", "active").execute()
        self.supabase.table("chunks").update({"is_active": False}).eq("workspace_id", self._workspace_id()).eq(
            "document_key", document_key
        ).eq("is_active", True).execute()

    def _default_document_key(self, filename: str, course: str | None) -> str:
        return f"{course or 'default'}::{filename}"

    def _normalize_document_key(self, value: str) -> str:
        normalized = " ".join(str(value or "").strip().lower().split())
        normalized = normalized.replace("\\", "/")
        return normalized[:240] or "default"

    async def answer_question(
        self,
        telegram_user_id: int,
        question: str,
        attachments: list[dict[str, Any]] | None = None,
        course: str | None = None,
        model: str | None = None,
        answer_provider: str = "gigachat",
        openrouter_fallback_models: list[str] | None = None,
        reranker_provider: str | None = None,
        reranker_model: str | None = None,
        reranker_fallback_models: list[str] | None = None,
        generation_metadata: dict[str, Any] | None = None,
        verify_official_docs: bool = False,
        answer_quality: str = "lite",
    ) -> str:
        total_started = time.perf_counter()
        if generation_metadata is not None:
            generation_metadata["stage_timings_ms"] = {}
        intake_sections = self._intake_sections(question)
        search_question = self._merge_related_intake_into_primary_intent(
            self._searchable_question(question),
            intake_sections,
        )
        generation_question = self._generation_question(question, search_question, intake_sections)
        dialog = self.dialogs.get_or_create_current(telegram_user_id)
        dialog_id = dialog["dialog_id"]
        self.dialogs.update_title_if_default(dialog_id, search_question)
        self.dialogs.add_message(dialog_id, telegram_user_id, "user", question, attachments)

        recent_messages = self.dialogs.get_recent_messages(dialog_id)
        question_tasks = self._split_question_tasks(search_question)
        answer_requirements = self._question_requirements(search_question, question_tasks, intake_sections)
        answer_question_text = self._answer_question_text(search_question, question_tasks, intake_sections)
        term_classification = self._classify_question_terms(
            question=question,
            search_question=search_question,
            intake_sections=intake_sections,
            attachments=attachments or [],
        )
        answer_patterns = self._select_answer_patterns(answer_question_text, answer_requirements)
        answer_type_tags = self._answer_type_tags(answer_question_text, answer_requirements, answer_patterns)
        if len(answer_requirements) > 1:
            retrieval_started = time.perf_counter()
            retrieval = await self._retrieve_per_question(
                telegram_user_id=telegram_user_id,
                requirements=answer_requirements,
                course=course,
                reranker_provider=reranker_provider,
                reranker_model=reranker_model,
                reranker_fallback_models=reranker_fallback_models,
                generation_metadata=generation_metadata,
            )
            search_queries = retrieval["search_queries"]
            matches = retrieval["matches"]
            source_relevance = retrieval["source_relevance"]
            preliminary_confidence = retrieval["preliminary_confidence"]
            preliminary_confidence_level = retrieval["preliminary_confidence_level"]
            if generation_metadata is not None:
                generation_metadata["retrieval_pipeline"] = "per_question"
                generation_metadata["per_question_retrieval"] = retrieval["per_question"]
                generation_metadata["preliminary_rag_confidence"] = preliminary_confidence
                generation_metadata["preliminary_rag_confidence_level"] = preliminary_confidence_level
                if not generation_metadata.get("reranker_provider"):
                    generation_metadata["reranker_provider"] = "local"
                    generation_metadata["reranker_model"] = "per_question_local_keyword_vector"
                    generation_metadata["reranker_skipped_reason"] = "per_question_pipeline"
            self._add_stage_timing(generation_metadata, "rerank", retrieval_started)
        else:
            search_queries = self._build_search_queries(search_question, recent_messages, course, question_tasks, answer_requirements)
            matches = await self._search_chunks_for_queries(telegram_user_id, search_queries, course, generation_metadata)
            if course and not matches:
                matches = await self._search_chunks_for_queries(telegram_user_id, search_queries, None, generation_metadata)
            rerank_started = time.perf_counter()
            matches = self._rerank_matches(answer_question_text, matches)
            matches = self._diversify_matches_by_query(matches)
            matches = self._expand_with_neighbor_chunks(matches, telegram_user_id, course)
            matches = self._rerank_matches(answer_question_text, matches)
            matches = self._diversify_matches_by_query(matches)
            self._remember_debug_matches(generation_metadata, "after_local_rerank", matches)
            matches = await self._improve_requirement_coverage(
                telegram_user_id=telegram_user_id,
                matches=matches,
                requirements=answer_requirements,
                course=course,
                search_queries=search_queries,
                generation_metadata=generation_metadata,
            )
            preliminary_confidence = self._rag_confidence(matches)
            preliminary_confidence_level = self._rag_confidence_level(preliminary_confidence, matches)
            if generation_metadata is not None:
                generation_metadata["retrieval_pipeline"] = "single_question"
                generation_metadata["preliminary_rag_confidence"] = preliminary_confidence
                generation_metadata["preliminary_rag_confidence_level"] = preliminary_confidence_level
            if self._should_use_llm_reranker(preliminary_confidence_level, reranker_provider, answer_question_text):
                matches = await self._llm_rerank_matches(
                    question=self._reranker_question(answer_question_text, answer_requirements),
                    matches=matches,
                    provider=reranker_provider,
                    model=reranker_model,
                    fallback_models=reranker_fallback_models,
                    generation_metadata=generation_metadata,
                )
                self._remember_debug_matches(generation_metadata, "after_llm_rerank", matches)
            elif generation_metadata is not None:
                generation_metadata["reranker_provider"] = "local"
                generation_metadata["reranker_model"] = "local_keyword_vector"
                generation_metadata["reranker_skipped_reason"] = self._llm_rerank_skip_reason(
                    preliminary_confidence_level,
                    reranker_provider,
                )
            self._add_stage_timing(generation_metadata, "rerank", rerank_started)
            source_relevance = self._source_relevance_for_requirements(answer_question_text, answer_requirements, matches)
            if source_relevance.get("filtered_matches") is not None:
                matches = source_relevance["filtered_matches"]
            elif not source_relevance["relevant"]:
                matches = []
            self._remember_debug_matches(generation_metadata, "final_context_matches", matches)
        source_relevance = self._apply_intake_evidence(source_relevance, answer_requirements, intake_sections)
        rag_confidence = self._rag_confidence(matches)
        rag_confidence_level = self._rag_confidence_level(rag_confidence, matches)
        docs_started = time.perf_counter()
        if len(answer_requirements) > 1:
            docs_result = await self._official_docs_for_requirements(
                telegram_user_id=telegram_user_id,
                requirements=answer_requirements,
                matches=matches,
                recent_messages=recent_messages,
                generation_metadata=generation_metadata,
                verify_official_docs=verify_official_docs,
            )
            official_pages = docs_result["pages"]
            official_docs_question = docs_result["query"]
            should_verify_docs = docs_result["required"]
            official_docs_routed_domains = docs_result["routed_domains"]
            per_question_official_docs = docs_result["per_question"]
        else:
            official_docs_question = self._official_docs_search_question(
                answer_question_text,
                recent_messages,
                include_history=verify_official_docs,
            )
            should_verify_docs = self._should_verify_with_official_docs(official_docs_question)
            official_docs_routed_domains = (
                self.official_docs.route_domains(official_docs_question)
                if self.official_docs and self.settings.official_docs_enabled
                else []
            )
            official_pages = await self._official_docs_fallback(
                telegram_user_id=telegram_user_id,
                question=official_docs_question,
                matches=matches,
                generation_metadata=generation_metadata,
                force=verify_official_docs or should_verify_docs,
            )
            per_question_official_docs = []
        self._add_stage_timing(generation_metadata, "docs", docs_started)
        source_guardrail = self._source_guardrail_note(
            answer_question_text,
            rag_confidence_level,
            bool(official_pages),
            should_verify_docs,
            context_discarded=not source_relevance["relevant"],
        )
        evidence_cards = self._build_evidence_cards(
            answer_requirements,
            source_relevance,
            matches,
            official_pages,
            should_verify_docs,
            official_docs_routed_domains,
            per_question_official_docs,
        )

        if generation_metadata is not None:
            generation_metadata["rag_debug"] = self._build_debug_payload(search_question, search_queries, matches, course, official_pages)
            if isinstance(generation_metadata.get("rag_debug"), dict):
                generation_metadata["rag_debug"]["retrieval_debug"] = generation_metadata.get("rag_retrieval_debug", {})
            generation_metadata["original_question"] = question[:2000]
            generation_metadata["search_question"] = search_question[:2000]
            generation_metadata["intake_sections"] = {key: value[:1200] for key, value in intake_sections.items()}
            generation_metadata["question_tasks"] = question_tasks
            generation_metadata["primary_intent"] = search_question[:1200]
            generation_metadata["term_classification"] = term_classification
            generation_metadata["answer_requirements"] = [item["label"] for item in answer_requirements]
            generation_metadata["answer_patterns"] = [item.get("id") for item in answer_patterns]
            generation_metadata["answer_type_tags"] = answer_type_tags
            generation_metadata["requirement_coverage"] = self._requirement_coverage(answer_requirements, matches)
            generation_metadata["official_docs_query"] = official_docs_question
            generation_metadata["rag_confidence"] = rag_confidence
            generation_metadata["rag_confidence_level"] = rag_confidence_level
            generation_metadata["source_relevance"] = source_relevance
            generation_metadata["rag_context_discarded"] = not source_relevance["relevant"]
            generation_metadata["official_docs_required"] = should_verify_docs
            generation_metadata["official_docs_routed_domains"] = official_docs_routed_domains
            generation_metadata["per_question_official_docs"] = per_question_official_docs
            generation_metadata["evidence_cards"] = evidence_cards

        input_completeness = self._input_completeness_state(
            question=answer_question_text,
            attachments=attachments or [],
            intake_sections=intake_sections,
            source_relevance=source_relevance,
            evidence_cards=evidence_cards,
            has_official_docs=bool(official_pages),
        )
        if generation_metadata is not None:
            generation_metadata["input_completeness_status"] = input_completeness["status"]
            generation_metadata["input_completeness_reason"] = input_completeness["reason"]
            generation_metadata["missing_data"] = input_completeness["missing_data"]
        if input_completeness.get("should_skip_generation"):
            source_relevance = self._source_relevance_for_insufficient_input(source_relevance)
            matches = []
            answer = str(input_completeness.get("short_user_message") or "").strip()
            if generation_metadata is not None:
                generation_metadata["generation_skipped_reason"] = "insufficient_input"
                generation_metadata["answer_provider"] = "system"
                generation_metadata["answer_model"] = "input_completeness_gate"
                generation_metadata["answer_verification_skipped_reason"] = "insufficient_input"
                generation_metadata["source_relevance"] = source_relevance
                generation_metadata["rag_context_discarded"] = True
                debug_payload = generation_metadata.get("rag_debug")
                if isinstance(debug_payload, dict):
                    debug_payload["top_matches"] = []
                    debug_payload["final_context_preview"] = ""
                    debug_payload["final_context_chars"] = 0
            self.dialogs.add_message(dialog_id, telegram_user_id, "assistant", answer)
            self._add_stage_timing(generation_metadata, "total", total_started)
            return answer

        context = self._format_context(matches)
        if generation_metadata is not None:
            debug_payload = generation_metadata.get("rag_debug")
            if isinstance(debug_payload, dict):
                debug_payload["final_context_preview"] = context[:3000]
                debug_payload["final_context_chars"] = len(context)
        official_context = self.official_docs.format_context(official_pages) if self.official_docs and official_pages else ""
        history = self._format_history(dialog.get("summary") or "", recent_messages)

        system_prompt = self.system_prompt
        evidence_rules = self._format_evidence_rules(source_relevance, evidence_cards)
        user_prompt = (
            "Сначала используй контекст из RAG-базы знаний ниже, затем историю текущего диалога. "
            "Если контекста из базы недостаточно, можно дополнить ответ своими знаниями, но не выдумывай факты. "
            "Если данных мало, попроси нужный скриншот, текст ошибки, workflow или детали. "
            "Если пользователь прислал несколько независимых вопросов в одном сообщении, ответь по каждому коротко и отдельно, но не смешивай разные темы в один общий вывод. "
            "Если вопрос содержит секции [INTAKE], [USER_NOTE], [FORWARDED_MESSAGES] или [IMAGE_CONTEXT], используй их так: [USER_NOTE] — пожелание или уточнение пользователя к разбору, [FORWARDED_MESSAGES] — основной текст вопроса, [IMAGE_CONTEXT] — распознанный текст и визуальные детали вложений. Не отвечай на [INTAKE] как на отдельный вопрос и не называй эти секции пользователю. "
            "Если один из пунктов организационный: когда выходят уроки, расписание, когда сдавать итоговый проект, как получить зачёт, дедлайн, доступ, сертификат, правила курса или количество модулей, отвечай по существу только если это прямо подтверждено RAG-контекстом или official docs. "
            "Если такого подтверждения нет, не придумывай расписание, периодичность уроков, MVP, критерии, репозиторий, форму сдачи или сроки. Напиши коротко: «По этому пункту в материалах нет точной информации; лучше проверить у администратора/куратора или в личном кабинете». "
            "Не отвечай про состав базы знаний внутри смешанного запроса, если это только один из многих тестовых вопросов; для полного списка материалов можно предложить /materials. "
            "Для проверки числового бюджета 0 используй только сравнение больше 0, а не больше 1, если пользователь явно не просит другое правило. "
            "Если вопрос про n8n Supabase Vector Store и match_documents, не называй match_documents встроенной функцией Supabase: это RPC-функция, которую нужно создать вручную под таблицу, поля и размерность embeddings. "
            "Если даёшь SQL для match_documents для этого проекта, используй только простой пример под таблицу chunks с колонками content, metadata и embedding; не выдумывай универсальную динамическую функцию с table_name, id_column, content_column и EXECUTE format. "
            "Если вопрос содержит Debug RAG или /debug_last, объясняй debug-режим этого Telegram-бота, а не n8n Executions: там должен быть блок «Официальная документация», URL страниц, official_docs_used=true в metadata и список поисковых запросов/чанков. "
            "Пиши как обычное дружелюбное деловое сообщение человеку: короткими абзацами, без markdown-жирности, без декоративных символов вроде --- и без списков, если без списка можно обойтись. "
            "Команды и код можно писать отдельными строками. "
            "Не добавляй раздел источников: бот добавит его сам.\n\n"
            f"Правило достоверности:\n{source_guardrail}\n\n"
            f"Evidence Rules:\n{evidence_rules}\n\n"
            f"Evidence-card по подпунктам:\n{self._format_evidence_cards(evidence_cards)}\n\n"
            f"Основание по пунктам:\n{self._format_source_relevance(source_relevance)}\n\n"
            f"Тип вопроса:\n{', '.join(answer_type_tags) if answer_type_tags else 'обычный вопрос'}\n\n"
            f"Обязательные пункты ответа:\n{self._format_answer_requirements(answer_requirements)}\n\n"
            f"Паттерны ответа:\n{self._format_answer_patterns(answer_patterns)}\n\n"
            f"История диалога:\n{history}\n\n"
            f"Выбранный курс: {course or 'не выбран'}\n\n"
            f"Контекст из базы знаний:\n{context or 'Релевантные чанки не найдены.'}\n\n"
            f"Контекст из официальной документации:\n{official_context or 'Официальная документация не использовалась.'}\n\n"
            f"Вопрос пользователя:\n{generation_question}\n\n"
            f"Рабочие подпункты для ответа:\n{answer_question_text}"
        )
        answer_prompt = self._truncate_answer_prompt(user_prompt, generation_metadata)
        generation_started = time.perf_counter()
        if answer_provider == "openrouter":
            if not self.openrouter:
                raise OpenRouterError("OpenRouter client is not configured. Add OPENROUTER_API_KEY to .env.")
            answer, used_openrouter_model, errors = await self._try_openrouter_answer(
                system_prompt,
                answer_prompt,
                model or self.settings.openrouter_default_model,
                openrouter_fallback_models,
            )
            if used_openrouter_model:
                if generation_metadata is not None:
                    generation_metadata["answer_provider"] = "openrouter"
                    generation_metadata["answer_model"] = used_openrouter_model
                    if used_openrouter_model != model:
                        generation_metadata["answer_fallback"] = f"{model} -> {used_openrouter_model}"
            else:
                if generation_metadata is not None:
                    generation_metadata["answer_provider"] = "gigachat"
                    generation_metadata["answer_model"] = self.settings.gigachat_lite_model
                    generation_metadata["answer_fallback"] = "openrouter_failed -> gigachat_lite"
                    generation_metadata["openrouter_errors"] = errors[:5]
                answer = await self.gigachat.answer(system_prompt, answer_prompt, model=self.settings.gigachat_lite_model)
        else:
            try:
                answer = await self.gigachat.answer(system_prompt, answer_prompt, model=model)
                if generation_metadata is not None:
                    generation_metadata["answer_provider"] = "gigachat"
                    generation_metadata["answer_model"] = model
            except GigaChatError as exc:
                if not self.openrouter:
                    raise
                answer, used_openrouter_model, errors = await self._try_openrouter_answer(
                    system_prompt,
                    answer_prompt,
                    self.settings.openrouter_default_model,
                    openrouter_fallback_models,
                )
                if not used_openrouter_model:
                    raise
                if generation_metadata is not None:
                    generation_metadata["answer_provider"] = "openrouter"
                    generation_metadata["answer_model"] = used_openrouter_model
                    generation_metadata["answer_fallback"] = f"gigachat_failed -> {used_openrouter_model}"
                    generation_metadata["gigachat_error"] = str(exc)
                    if errors:
                        generation_metadata["openrouter_errors"] = errors[:5]
        self._add_stage_timing(generation_metadata, "generation", generation_started)
        answer = self._clean_answer_for_question(answer, answer_question_text)
        verifier_started = time.perf_counter()
        answer = await self._verify_answer_if_needed(
            answer=answer,
            question=answer_question_text,
            context=context,
            official_context=official_context,
            confidence_level=rag_confidence_level,
            answer_quality=answer_quality,
            requirements=answer_requirements,
            answer_patterns=answer_patterns,
            source_relevance=source_relevance,
            evidence_cards=evidence_cards,
            generation_metadata=generation_metadata,
        )
        self._add_stage_timing(generation_metadata, "verifier", verifier_started)
        answer = self._clean_answer_for_question(answer, answer_question_text)
        if self._should_discard_weak_required_sources(answer_question_text, source_relevance, bool(official_pages)):
            source_relevance = self._discard_weak_required_source_relevance(source_relevance)
            matches = []
            if generation_metadata is not None:
                generation_metadata["source_relevance"] = source_relevance
                generation_metadata["rag_context_discarded"] = True
                debug_payload = generation_metadata.get("rag_debug")
                if isinstance(debug_payload, dict):
                    debug_payload["top_matches"] = []
        answer = self._apply_unsupported_answer_guardrail(
            answer=answer,
            question=answer_question_text,
            source_relevance=source_relevance,
            has_official_docs=bool(official_pages),
        )
        answer = self._sanitize_technical_answer(answer, answer_question_text, generation_metadata)
        answer = self._normalize_answer_text(answer, generation_metadata)
        answer = self._sanitize_command_formatting(answer, generation_metadata)
        answer = self._sanitize_answer_markdown(answer, generation_metadata)
        answer = self._deduplicate_answer(answer)
        answer = self._append_sources(answer, matches, official_pages, source_relevance, question=answer_question_text)
        self.dialogs.add_message(dialog_id, telegram_user_id, "assistant", answer)
        self._add_stage_timing(generation_metadata, "total", total_started)
        return answer

    def _truncate_answer_prompt(self, prompt: str, generation_metadata: dict[str, Any] | None = None) -> str:
        max_chars = int(self.settings.max_context_chars or 0)
        if max_chars <= 0 or len(prompt) <= max_chars:
            if generation_metadata is not None:
                generation_metadata["prompt_total_chars"] = len(prompt)
                generation_metadata["prompt_truncated"] = False
                generation_metadata["prompt_truncation"] = {
                    "protected_blocks": [
                        "question",
                        "evidence_cards",
                        "source_relevance",
                        "rag_context",
                        "official_docs",
                    ],
                    "truncated_blocks": [],
                    "kept_context_chars": len(prompt),
                    "dropped_history_chars": 0,
                }
            return prompt

        marker = "\n\n[... длинная история/инструкции сокращены, вопрос и evidence-блоки сохранены ...]\n\n"
        tail_markers = (
            "\nКонтекст из базы знаний:",
            "\nКонтекст из официальной документации:",
            "\nВопрос пользователя:",
        )
        tail_start = min((index for marker_text in tail_markers if (index := prompt.find(marker_text)) >= 0), default=-1)
        if tail_start >= 0:
            tail = prompt[tail_start:]
            head_budget = max(max_chars - len(tail) - len(marker), max_chars // 4)
            head = prompt[:head_budget]
            if len(tail) > max_chars - len(head) - len(marker):
                tail_budget = max_chars - len(head) - len(marker)
                tail = tail[-tail_budget:]
            truncated = f"{head}{marker}{tail}"[:max_chars]
            truncated_blocks = ["history", "answer_patterns", "verbose_style_rules"]
            kept_context_chars = len(tail)
        else:
            head_budget = max_chars // 2
            tail_budget = max_chars - head_budget - len(marker)
            truncated = f"{prompt[:head_budget]}{marker}{prompt[-tail_budget:]}"[:max_chars]
            truncated_blocks = ["middle_prompt"]
            kept_context_chars = tail_budget

        if generation_metadata is not None:
            generation_metadata["prompt_total_chars"] = len(prompt)
            generation_metadata["prompt_truncated"] = True
            generation_metadata["prompt_truncation"] = {
                "protected_blocks": [
                    "question",
                    "evidence_cards",
                    "source_relevance",
                    "rag_context",
                    "official_docs",
                ],
                "truncated_blocks": truncated_blocks,
                "kept_context_chars": kept_context_chars,
                "dropped_history_chars": max(len(prompt) - len(truncated), 0),
            }
        return truncated

    def _add_stage_timing(
        self,
        generation_metadata: dict[str, Any] | None,
        stage: str,
        started_at: float,
    ) -> None:
        if generation_metadata is None:
            return
        timings = generation_metadata.setdefault("stage_timings_ms", {})
        elapsed_ms = max(0.0, (time.perf_counter() - started_at) * 1000)
        timings[stage] = round(float(timings.get(stage) or 0) + elapsed_ms, 1)

    def _input_completeness_state(
        self,
        question: str,
        attachments: list[dict[str, Any]] | None,
        intake_sections: dict[str, str] | None,
        source_relevance: dict[str, Any] | None,
        evidence_cards: list[dict[str, Any]] | None,
        has_official_docs: bool = False,
    ) -> dict[str, Any]:
        source_relevance = source_relevance or {}
        evidence_level = str(source_relevance.get("evidence_level") or "none").lower()
        text = self._input_completeness_text(question, intake_sections or {})
        missing_data = self._input_missing_data(text, attachments or [], intake_sections or {})
        hard_stop_incomplete = self._hard_stop_incomplete_diagnostic_input(text, missing_data, attachments or [], intake_sections or {})
        enough = {
            "status": "enough",
            "reason": "",
            "missing_data": [],
            "short_user_message": "",
            "should_skip_generation": False,
        }
        if evidence_level not in {"none", "weak"} and not hard_stop_incomplete:
            return enough
        if has_official_docs or self._evidence_cards_have_official_support(evidence_cards or []):
            return enough
        if self._question_requests_general_explanation(text):
            return enough
        if not self._question_needs_concrete_diagnostics(text, intake_sections or {}):
            return enough
        if not missing_data:
            return enough
        reason = self._input_completeness_reason(text, attachments or [], intake_sections or {})
        return {
            "status": "insufficient_input",
            "reason": reason,
            "missing_data": missing_data,
            "short_user_message": self._insufficient_input_message(reason, missing_data),
            "should_skip_generation": True,
        }

    def _input_completeness_text(self, question: str, intake_sections: dict[str, str]) -> str:
        if not intake_sections:
            return question
        parts: list[str] = []
        user_note = self._clean_intake_user_note(intake_sections.get("USER_NOTE") or "")
        if user_note and not self._is_style_only_intake_note(user_note):
            parts.append(user_note)
        forwarded = self._clean_searchable_forwarded_messages(intake_sections.get("FORWARDED_MESSAGES") or "")
        if forwarded:
            parts.append(forwarded)
        image_context = str(intake_sections.get("IMAGE_CONTEXT") or "").strip()
        if image_context:
            parts.append(image_context)
        return "\n\n".join(parts).strip() or question

    def _evidence_cards_have_official_support(self, cards: list[dict[str, Any]]) -> bool:
        for card in cards or []:
            if card.get("official_sources") or card.get("evidence_source") == "official_docs":
                return True
            if str(card.get("answer_mode") or "") in {"answer_from_official_docs", "mixed_materials_official_docs"}:
                return True
        return False

    def _question_requests_general_explanation(self, text: str) -> bool:
        lower = text.lower()
        problem_markers = (
            "не работает",
            "не сработал",
            "не сработала",
            "не проходит",
            "не отправ",
            "не приходит",
            "падает",
            "ошибка",
            "error",
            "failed",
            "unauthorized",
            "bad gateway",
            "api error",
        )
        if any(marker in lower for marker in problem_markers):
            return False
        general_markers = (
            "объясни в общем",
            "в общем",
            "в целом",
            "простыми словами",
            "что такое",
            "что значит",
            "зачем ",
            "почему нужен",
            "почему использовать",
            "чем отличается",
            "когда использовать",
        )
        return any(marker in lower for marker in general_markers)

    def _question_needs_concrete_diagnostics(self, text: str, intake_sections: dict[str, str]) -> bool:
        lower = text.lower()
        if self._visual_description_requested(text) and self._has_failed_or_missing_visual_context([], intake_sections):
            return True
        diagnostic_markers = (
            "диагност",
            "исправ",
            "настро",
            "проверь",
            "проверить",
            "проверка",
            "разбер",
            "посмотри скрин",
            "по скрин",
            "скриншот",
            "workflow",
            "воркфлоу",
            "api",
            "sql",
            "json",
            "webhook",
            "вебхук",
            "credentials",
            "credential",
            "токен",
            "ключ",
            "ошибка",
            "error",
            "failed",
            "exception",
            "unauthorized",
            "bad gateway",
            "не работает",
            "не проходит",
            "не отправ",
            "не приходит",
            "не открывается",
            "падает",
            "нода",
            "node",
            "узел",
            "интерфейс",
            "output",
            "input",
            "execution",
            "лог",
            "logs",
        )
        if any(marker in lower for marker in diagnostic_markers):
            return True
        return self._question_is_actionable(text) or self._asks_for_result_check(text)

    def _hard_stop_incomplete_diagnostic_input(
        self,
        text: str,
        missing_data: list[str],
        attachments: list[dict[str, Any]],
        intake_sections: dict[str, str],
    ) -> bool:
        if not missing_data:
            return False
        if self._has_failed_or_missing_visual_context(attachments, intake_sections):
            return True
        lower = text.lower()
        if "bad gateway" in lower and not any(marker in lower for marker in ("лог", "logs", "log ", "container", "контейнер")):
            return True
        problem_markers = (
            "не работает",
            "не сработал",
            "не сработала",
            "не проходит",
            "не отправ",
            "не приходит",
            "не открывается",
            "падает",
            "в ноде ошибка",
            "api error",
            "помогите",
        )
        if not any(marker in lower for marker in problem_markers):
            return False
        return not self._has_visible_error_details(text)

    def _input_missing_data(
        self,
        text: str,
        attachments: list[dict[str, Any]],
        intake_sections: dict[str, str],
    ) -> list[str]:
        lower = text.lower()
        missing: list[str] = []
        service_unreachable = self._looks_like_service_unreachable(text)
        if self._has_failed_or_missing_visual_context(attachments, intake_sections):
            missing.extend(
                [
                    "текст ошибки или важный текст со скриншота полностью",
                    "скрин настроек проблемного шага или ноды крупнее",
                ]
            )
        if self._is_vague_problem_statement(text):
            missing.append("название сервиса, шага или экрана, где возникает проблема")
        if service_unreachable:
            missing.extend(
                [
                    "вывод `docker ps` или статус процесса/контейнера",
                    "вывод `docker logs` за момент ошибки",
                    "как проброшен и слушается порт: bind/listen/port mapping",
                    "проверка firewall/security group и команда запуска контейнера",
                ]
            )
        if any(marker in lower for marker in ("workflow", "воркфлоу", "сценар", "проверь workflow", "проверь воркфлоу")):
            if not self._looks_like_n8n_workflow_json_block(text):
                missing.append("JSON workflow или скрин связей между шагами")
        if "json" in lower and not self._contains_json_like_payload(text):
            missing.append("сам JSON, который не проходит")
        if any(marker in lower for marker in ("http request", "httprequest", "api", "webhook", "вебхук")):
            if not self._has_api_request_details(text):
                missing.append("URL, method, status code и response/body запроса")
        if any(marker in lower for marker in ("credentials", "credential", "токен", "ключ", "auth", "oauth", "unauthorized", "authorization")):
            if not self._has_visible_error_details(text):
                missing.append("полный текст ошибки авторизации без секретов и токенов")
        if "supabase" in lower and not self._has_visible_error_details(text):
            missing.append("полный текст ошибки Supabase и название таблицы/RPC/колонки")
        if any(marker in lower for marker in ("dokploy", "bad gateway", "502")) and "лог" not in lower and "log" not in lower:
            missing.append("логи приложения или контейнера за момент ошибки")
        if self._asks_for_result_check(text) and not self._has_expected_actual_result(text):
            missing.append("ожидаемый и фактический результат проверки")
        if not service_unreachable and any(marker in lower for marker in ("нода", "node", "узел")) and not self._has_specific_node_context(text):
            missing.append("название проблемной ноды, её input/output из Execution")
        if not missing and self._question_needs_concrete_diagnostics(text, intake_sections):
            if service_unreachable:
                missing.extend(
                    [
                        "статус контейнера/процесса",
                        "логи сервиса",
                        "порт, bind/listen и firewall/security group",
                    ]
                )
            else:
                missing.extend(
                    [
                        "полный текст ошибки",
                        "скрин настроек проблемного шага",
                        "input/output или лог выполнения",
                    ]
                )
        return self._unique_texts(missing)[:4]

    def _looks_like_service_unreachable(self, text: str) -> bool:
        lower = " ".join((text or "").lower().split())
        if not lower:
            return False
        problem = any(
            marker in lower
            for marker in (
                "не открывается",
                "не грузится",
                "страница недоступна",
                "err_connection_refused",
                "connection refused",
                "соединение отвергнуто",
                "не удается получить доступ",
                "не удаётся получить доступ",
                "site can't be reached",
            )
        )
        target = any(
            marker in lower
            for marker in (
                "n8n",
                "н8н",
                "сервер",
                "server",
                "vps",
                "docker",
                "докер",
                "dokploy",
                "порт",
                "5678",
                "localhost:",
            )
        ) or bool(re.search(r"\b\d{1,3}(?:\.\d{1,3}){3}(?::\d{2,5})?\b", text or ""))
        return problem and target

    def _has_failed_or_missing_visual_context(
        self,
        attachments: list[dict[str, Any]],
        intake_sections: dict[str, str],
    ) -> bool:
        image_context = str((intake_sections or {}).get("IMAGE_CONTEXT") or "")
        lower_context = image_context.lower()
        failure_markers = (
            "распознавание не удалось",
            "автоматическое распознавание изображения не сработало",
            "vision failed",
            "vision request failed",
            "rate limit exceeded",
            "payment required",
            "вложения есть, но распознанного текста",
        )
        if any(marker in lower_context for marker in failure_markers):
            return True
        if image_context and not self._searchable_image_context(image_context):
            return True
        for attachment in attachments or []:
            attachment_type = str(attachment.get("type") or "").lower()
            is_visual = attachment_type in {"image", "photo"} or "image" in attachment_type or "photo" in attachment_type
            if is_visual and attachment.get("vision_error") and not str(attachment.get("vision_text") or "").strip():
                return True
        return False

    def _is_vague_problem_statement(self, text: str) -> bool:
        lower = " ".join(text.lower().split())
        vague_markers = (
            "не работает",
            "что делать",
            "помогите",
            "не проходит",
            "не отправляет",
            "не отправляется",
            "не приходит",
            "не открывается",
            "падает",
            "ошибка",
            "в ноде ошибка",
            "api error",
        )
        if not any(marker in lower for marker in vague_markers):
            return False
        if self._has_visible_error_details(text) or self._contains_json_like_payload(text):
            return False
        tokens = [token for token in self._tokens(lower) if len(token) > 2]
        if len(tokens) <= 14:
            return True
        service_markers = ("n8n", "supabase", "flutterflow", "openrouter", "telegram", "vk", "yoomoney", "yookassa", "dokploy")
        return not any(marker in lower for marker in service_markers) and not any(
            marker in lower for marker in ("url", "status", "body", "response", "input", "output", "execution")
        )

    def _has_visible_error_details(self, text: str) -> bool:
        if self._visible_error_phrase(text):
            return True
        return bool(
            re.search(r"\b(?:40[0134]|42P\d{2}|42804|50[0234])\b", text, flags=re.IGNORECASE)
            or re.search(r"\b[A-Z][A-Za-z0-9_]*(?:Error|Exception)\b", text)
            or re.search(r"(?i)\b(?:unauthorized|authorization failed|bad gateway|forbidden|not found|timeout)\b", text)
        )

    def _contains_json_like_payload(self, text: str) -> bool:
        lower = text.lower()
        if self._looks_like_n8n_workflow_json_block(text):
            return True
        if re.search(r"\{[^{}]{8,}\}", text, flags=re.DOTALL):
            return True
        return any(marker in lower for marker in ('"nodes"', "'nodes'", '"connections"', "'connections'", '"headers"', '"body"'))

    def _has_api_request_details(self, text: str) -> bool:
        lower = text.lower()
        has_method = bool(re.search(r"\b(?:get|post|put|patch|delete)\b", lower))
        has_url = bool(re.search(r"https?://|/api/|webhook", lower))
        has_status = bool(re.search(r"\b(?:20\d|30\d|40\d|50\d)\b", lower))
        has_body = any(marker in lower for marker in ("body", "response", "payload", "headers", "query", "params", "тело", "ответ"))
        return sum(1 for item in (has_method, has_url, has_status, has_body) if item) >= 2

    def _has_expected_actual_result(self, text: str) -> bool:
        lower = text.lower()
        expected_markers = ("ожида", "должен", "должна", "хочу чтобы", "нужно чтобы")
        actual_markers = ("фактически", "сейчас", "получаю", "получается", "выдаёт", "выдает", "приходит", "не приходит")
        return any(marker in lower for marker in expected_markers) and any(marker in lower for marker in actual_markers)

    def _has_specific_node_context(self, text: str) -> bool:
        lower = text.lower()
        specific_markers = (
            "http request",
            "supabase vector store",
            "telegram trigger",
            "telegram node",
            "google sheets",
            "openai",
            "embeddings",
            "webhook",
            "code node",
            "filter",
            "switch",
            "router",
        )
        if any(marker in lower for marker in specific_markers):
            return True
        if re.search(r"(?i)\b[A-Z][A-Za-z0-9 _-]{1,40}\s+(?:node|нода|узел)\b", text):
            return True
        return any(marker in lower for marker in ("input", "output", "execution", "credentials"))

    def _input_completeness_reason(
        self,
        text: str,
        attachments: list[dict[str, Any]],
        intake_sections: dict[str, str],
    ) -> str:
        if self._has_failed_or_missing_visual_context(attachments, intake_sections):
            return "failed_vision_or_missing_screenshot_text"
        if self._is_vague_problem_statement(text):
            return "vague_problem_without_error_or_settings"
        return "missing_workflow_error_or_runtime_details"

    def _insufficient_input_message(self, reason: str, missing_data: list[str]) -> str:
        if reason == "failed_vision_or_missing_screenshot_text":
            intro = "Сейчас по этому сообщению нельзя точно понять причину: скриншот не распознался, а в тексте не хватает деталей."
        else:
            intro = "Сейчас по этому сообщению нельзя точно диагностировать причину: не хватает исходных данных."
        items = missing_data[:4] or ["полный текст ошибки", "скрин настроек проблемного шага", "input/output или лог выполнения"]
        lines = [intro, "", "Пришлите, пожалуйста:"]
        lines.extend(f"{index}. {item};" for index, item in enumerate(items, start=1))
        if lines[-1].endswith(";"):
            lines[-1] = lines[-1][:-1] + "."
        lines.extend(["", "После этого можно будет проверить конкретную причину, а не гадать."])
        return "\n".join(lines).strip()

    def _source_relevance_for_insufficient_input(self, source_relevance: dict[str, Any] | None) -> dict[str, Any]:
        updated = dict(source_relevance or {})
        reasons = list(updated.get("reasons") or [])
        if "insufficient_input" not in reasons:
            reasons.append("insufficient_input")
        updated["relevant"] = False
        updated["decision"] = "skipped_insufficient_input"
        updated["filtered_matches"] = []
        updated["reasons"] = reasons[:8]
        updated["evidence_level"] = str(updated.get("evidence_level") or "none").lower()
        if updated.get("evidence_level") not in {"weak", "none"}:
            updated["evidence_level"] = "weak"
        if updated.get("items"):
            items = []
            for item in updated.get("items") or []:
                item_copy = dict(item)
                item_reasons = list(item_copy.get("reasons") or [])
                if "insufficient_input" not in item_reasons:
                    item_reasons.append("insufficient_input")
                item_copy["relevant"] = False
                item_copy["decision"] = "skipped_insufficient_input"
                item_copy["reasons"] = item_reasons[:8]
                items.append(item_copy)
            updated["items"] = items
        return updated

    def _should_use_llm_reranker(self, confidence_level: str, provider: str | None, question: str = "") -> bool:
        selected_provider = (provider or self.settings.rag_llm_rerank_provider or "auto").lower()
        if not self.settings.rag_llm_rerank_enabled or selected_provider == "off":
            return False
        if question and (self._requires_source_grounding(question) or self._question_is_actionable(question)):
            return True
        return confidence_level in {"low", "medium"}

    def _llm_rerank_skip_reason(self, confidence_level: str, provider: str | None) -> str:
        selected_provider = (provider or self.settings.rag_llm_rerank_provider or "auto").lower()
        if not self.settings.rag_llm_rerank_enabled:
            return "disabled"
        if selected_provider == "off":
            return "provider_off"
        return f"preliminary_confidence_{confidence_level}"

    def _match_chunks(
        self,
        query_embedding: list[float],
        telegram_user_id: int,
        course: str | None,
        query_text: str,
    ) -> list[dict[str, Any]]:
        payload = {
            "query_embedding": query_embedding,
            "query_text": query_text,
            "vector_count": self.settings.rag_candidate_count,
            "keyword_count": self.settings.rag_keyword_count,
            "match_threshold": self.settings.rag_match_threshold,
            "p_workspace_id": self._workspace_id(),
            "p_telegram_user_id": None,
            "p_course": course,
        }
        try:
            return self.supabase.rpc("match_chunks_hybrid", payload).execute().data
        except Exception:
            fallback_payload = {
                "query_embedding": query_embedding,
                "match_count": self.settings.rag_candidate_count,
                "match_threshold": self.settings.rag_match_threshold,
                "p_workspace_id": self._workspace_id(),
                "p_telegram_user_id": None,
                "p_course": course,
            }
            return self.supabase.rpc("match_chunks", fallback_payload).execute().data

    def _build_search_queries(
        self,
        question: str,
        recent_messages: list[dict[str, Any]],
        course: str | None,
        question_tasks: list[str] | None = None,
        answer_requirements: list[dict[str, Any]] | None = None,
    ) -> list[str]:
        tasks = [task.strip() for task in (question_tasks or []) if task.strip()]
        candidates = tasks[:] if tasks else [question.strip()]
        for task in tasks:
            if task and task.strip() != question.strip():
                candidates.append(task.strip())
        for requirement in answer_requirements or []:
            query = str(requirement.get("query") or "").strip()
            if query:
                candidates.append(query)
        prior_messages = []
        for message in (recent_messages or [])[-8:]:
            content = (message.get("content") or "").strip()
            attachment_context = self._format_attachment_history(message.get("attachments") or [], limit=700)
            if attachment_context:
                content = f"{content}\n{attachment_context}".strip()
            if not content or content == question.strip():
                continue
            role = "user" if message.get("role") == "user" else "assistant"
            prior_messages.append(f"{role}: {content[:700]}")

        if prior_messages:
            if not tasks and self._looks_like_followup(question):
                candidates.append("\n".join([*prior_messages[-4:], f"user: {question.strip()}"]))

        search_basis = "\n".join(tasks) if tasks else question
        alias_query = self._spelling_alias_query(search_basis)
        if alias_query:
            candidates.append(f"{search_basis}\nНормализованные термины: {alias_query}")
            candidates.append(alias_query)

        phrases = self._search_phrase_query(search_basis)
        if phrases:
            candidates.append(phrases)

        tokens = " ".join(self._tokens(search_basis)[:80])
        if tokens:
            candidates.append(tokens)

        if course and not tasks:
            candidates.append(f"{course} {question.strip()}")

        unique = []
        seen = set()
        limit = max(1, self.settings.rag_multi_query_count, min(8, len(question_tasks or []) + 1))
        for candidate in candidates:
            normalized = " ".join(candidate.split())
            if not normalized or normalized.lower() in seen:
                continue
            seen.add(normalized.lower())
            unique.append(normalized)
            if len(unique) >= limit:
                break
        return unique or [question.strip()]

    def _intake_sections(self, question: str) -> dict[str, str]:
        if "[INTAKE]" not in question and "[FORWARDED_MESSAGES]" not in question and "[IMAGE_CONTEXT]" not in question:
            message_text, image_context = self._embedded_image_context_parts(question)
            if image_context:
                sections: dict[str, str] = {"IMAGE_CONTEXT": image_context}
                if message_text:
                    sections["FORWARDED_MESSAGES"] = message_text
                return sections
            return {}
        sections: dict[str, list[str]] = {}
        current_section = ""
        for raw_line in question.splitlines():
            marker = re.match(r"^\s*\[([A-Z_]+)\]\s*$", raw_line.strip())
            if marker:
                current_section = marker.group(1)
                sections.setdefault(current_section, [])
                continue
            if current_section:
                sections.setdefault(current_section, []).append(raw_line)
        normalized: dict[str, str] = {}
        for key, lines in sections.items():
            value = "\n".join(lines).strip()
            if value:
                normalized[key] = value
        return normalized

    def _embedded_image_context_parts(self, text: str) -> tuple[str, str]:
        marker = re.search(
            r"(?is)(?:Текст\s+и\s+контекст\s+с\s+изображения|Распознанный\s+текст/контекст(?:\s+изображения)?)\s*:\s*",
            text or "",
        )
        if not marker:
            return (text or "").strip(), ""
        before = (text or "")[: marker.start()].strip()
        after = (text or "")[marker.end() :].strip()
        return before, after

    def _searchable_question(self, question: str) -> str:
        sections = self._intake_sections(question)
        if not sections:
            return question

        parts: list[str] = []
        user_note = sections.get("USER_NOTE", "")
        if user_note and not self._is_style_only_intake_note(user_note):
            searchable_note = self._searchable_user_note(user_note, sections)
            if searchable_note:
                parts.append(searchable_note)
        forwarded = self._clean_searchable_forwarded_messages(sections.get("FORWARDED_MESSAGES", ""))
        if forwarded:
            parts.append(forwarded)
        image_context = self._searchable_image_context(sections.get("IMAGE_CONTEXT", ""))
        if image_context:
            parts.append(image_context)

        cleaned = "\n\n".join(parts).strip()
        return cleaned or question

    def _merge_related_intake_into_primary_intent(self, search_question: str, sections: dict[str, str]) -> str:
        if not sections:
            return search_question
        forwarded = self._clean_searchable_forwarded_messages(sections.get("FORWARDED_MESSAGES", ""))
        image_context = self._searchable_image_context(sections.get("IMAGE_CONTEXT", ""))
        user_note = self._searchable_user_note(sections.get("USER_NOTE", ""), sections)
        if not forwarded or not image_context:
            return search_question
        if not self._looks_like_single_diagnostic_intake(forwarded, image_context, user_note):
            return search_question

        parts: list[str] = []
        if user_note and not self._is_style_only_intake_note(user_note) and not self._is_context_dependent_intake_note(user_note):
            parts.append(user_note)
        parts.append(forwarded)
        image_summary = self._compact_image_context_for_primary_intent(image_context)
        if image_summary:
            parts.append(f"На скриншоте: {image_summary}")
        merged = " ".join(" ".join(part.split()) for part in parts if part.strip())
        return merged[:1800] or search_question

    def _looks_like_single_diagnostic_intake(self, forwarded: str, image_context: str, user_note: str = "") -> bool:
        combined = f"{forwarded}\n{image_context}\n{user_note}".lower()
        if self._visual_description_requested(user_note) and not self._question_is_actionable(combined):
            return False
        message_count = len(re.findall(r"(?im)^\s*(?:сообщение|message)\s+\d+\s*:", forwarded or ""))
        if message_count > 1 and not self._same_diagnostic_subject(forwarded):
            return False
        diagnostic_markers = (
            "ошиб",
            "error",
            "failed",
            "exception",
            "unauthorized",
            "bad gateway",
            "err_connection_refused",
            "не работает",
            "не открывается",
            "не проходит",
            "не запуска",
            "не отправ",
            "не приходит",
            "падает",
            "порт",
            "docker",
            "dokploy",
            "http request",
            "webhook",
            "supabase",
            "n8n",
        )
        return any(marker in combined for marker in diagnostic_markers)

    def _same_diagnostic_subject(self, text: str) -> bool:
        blocks = [
            block.strip()
            for block in re.split(r"(?im)^\s*(?:-{3,}\s*)?(?:сообщение|message)\s+\d+\s*:\s*", text or "")
            if block.strip()
        ]
        if len(blocks) <= 1:
            return True
        token_sets = []
        for block in blocks[:4]:
            tokens = {
                token
                for token in self._topic_tokens(block)
                if token not in {"скриншот", "изображение", "распознанный", "контекст"}
            }
            token_sets.append(tokens)
        shared = set.intersection(*(tokens or set() for tokens in token_sets)) if token_sets else set()
        return bool(shared & {"n8n", "supabase", "docker", "webhook", "workflow", "http", "telegram"})

    def _compact_image_context_for_primary_intent(self, image_context: str) -> str:
        text = " ".join(str(image_context or "").split())
        if not text:
            return ""
        facts: list[str] = []

        def add(value: str) -> None:
            normalized = " ".join(str(value or "").strip().strip(".,;:").split())
            if normalized and normalized.lower() not in {item.lower() for item in facts}:
                facts.append(normalized)

        for pattern in (
            r"\bERR_[A-Z0-9_]+\b",
            r"\b(?:40[0134]|42P\d{2}|42804|50[0234])\b",
            r"\b\d{1,3}(?:\.\d{1,3}){3}(?::\d{2,5})?\b",
            r"\b(?:localhost|0\.0\.0\.0|127\.0\.0\.1):\d{2,5}\b",
            r"\b\d{2,5}:\d{2,5}\b",
        ):
            for match in re.findall(pattern, text, flags=re.IGNORECASE):
                add(match)
        lower = text.lower()
        marker_phrases = (
            "не открывается",
            "connection refused",
            "соединение отвергнуто",
            "ошибка подключения",
            "authorization failed",
            "unauthorized",
            "bad gateway",
            "порт 5678",
            "браузер",
            "прокси",
        )
        for marker in marker_phrases:
            if marker in lower:
                add(marker)
        if not facts:
            return text[:360]
        return ", ".join(facts[:12])

    def _clean_searchable_forwarded_messages(self, text: str) -> str:
        cleaned = str(text or "").strip()
        if not cleaned:
            return ""
        cleaned = self._strip_vision_failure_noise(cleaned)
        cleaned = re.sub(
            r"(?is)\n*Скриншот приложен, но автоматическое распознавание изображения не сработало\..*?(?=(?:\n\n---)|\Z)",
            "",
            cleaned,
        )
        cleaned = re.sub(
            r"(?is)\n*---\s*\n*\s*Сообщение\s+\d+:\s*Проанализируй изображение как часть вопроса\.\s*(?:\n\n)?(?:Скриншот приложен, но автоматическое распознавание изображения не сработало\..*?)?(?=(?:\n\n---)|\Z)",
            "",
            cleaned,
        )
        cleaned = re.sub(r"(?im)^\s*(?:Сообщение|Message)\s+\d+\s*:\s*", "", cleaned)
        return "\n".join(line.rstrip() for line in cleaned.splitlines()).strip()

    def _searchable_image_context(self, text: str) -> str:
        cleaned = self._strip_vision_failure_noise(str(text or "").strip())
        if not cleaned:
            return ""
        lower = cleaned.lower()
        failure_markers = (
            "распознавание не удалось",
            "автоматическое распознавание изображения не сработало",
            "vision request failed",
            "payment required",
        )
        useful_markers = (
            "распознанный текст",
            "текст и контекст",
            "видно",
            "ошибка",
            "error",
            "node",
            "узел",
            "n8n",
            "supabase",
            "http request",
            "authorization",
            "unauthorized",
        )
        if any(marker in lower for marker in failure_markers) and not any(marker in lower for marker in useful_markers):
            return ""
        return cleaned

    def _strip_vision_failure_noise(self, text: str) -> str:
        if not text:
            return ""
        blocks = re.split(r"(?m)(?=^\s*Вложение\s+\d+\s*:)", text)
        cleaned_blocks: list[str] = []
        for block in blocks:
            lines = []
            for line in block.splitlines():
                if self._is_vision_failure_noise_line(line):
                    continue
                lines.append(line.rstrip())
            cleaned_block = "\n".join(lines).strip()
            if not cleaned_block:
                continue
            if re.fullmatch(r"(?is)Вложение\s+\d+\s*:\s*(?:image|photo|attachment|file|файл)?", cleaned_block):
                continue
            cleaned_blocks.append(cleaned_block)
        return "\n\n".join(cleaned_blocks).strip()

    def _is_vision_failure_noise_line(self, line: str) -> bool:
        lower = str(line or "").lower()
        if not lower.strip():
            return False
        markers = (
            "распознавание не удалось",
            "автоматическое распознавание изображения не сработало",
            "openrouter vision failed",
            "openrouter vision request failed",
            "gigachat vision request failed",
            "vision failed for all tried models",
            "vision request failed",
            "rate limit exceeded",
            "payment required",
            "no endpoints found that support image input",
        )
        return any(marker in lower for marker in markers)

    def _searchable_user_note(self, text: str, sections: dict[str, str]) -> str:
        if self._is_context_dependent_intake_note(text):
            return ""
        note = self._clean_intake_user_note(text)
        if not note:
            return ""
        lower = note.lower()
        if self._visual_description_requested(note) and sections.get("IMAGE_CONTEXT"):
            source_markers = ("документац", "официальн", "docs", "по материал", "по базе", "сравни")
            service_markers = (
                "n8n",
                "supabase",
                "webhook",
                "api",
                "yoomoney",
                "юмани",
                "yookassa",
                "юкасс",
                "tilda",
                "тильд",
            )
            if not any(marker in lower for marker in source_markers + service_markers):
                return ""
        return note

    def _generation_question(self, original_question: str, search_question: str, sections: dict[str, str]) -> str:
        if not sections:
            return original_question
        parts: list[str] = []
        user_note = sections.get("USER_NOTE")
        if user_note:
            parts.append(f"Уточнение пользователя:\n{user_note}")
        forwarded = sections.get("FORWARDED_MESSAGES")
        if forwarded:
            parts.append(f"Пересланные сообщения:\n{forwarded}")
        image_context = self._strip_vision_failure_noise(sections.get("IMAGE_CONTEXT") or "")
        if image_context:
            parts.append(f"Контекст вложений и изображений:\n{image_context}")
        return "\n\n".join(parts).strip() or search_question

    def _is_style_only_intake_note(self, text: str) -> bool:
        lower = text.lower()
        style_terms = (
            "коротко",
            "кратко",
            "прост",
            "понят",
            "подроб",
            "без спис",
            "списком",
            "человеч",
            "делов",
            "дружелюб",
        )
        topic_terms = (
            "по материал",
            "по базе",
            "по документац",
            "ошиб",
            "код",
            "api",
            "sql",
            "workflow",
            "скрин",
            "изображ",
            "картин",
            "фото",
            "нарис",
            "видно",
            "вопрос",
        )
        task_terms = (
            "что ",
            "где ",
            "почему ",
            "как ",
            "напиш",
            "объясн",
            "разбер",
            "проверь",
            "покажи",
            "скажи",
            "опиши",
        )
        if "пожелание к стилю" in lower and not any(term in lower for term in topic_terms + task_terms):
            return True
        return any(term in lower for term in style_terms) and not any(term in lower for term in topic_terms)

    def _split_question_tasks(self, question: str) -> list[str]:
        lines = []
        for raw_line in question.splitlines():
            cleaned = self._strip_task_number(" ".join(raw_line.strip().split()))
            if not cleaned or re.fullmatch(r"\[[A-Z_]+\]", cleaned):
                continue
            if cleaned.lower().startswith("тип: связанный пакет"):
                continue
            if cleaned:
                parts = self._split_compact_questions(cleaned)
                lines.extend(parts or [cleaned])
        if len(lines) <= 1 and question.count("?") <= 1:
            return []

        tasks: list[str] = []
        skip_markers = (
            "этот вопрос лучше задать",
            "это проверит",
            "чтобы проверить",
            "после каждого ответа",
            "debug rag",
        )
        for line in lines:
            lower = line.lower()
            if any(marker in lower for marker in skip_markers):
                continue
            if len(lines) > 1 and self.is_inventory_question(line):
                continue
            looks_like_issue = any(
                marker in lower
                for marker in (
                    "ошиб",
                    "не работает",
                    "не приходит",
                    "не запуска",
                    "не отправ",
                    "не могу",
                    "падает",
                    "сломал",
                    "сломалось",
                )
            )
            looks_like_question = "?" in line or lower.startswith(
                (
                    "как ",
                    "что ",
                    "в чем ",
                    "по каким ",
                    "в какие ",
                    "каким ",
                    "почему ",
                    "когда ",
                    "кагда ",
                    "куда ",
                    "можно ли ",
                    "надо ли ",
                    "нужно ли ",
                    "объясни ",
                    "кратко ",
                    "напиши ",
                    "создай ",
                    "сделай ",
                    "составь ",
                    "собери ",
                    "подготовь ",
                    "покажи ",
                    "дай ",
                    "я настроил",
                    "в n8n ",
                    "в albato ",
                )
            ) or looks_like_issue
            if not looks_like_question:
                continue
            if len(line) < 12:
                continue
            tasks.append(line[:900])

        if len(tasks) <= 1:
            return []
        return tasks[:8]

    def _strip_task_number(self, text: str) -> str:
        return re.sub(r"^\s*(?:\d+|[а-яa-z])[\).:\-]\s*", "", text, flags=re.IGNORECASE).strip()

    def _split_compact_questions(self, text: str) -> list[str]:
        if text.count("?") <= 1:
            ordinal_parts = self._split_by_ordinal_markers(text)
            return ordinal_parts if len(ordinal_parts) > 1 else []
        parts = [part.strip() for part in re.findall(r"[^?]+(?:\?|$)", text) if part.strip()]
        if len(parts) <= 1:
            ordinal_parts = self._split_by_ordinal_markers(text)
            return ordinal_parts if len(ordinal_parts) > 1 else []
        return [self._strip_task_number(part) for part in parts if len(part) >= 12][:8]

    def _split_by_ordinal_markers(self, text: str) -> list[str]:
        marker_pattern = re.compile(
            r"(?i)(?<!\w)(?:первая|первое|первый|вторая|второе|второй|третья|третье|третий|четвертая|четвёртая|четвертое|четвёртое|\d[\).:-])\s*[:.-]?\s+"
        )
        matches = list(marker_pattern.finditer(text))
        if len(matches) < 2:
            return []
        prefix = text[: matches[0].start()].strip(" .;:-")
        parts: list[str] = []
        for index, match in enumerate(matches):
            end = matches[index + 1].start() if index + 1 < len(matches) else len(text)
            part = text[match.start() : end].strip(" .;:-")
            if prefix and len(prefix) <= 140:
                part = f"{prefix}. {part}"
            part = self._strip_task_number(part)
            if len(part) >= 12:
                parts.append(part[:900])
        return parts[:8]

    def _answer_question_text(
        self,
        original_question: str,
        question_tasks: list[str],
        intake_sections: dict[str, str] | None = None,
    ) -> str:
        intake_instruction = self._intake_note_answer_instruction(intake_sections or {}, question_tasks)
        visual_instruction = (
            "Обязательно отдельно опиши, что видно на изображении или скриншоте, если пользователь просит это сделать. "
            "Используй для этого [IMAGE_CONTEXT] и распознанный текст вложений; не заменяй описание картинки только исправлением ошибки.\n"
        )
        visual_requested = self._visual_description_requested(original_question) or self._visual_description_requested(
            self._clean_intake_user_note((intake_sections or {}).get("USER_NOTE") or "")
        )
        if not question_tasks:
            enriched = self._enrich_known_question(original_question)
            instructions = []
            if intake_instruction:
                instructions.append(intake_instruction)
            if visual_requested:
                instructions.append(visual_instruction.strip())
            return "\n".join([*instructions, enriched]).strip()
        lines = ["В сообщении было несколько вопросов. Отвечай только на эти рабочие вопросы:"]
        if intake_instruction:
            lines.append(f"0. {intake_instruction}")
        if visual_requested:
            lines.append("0. Описать, что видно на изображении или скриншоте, если оно приложено или распознано.")
        for index, task in enumerate(self._resolve_followup_tasks(question_tasks), start=1):
            lines.append(f"{index}. {task}")
        if any(self.is_inventory_question(task) for task in original_question.splitlines()):
            lines.append("Отдельно: если пользователь просит полный список материалов базы внутри такой пачки вопросов, не пересказывай его по найденным чанкам. Напиши, что полный список лучше открыть командой /materials.")
        return "\n".join(lines)

    def _question_requirements(
        self,
        question: str,
        question_tasks: list[str],
        intake_sections: dict[str, str] | None = None,
    ) -> list[dict[str, Any]]:
        requirements: list[dict[str, Any]] = []
        requirements.extend(self._intake_note_requirements(intake_sections or {}, question_tasks))
        if question_tasks:
            for index, task in enumerate(self._resolve_followup_tasks(question_tasks), start=1):
                requirements.append(
                    {
                        "label": f"Пункт {index}: {task[:180]}",
                        "query": self._enrich_known_question(task),
                        "strict_admin": self._is_strict_admin_question(task),
                    }
                )
        else:
            requirements.extend(self._aspect_requirements(question))

        if not requirements:
            requirements.append({"label": "Ответить на основной вопрос пользователя", "query": question})

        unique: list[dict[str, Any]] = []
        seen: set[str] = set()
        for item in requirements:
            label = " ".join(str(item.get("label") or "").split())
            query = " ".join(str(item.get("query") or "").split())
            key = (label or query).lower()
            if not key or key in seen:
                continue
            seen.add(key)
            terms = self._coverage_terms(query or label)
            unique.append(
                {
                    "label": label[:220],
                    "query": (query or label)[:900],
                    "terms": terms,
                    "strict_admin": bool(item.get("strict_admin") or self._is_strict_admin_question(query or label)),
                    "evidence_source": item.get("evidence_source") or "materials",
                }
            )
            if len(unique) >= 8:
                break
        return unique

    def _intake_note_requirements(
        self,
        sections: dict[str, str],
        question_tasks: list[str],
    ) -> list[dict[str, Any]]:
        raw_note = sections.get("USER_NOTE") or ""
        if self._is_context_dependent_intake_note(raw_note):
            return []
        note = self._clean_intake_user_note(raw_note)
        if not note or self._is_style_only_intake_note(note):
            return []
        lower_note = note.lower()
        for task in question_tasks:
            lower_task = task.lower()
            if lower_note in lower_task or lower_task in lower_note:
                return []
        return [
            {
                "label": f"Выполнить уточнение пользователя: {note[:170]}",
                "query": note,
                "strict_admin": self._is_strict_admin_question(note),
                "evidence_source": "image_context" if self._visual_description_requested(note) and sections.get("IMAGE_CONTEXT") else "materials",
            }
        ]

    def _apply_intake_evidence(
        self,
        source_relevance: dict[str, Any],
        requirements: list[dict[str, Any]],
        intake_sections: dict[str, str],
    ) -> dict[str, Any]:
        image_context = (intake_sections or {}).get("IMAGE_CONTEXT", "").strip()
        if not image_context or not source_relevance.get("items"):
            return source_relevance

        changed = False
        updated_items: list[dict[str, Any]] = []
        requirement_by_label = {str(item.get("label") or ""): item for item in requirements or []}
        for item in source_relevance.get("items") or []:
            label = str(item.get("label") or "")
            requirement = requirement_by_label.get(label, {})
            query = str(requirement.get("query") or label)
            if self._requirement_accepts_image_context(requirement, label, query):
                image_reasons = [
                    reason
                    for reason in (item.get("reasons") or [])
                    if reason
                    not in {
                        "not_enough_evidence",
                        "low_topic_overlap",
                        "score_below_threshold",
                    }
                    and not str(reason).startswith("missing_required:")
                ]
                updated = {
                    **item,
                    "relevant": True,
                    "evidence_level": "strong",
                    "decision": "accepted",
                    "evidence_source": "image_context",
                    "hits": self._image_context_hits(query, image_context),
                    "missing_required": [],
                    "reasons": self._unique_texts([*image_reasons, "image_context_evidence"])[:8],
                }
                changed = True
                updated_items.append(updated)
            else:
                updated_items.append(item)
        if not changed:
            return source_relevance

        material_items = [item for item in updated_items if item.get("evidence_source") != "image_context"]
        image_items = [item for item in updated_items if item.get("evidence_source") == "image_context"]
        relevant_count = sum(1 for item in updated_items if item.get("relevant"))
        aggregate_evidence = self._aggregate_evidence_level(updated_items)
        if image_items and material_items and not any(item.get("relevant") for item in material_items):
            aggregate_evidence = "weak"
        return {
            **source_relevance,
            "relevant": relevant_count > 0,
            "score": round(relevant_count / max(len(updated_items), 1), 4),
            "items": updated_items,
            "hits": sorted({hit for item in updated_items for hit in item.get("hits", [])})[:12],
            "evidence_level": aggregate_evidence,
            "reasons": sorted({reason for item in updated_items for reason in item.get("reasons", [])})[:12],
            "missing_required": sorted(
                {
                    marker
                    for item in updated_items
                    for marker in item.get("missing_required", [])
                    if item.get("evidence_source") != "image_context"
                }
            )[:8],
            "material_relevant_count": sum(1 for item in material_items if item.get("relevant")),
            "image_context_relevant_count": sum(1 for item in image_items if item.get("relevant")),
        }

    def _requirement_accepts_image_context(self, requirement: dict[str, Any], label: str, query: str) -> bool:
        if requirement.get("evidence_source") == "image_context":
            return True
        label_lower = label.lower()
        if any(marker in label_lower for marker in ("что видно", "изображ", "скрин", "картин", "фото")):
            return True
        query_lower = query.lower()
        visual_only_markers = (
            "опиши",
            "описать",
            "что изображено",
            "что видно",
            "на картинке",
            "на изображении",
            "на скриншоте",
        )
        action_markers = (
            "как ",
            "настро",
            "исправ",
            "что сделать",
            "куда",
            "какое",
            "провер",
            "пример",
            "ошиб",
            "error",
            "failed",
        )
        return any(marker in query_lower for marker in visual_only_markers) and not any(
            marker in query_lower for marker in action_markers
        )

    def _image_context_hits(self, query: str, image_context: str) -> list[str]:
        haystack = image_context.lower()
        hits = [token for token in self._topic_tokens(query) if self._topic_token_in_haystack(token, haystack)]
        if not hits:
            hits = [token for token in self._tokens(image_context)[:6] if len(token) > 2]
        return hits[:12]

    def _intake_note_answer_instruction(self, sections: dict[str, str], question_tasks: list[str]) -> str:
        raw_note = sections.get("USER_NOTE") or ""
        if self._is_context_dependent_intake_note(raw_note):
            note = self._clean_intake_user_note(raw_note)
            return (
                "Пользователь просит кратко понять смысл пересланного вопроса"
                f"{': ' + note if note else ''}. Ответь как разбор намерения, а не как полный туториал: "
                "что человек спрашивает, что видно или из-за чего сомнение, и какой первый безопасный шаг. "
                "Не больше 5 коротких предложений, без заголовков и без общих troubleshooting-советов."
            )
        requirements = self._intake_note_requirements(sections, question_tasks)
        if not requirements:
            return ""
        note = str(requirements[0].get("query") or "").strip()
        return (
            "Выполнить уточнение пользователя из подписи/заметки: "
            f"{note}. Не пропускай эту часть, даже если основной пересланный вопрос содержит другую явную проблему."
        )

    def _clean_intake_user_note(self, text: str) -> str:
        cleaned = " ".join(str(text or "").strip().split())
        cleaned = re.sub(
            r"^(?:тема/контекст|пожелание к стилю ответа|задача для разбора|указание по источникам|контекстозависимая инструкция|заметка пользователя)\s*:\s*",
            "",
            cleaned,
            flags=re.IGNORECASE,
        ).strip()
        return cleaned

    def _is_context_dependent_intake_note(self, text: str) -> bool:
        lower = " ".join(str(text or "").strip().lower().split())
        if lower.startswith("контекстозависимая инструкция:"):
            return True
        cleaned = self._clean_intake_user_note(text).lower()
        context_question_prefixes = (
            "что он хотел",
            "что она хотела",
            "что они хотели",
            "что разбирают",
            "что разбирается",
            "о чем вопрос",
            "о чём вопрос",
            "что за вопрос",
            "что тут имелось",
            "что здесь имелось",
        )
        if cleaned.endswith("?") and cleaned.startswith(context_question_prefixes):
            return True
        return cleaned in {
            "что он хотел сказать?",
            "что она хотела сказать?",
            "что они хотели сказать?",
            "что тут имелось в виду?",
            "что здесь имелось в виду?",
        }

    def _is_strict_admin_question(self, text: str) -> bool:
        lower = text.lower()
        markers = (
            "когда сдать",
            "когда сдавать",
            "сдать итог",
            "сдача итог",
            "итоговый проект",
            "финальный проект",
            "диплом",
            "зачет",
            "зачёт",
            "засчитать",
            "сертификат",
            "доступ к курсу",
            "сколько модул",
            "дедлайн",
            "срок сдачи",
            "по каким дня",
            "по каким дат",
            "в какие дни",
            "когда выходят урок",
            "когда публикуют урок",
            "когда публикуются урок",
            "выходят уроки",
            "расписание урок",
            "график урок",
            "новые уроки",
            "даты урок",
            "правила курса",
            "критерии курса",
        )
        return any(marker in lower for marker in markers)

    def _aspect_requirements(self, question: str) -> list[dict[str, Any]]:
        lower = question.lower()
        aspects: list[dict[str, Any]] = []

        def add(label: str, extra_query: str, evidence_source: str = "materials") -> None:
            base_question = question if evidence_source == "image_context" else self._material_requirement_question(question)
            aspects.append(
                {
                    "label": label,
                    "query": f"{base_question}\n\nФокус: {extra_query}",
                    "evidence_source": evidence_source,
                }
            )

        if self._visual_description_requested(question):
            add(
                "Описать, что видно на изображении или скриншоте",
                "что видно на приложенном изображении, какие узлы, ошибки, настройки, подписи или важные элементы интерфейса распознаны",
                "image_context",
            )
        if any(
            marker in lower
            for marker in (
                "как правильно",
                "как отправ",
                "как перед",
                "как сохран",
                "настро",
                "исправ",
                "что сделать",
                "отправить",
                "передать",
                "сохранить",
                "записать",
                "услов",
                "фильтр",
                "if",
            )
        ):
            add("Дать практическое действие или настройку", "что именно настроить, какое условие выбрать, какие поля или значения проверить")
        if any(marker in lower for marker in ("чем ", "отлич", "разница", "роутер", "router", "switch", "filter")):
            add("Объяснить различия между сущностями", "чем отличаются IF, фильтр, роутер, switch, ветки или похожие элементы из вопроса")
        if self._asks_for_result_check(question):
            add("Показать способ проверки результата", "где смотреть execution, logs, input, output, true/false ветку, запуск нужной ноды")
        if any(marker in lower for marker in ("почему", "причин", "дубл", "дважды", "повтор")):
            add("Разобрать вероятные причины", "какие причины проверить в первую очередь и как отличить одну причину от другой")
        if any(marker in lower for marker in ("ошибк", "падает", "не найд", "failed", "error", "exception")):
            add("Разобрать ошибку и исправление", "что означает ошибка, где она возникает и какой безопасный следующий шаг")
        if any(marker in lower for marker in ("документац", "официаль", "на сайте", "актуальн", "как сейчас")):
            add("Сверить с актуальной документацией", "что говорят official docs и отличается ли это от материалов базы")
        if any(marker in lower for marker in ("пример", "приведи", "команд", "код", "sql", "json", "выражение", "expression")):
            add("Дать проверяемый пример", "короткий пример команды, выражения, SQL, JSON или настройки, если он подтвержден контекстом")
        if any(marker in lower for marker in ("сертификат", "курс прошел", "курс прошёл", "модул", "сколько модул", "доступ", "расписание", "график урок", "выходят урок", "новые уроки", "по каким дня", "в какие дни")):
            add("Ответить как на организационный вопрос курса", "не придумывать статус, дать короткий ответ или сказать, какие данные нужно проверить")
        if not self._mentions_missing_visual_context(lower) and any(marker in lower for marker in ("дз", "домаш", "задание", "что дальше", "посмотрите", "по скрин", "скриншот", "получилось")):
            add("Проверить результат студента", "сказать, выглядит ли всё нормально, какой следующий шаг, и что прислать, если данных мало")
        if any(marker in lower for marker in ("диплом", "финальн", "зачесть", "засчитать", "mvp", "выпускн", "проект")):
            add("Оценить проект или дипломную работу", "поддержать направление, но не обещать зачёт без критериев; назвать минимальный демонстрируемый результат")
        if any(marker in lower for marker in ("конфиденц", "api ключ", "api-ключ", "секрет", "персональн", "1с", "полный доступ")):
            add("Ответить про безопасность и доступы", "разделить локальное хранение и отправку модели; объяснить принцип минимальных прав")
        if any(marker in lower for marker in ("интерфейс измен", "не вижу раздел", "нет раздела", "в уроке", "как сейчас", "foundation models", "ai studio")):
            add("Сверить устаревший интерфейс с текущим", "объяснить, что могло измениться, какой раздел использовать сейчас, и что делать по шагам")
        if any(marker in lower for marker in ("cart вместо card", "опечат", "назвал", "название таблиц", "название поля")):
            add("Исправить ошибку в названии", "сказать, критично ли это; объяснить единообразие названия; дать простой путь исправления")

        if len(aspects) == 1 and len(question) < 260 and aspects[0].get("evidence_source") != "image_context":
            return []
        return aspects[:8]

    def _material_requirement_question(self, question: str) -> str:
        cleaned = self._guardrail_user_intent_text(question)
        cleaned = re.sub(r"(?im)^\s*Сообщение\s+\d+:\s*", "", cleaned).strip()
        anchors = self._compact_visual_anchors(question)
        if anchors and anchors.lower() not in cleaned.lower():
            cleaned = f"{cleaned}\n\nКонтекст экрана: {anchors}".strip()
        return cleaned or question

    def _compact_visual_anchors(self, question: str) -> str:
        lower = question.lower()
        anchors: list[str] = []

        def add(value: str) -> None:
            normalized = " ".join(value.strip().split())
            if normalized and normalized.lower() not in {item.lower() for item in anchors}:
                anchors.append(normalized)

        known_markers = (
            "n8n",
            "telegram",
            "supabase",
            "http request",
            "webhook",
            "filter",
            "router",
            "switch",
            "vector store",
            "openai",
            "gigachat",
            "google sheets",
            "airtable",
            "notion",
            "crm",
        )
        for marker in known_markers:
            if marker in lower:
                add(marker)
        if "n8n" not in {item.lower() for item in anchors} and self._looks_like_n8n_ui_question(question):
            add("n8n")
        for expression in re.findall(r"\{\{\s*[^{}]{1,80}\s*\}\}", question):
            add(expression)
        for expression in re.findall(r"\$json\.[A-Za-z_][\w.]*", question):
            add(expression)
        node_matches = re.findall(r"(?i)\b([A-Z][A-Za-z0-9 _-]{1,40})\s+(?:node|нода|узел)\b", question)
        for node_name in node_matches[:4]:
            add(f"{node_name.strip()} node")
        return ", ".join(anchors[:12])

    def _asks_for_result_check(self, question: str) -> bool:
        lower = question.lower()
        result_markers = (
            "как проверить",
            "проверить результат",
            "проверить, что",
            "убед",
            "не отправ",
            "не приходит",
            "лог",
            "logs",
            "execution",
            "executions",
            "output",
            "input",
            "true/false",
            "ветк",
        )
        if not any(marker in lower for marker in result_markers):
            return False

        source_check_markers = (
            "проверь по official docs",
            "проверь по официаль",
            "проверь по документац",
            "сверь с official docs",
            "сверь с официаль",
            "сверь с документац",
        )
        if any(marker in lower for marker in source_check_markers):
            execution_markers = (
                "как проверить",
                "проверить результат",
                "logs",
                "execution",
                "executions",
                "output",
                "input",
                "true/false",
                "ветк",
            )
            return any(marker in lower for marker in execution_markers)
        return True

    def _visual_description_requested(self, text: str) -> bool:
        lower = text.lower()
        if self._mentions_missing_visual_context(lower):
            return False
        visual_markers = ("изображ", "картин", "фото", "скрин", "скриншот", "нарис", "видно")
        task_markers = (
            "что ",
            "где ",
            "какие ",
            "напиш",
            "опиши",
            "покажи",
            "разбер",
            "посмотри",
            "объясн",
            "подроб",
            "не могу найти",
            "не вижу",
            "найти",
            "все нод",
            "все узл",
            "где находится",
        )
        if not any(marker in lower for marker in visual_markers):
            return False
        return "?" in lower or any(marker in lower for marker in task_markers)

    def _mentions_missing_visual_context(self, text: str) -> bool:
        lower = text.lower()
        if re.search(r"\b(?:нет|без|отсутств\w*)\b.{0,80}\b(?:скрин\w*|фото|изображ\w*|картин\w*)\b", lower):
            return True
        return any(
            marker in lower
            for marker in (
                "нет скрин",
                "без скрин",
                "нет фото",
                "без фото",
                "нет изображения",
                "без изображения",
                "нет картинки",
                "без картинки",
                "скрин не прилож",
                "скриншот не прилож",
            )
        )

    def _format_answer_requirements(self, requirements: list[dict[str, Any]]) -> str:
        if not requirements:
            return "1. Ответить на основной вопрос пользователя. Не пропускай явно заданные части вопроса."
        lines = []
        for index, item in enumerate(requirements, start=1):
            suffix = ""
            if item.get("strict_admin"):
                suffix = " Важно: это организационный вопрос; отвечай только при явном подтверждении в материалах или official docs."
            lines.append(f"{index}. {item['label']}{suffix}")
        lines.append(
            "Перед финальным ответом проверь, что каждый пункт закрыт. "
            "Если по пункту нет данных в материалах или official docs, прямо скажи, каких данных не хватает. "
            "По организационным вопросам курса, расписания уроков, зачёта, сроков, доступа, сертификатов и правил сдачи нельзя додумывать ответ из общих знаний."
        )
        return "\n".join(lines)

    def _load_answer_patterns(self) -> list[dict[str, Any]]:
        path = self.settings.system_prompt_path.parent / "answer_patterns.json"
        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
        except Exception:
            return []
        patterns = payload.get("patterns") if isinstance(payload, dict) else []
        return [item for item in patterns if isinstance(item, dict)]

    def _select_answer_patterns(
        self,
        question: str,
        requirements: list[dict[str, Any]],
    ) -> list[dict[str, Any]]:
        text = question.lower()
        requirement_text = " ".join(str(item.get("label") or "") for item in requirements).lower()
        haystack = f"{text}\n{requirement_text}"
        selected: list[dict[str, Any]] = []
        seen: set[str] = set()
        priority_ids = self._priority_pattern_ids(haystack)
        for pattern_id in priority_ids:
            pattern = self._answer_pattern_by_id(pattern_id)
            if pattern and pattern_id not in seen:
                selected.append(pattern)
                seen.add(pattern_id)
        for pattern in self.answer_patterns:
            pattern_id = str(pattern.get("id") or "")
            triggers = [str(item).lower() for item in pattern.get("triggers") or []]
            if (
                pattern_id
                and pattern_id not in seen
                and any(trigger and trigger in haystack for trigger in triggers)
                and not self._skip_answer_pattern_for_question(pattern_id, haystack)
            ):
                selected.append(pattern)
                seen.add(pattern_id)
            if len(selected) >= 4:
                break
        if not selected:
            for pattern in self.answer_patterns:
                if pattern.get("id") == "concept":
                    selected.append(pattern)
                    break
        return selected[:4]

    def _skip_answer_pattern_for_question(self, pattern_id: str, haystack: str) -> bool:
        technical_error = any(
            marker in haystack
            for marker in (
                "authorization failed",
                "unauthorized",
                "401",
                "nodeapierror",
                "httprequest",
                "http request",
                "execute step",
                "error",
                "failed",
            )
        )
        if pattern_id == "homework_check" and technical_error:
            return True
        if pattern_id == "outdated_interface" and technical_error:
            interface_markers = (
                "интерфейс измен",
                "не вижу раздел",
                "нет раздела",
                "как сейчас",
                "foundation models",
                "ai studio",
            )
            return not any(marker in haystack for marker in interface_markers)
        if pattern_id in {"course_admin", "thanks_or_success"} and technical_error:
            return True
        if pattern_id == "thanks_or_success" and not self._looks_like_success_message(haystack):
            return True
        return False

    def _answer_type_tags(
        self,
        question: str,
        requirements: list[dict[str, Any]],
        patterns: list[dict[str, Any]],
    ) -> list[str]:
        tags: list[str] = []

        def add(tag: str) -> None:
            if tag and tag not in tags:
                tags.append(tag)

        for pattern in patterns:
            pattern_id = str(pattern.get("id") or "").strip()
            if pattern_id:
                add(pattern_id)

        lower = question.lower()
        if len(requirements) > 1:
            add("compound")
        if any(item.get("strict_admin") for item in requirements):
            add("strict_admin")
        if self._should_verify_with_official_docs(question):
            add("official_docs_candidate")
        if self._question_is_actionable(question):
            add("practical")
        for tag in self._universal_intent_tags(question, requirements):
            add(tag)
        if any(
            marker in lower
            for marker in (
                "sql",
                "json",
                "api",
                "webhook",
                "вебхук",
                "docker",
                "докер",
                "команд",
                "терминал",
                "supabase",
                "pgvector",
                "match_documents",
                "vector store",
                "rpc",
            )
        ):
            add("technical")
        if not tags:
            add("general")
        priority = (
            "requires_sources",
            "general_knowledge_allowed",
            "admin_policy",
            "source_check",
            "error_debug",
            "how_to",
            "comparison",
            "definition",
        )
        ordered = [tag for tag in priority if tag in tags]
        ordered.extend(tag for tag in tags if tag not in ordered)
        return ordered[:10]

    def _universal_intent_tags(self, question: str, requirements: list[dict[str, Any]]) -> list[str]:
        lower = question.lower()
        tags: list[str] = []

        def add(tag: str) -> None:
            if tag not in tags:
                tags.append(tag)

        if len(requirements) > 1:
            add("multi_question")
        if self._looks_like_followup(question):
            add("followup")
        if self._visual_description_requested(question) or "[image_context]" in lower:
            add("visual_intake")
        if any(marker in lower for marker in ("чем ", "отлич", "разница", "сравни", "vs", "versus")):
            add("comparison")
        if any(marker in lower for marker in ("что такое", "что значит", "объясни", "расскажи", "define", "definition")):
            add("definition")
        if any(marker in lower for marker in ("как сделать", "как настро", "как исправ", "что сделать", "пошаг", "инструкц", "установ")):
            add("how_to")
        if any(marker in lower for marker in ("ошиб", "error", "failed", "exception", "unauthorized", "не работает", "падает")):
            add("error_debug")
        if any(marker in lower for marker in ("кратко", "резюм", "summary", "выжимк", "перескажи")):
            add("summary")
        if any(item.get("strict_admin") for item in requirements) or self._is_strict_admin_question(question):
            add("admin_policy")
        if any(marker in lower for marker in ("документац", "official docs", "официаль", "актуальн", "как сейчас")):
            add("source_check")
        if self._requires_source_grounding(question):
            add("requires_sources")
        elif self._can_answer_from_general_knowledge(question):
            add("general_knowledge_allowed")
        return tags

    def _requires_source_grounding(self, question: str) -> bool:
        lower = question.lower()
        if self._is_strict_admin_question(question):
            return True
        if any(marker in lower for marker in ("в курсе", "по курсу", "в уроке", "по уроку", "по материал", "в документ", "в базе", "домаш", "дз", "задание")):
            return True
        if any(marker in lower for marker in ("api", "webhook", "вебхук", "endpoint", "токен", "ключ", "credentials", "credential", "oauth", "auth", "crm", "документац", "официаль", "sql", "json", "docker", "npm", "npx", "ошиб", "error", "failed", "exception")):
            return True
        if self._should_verify_with_official_docs(question):
            return True
        return False

    def _can_answer_from_general_knowledge(self, question: str) -> bool:
        lower = question.lower()
        if self._requires_source_grounding(question):
            return False
        general_markers = (
            "сколько",
            "кто ",
            "где ",
            "когда ",
            "что такое",
            "что значит",
            "почему",
            "объясни",
            "расскажи",
            "переведи",
        )
        return "?" in lower or any(marker in lower for marker in general_markers)

    def _format_answer_patterns(self, patterns: list[dict[str, Any]]) -> str:
        if not patterns:
            return (
                "Тип не определен. Ответ должен быть коротким, применимым и проверяемым: "
                "что сделать, почему это важно и как понять, что результат достигнут."
            )
        lines: list[str] = []
        for index, pattern in enumerate(patterns, start=1):
            title = pattern.get("title") or pattern.get("id") or "pattern"
            required_parts = [str(item) for item in pattern.get("required_parts") or []]
            quality_rules = [str(item) for item in pattern.get("quality_rules") or []]
            lines.append(f"{index}. {title}")
            if required_parts:
                lines.append("Обязательные части: " + "; ".join(required_parts[:4]) + ".")
            if quality_rules:
                lines.append("Правила качества: " + "; ".join(quality_rules[:3]) + ".")
        lines.append(
            "Если вопрос просит настроить, исправить или проверить, начни с конкретного действия. "
            "Ответ должен быть коротким, но не пропускать действие, проверку результата и важные условия."
        )
        return "\n".join(lines)

    def _answer_pattern_by_id(self, pattern_id: str) -> dict[str, Any] | None:
        for pattern in self.answer_patterns:
            if pattern.get("id") == pattern_id:
                return pattern
        return None

    def _priority_pattern_ids(self, text: str) -> list[str]:
        priorities: list[str] = []

        def add(pattern_id: str) -> None:
            if pattern_id not in priorities:
                priorities.append(pattern_id)

        if self._looks_like_success_message(text):
            add("thanks_or_success")
        if any(marker in text for marker in ("сертификат", "курс прошел", "курс прошёл", "сколько модул", "доступ")):
            add("course_admin")
        if not self._mentions_missing_visual_context(text) and any(marker in text for marker in ("дз", "домаш", "задание", "посмотрите", "по скрин", "что дальше")):
            add("homework_check")
        if any(marker in text for marker in ("диплом", "финальн", "зачесть", "засчитать", "mvp", "выпускн")):
            add("project_or_diploma")
        if any(marker in text for marker in ("конфиденц", "api ключ", "api-ключ", "секрет", "персональн", "1с", "полный доступ")):
            add("security_privacy")
        if any(marker in text for marker in ("интерфейс измен", "не вижу раздел", "нет раздела", "foundation models", "ai studio", "как сейчас")):
            add("outdated_interface")
        if any(marker in text for marker in ("cart вместо card", "опечат", "название таблиц", "название поля")):
            add("naming_mistake")
        if self._looks_like_service_unreachable(text):
            add("server_not_opening")
        return priorities

    def _looks_like_success_message(self, text: str) -> bool:
        lower = text.lower()
        if len(lower) >= 220:
            return False
        negative_markers = (
            "не работает",
            "не получилось",
            "не исправил",
            "не исправила",
            "не сделал",
            "не сделала",
            "не отправ",
            "не приходит",
            "не запуска",
            "ошибка",
            "error",
            "failed",
        )
        if any(marker in lower for marker in negative_markers):
            return False
        return any(marker in lower for marker in ("спасибо", "получилось", "работает", "исправил", "исправила"))

    def _coverage_terms(self, text: str) -> list[str]:
        terms = list(self._important_phrases(text))
        lower = text.lower()
        synonym_groups = [
            (("роутер", "router", "switch"), ["роутер", "router", "switch", "ветк", "маршрут"]),
            (("if", "фильтр", "filter", "услов"), ["if", "фильтр", "filter", "услов", "true", "false"]),
            (("execution", "executions", "лог", "logs", "output"), ["execution", "executions", "лог", "output", "input", "запуск"]),
            (("бюджет", "budget", "0", "ноль", "не пуст"), ["бюджет", "budget", "0", "ноль", "не пуст", "больше"]),
            (("ошибка", "error", "failed", "exception"), ["ошибка", "error", "failed", "exception"]),
            (("webhook", "вебхук"), ["webhook", "вебхук"]),
            (("yoomoney", "юмани", "юmoney"), ["yoomoney", "yoo money", "юmoney", "юмани", "ю мани"]),
            (("yookassa", "юкасс", "юkassa"), ["yookassa", "yoo kassa", "юkassa", "юкасса", "ю касса"]),
            (("match_documents", "vector store"), ["match_documents", "vector store", "supabase", "pgvector", "embedding"]),
        ]
        if self._looks_like_n8n_ui_question(text):
            terms.extend(["n8n", "workflow", "webhook", "execute workflow", "production url", "publish", "опубликовать"])
        for markers, synonyms in synonym_groups:
            if any(marker in lower for marker in markers):
                terms.extend(synonyms)
        terms.extend(token for token in self._tokens(text)[:12] if len(token) > 2 or token.isdigit())
        unique: list[str] = []
        seen: set[str] = set()
        for term in terms:
            normalized = term.lower().strip()
            if not normalized or normalized in seen:
                continue
            seen.add(normalized)
            unique.append(normalized)
            if len(unique) >= 18:
                break
        return unique

    def _requirement_coverage(self, requirements: list[dict[str, Any]], matches: list[dict[str, Any]]) -> list[dict[str, Any]]:
        if not requirements:
            return []
        haystacks = []
        for item in (matches or [])[: max(self.settings.rag_match_count, 8)]:
            metadata = item.get("metadata") or {}
            haystacks.append(
                f"{item.get('filename') or ''}\n{metadata.get('course') or ''}\n{item.get('content') or ''}".lower()
            )
        result = []
        for requirement in requirements:
            terms = requirement.get("terms") or self._coverage_terms(str(requirement.get("query") or requirement.get("label") or ""))
            hits = 0
            for term in terms:
                if any(term in haystack for haystack in haystacks):
                    hits += 1
            covered = hits >= 2 or (len(terms) <= 2 and hits >= 1)
            result.append(
                {
                    "label": requirement.get("label"),
                    "hits": hits,
                    "terms": terms[:10],
                    "covered": covered,
                }
            )
        return result

    def _uncovered_requirements(
        self,
        requirements: list[dict[str, Any]],
        matches: list[dict[str, Any]],
    ) -> list[dict[str, Any]]:
        coverage = self._requirement_coverage(requirements, matches)
        uncovered_labels = {str(item.get("label")) for item in coverage if not item.get("covered")}
        return [item for item in requirements if str(item.get("label")) in uncovered_labels]

    async def _improve_requirement_coverage(
        self,
        telegram_user_id: int,
        matches: list[dict[str, Any]],
        requirements: list[dict[str, Any]],
        course: str | None,
        search_queries: list[str],
        generation_metadata: dict[str, Any] | None = None,
    ) -> list[dict[str, Any]]:
        uncovered = self._uncovered_requirements(requirements, matches)
        if not uncovered:
            return matches

        extra_queries = []
        for requirement in uncovered[:4]:
            query = str(requirement.get("query") or requirement.get("label") or "").strip()
            if query:
                extra_queries.append(query)
        if not extra_queries:
            return matches

        for query in extra_queries:
            normalized = " ".join(query.split())
            if normalized and normalized not in search_queries:
                search_queries.append(normalized)

        extra_matches = await self._search_chunks_for_queries(telegram_user_id, extra_queries, course, generation_metadata)
        if course and not extra_matches:
            extra_matches = await self._search_chunks_for_queries(telegram_user_id, extra_queries, None, generation_metadata)
        combined = self._rerank_matches("\n".join([item["query"] for item in requirements]), [*matches, *extra_matches])
        return self._diversify_matches_by_query(combined)

    async def _retrieve_per_question(
        self,
        telegram_user_id: int,
        requirements: list[dict[str, Any]],
        course: str | None,
        reranker_provider: str | None = None,
        reranker_model: str | None = None,
        reranker_fallback_models: list[str] | None = None,
        generation_metadata: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        all_queries: list[str] = []
        all_raw_matches: list[dict[str, Any]] = []
        all_filtered_matches: list[dict[str, Any]] = []
        items: list[dict[str, Any]] = []
        per_question: list[dict[str, Any]] = []
        seen_matches: set[str] = set()

        for index, requirement in enumerate(requirements, start=1):
            query = str(requirement.get("query") or requirement.get("label") or "").strip()
            if not query:
                continue
            queries = self._requirement_search_queries(query, course)
            all_queries.extend(queries)
            raw_matches = await self._search_chunks_for_queries(telegram_user_id, queries, course, generation_metadata)
            if course and not raw_matches:
                raw_matches = await self._search_chunks_for_queries(telegram_user_id, queries, None, generation_metadata)

            reranked = self._rerank_matches(query, raw_matches)
            reranked = self._diversify_matches_by_query(reranked)
            reranked = self._limit_unique_matches(
                reranked,
                max(self.settings.rag_candidate_count, self.settings.rag_match_count * 3),
            )
            reranked = self._expand_with_neighbor_chunks(reranked, telegram_user_id, course)
            reranked = self._rerank_matches(query, reranked)
            reranked = self._diversify_matches_by_query(reranked)
            reranked = self._limit_unique_matches(
                reranked,
                max(self.settings.rag_candidate_count, self.settings.rag_match_count * 3),
            )
            self._remember_debug_matches(generation_metadata, "after_local_rerank", reranked)
            sub_confidence = self._rag_confidence(reranked)
            sub_confidence_level = self._rag_confidence_level(sub_confidence, reranked)
            if self._should_use_llm_reranker(sub_confidence_level, reranker_provider, query):
                reranked = await self._llm_rerank_matches(
                    question=self._reranker_question(query, [requirement]),
                    matches=reranked,
                    provider=reranker_provider,
                    model=reranker_model,
                    fallback_models=reranker_fallback_models,
                    generation_metadata=generation_metadata,
                )
                self._remember_debug_matches(generation_metadata, "after_llm_rerank", reranked)

            relevance = self._source_relevance_for_requirements(query, [requirement], reranked)
            filtered = relevance.get("filtered_matches") if relevance.get("filtered_matches") is not None else []
            if not relevance.get("relevant"):
                filtered = []

            all_raw_matches.extend(reranked)
            for match in filtered:
                match_id = self._match_identity(match)
                if match_id in seen_matches:
                    continue
                seen_matches.add(match_id)
                all_filtered_matches.append(match)

            item = {
                "index": index,
                "label": requirement.get("label"),
                "query": query[:300],
                "strict_admin": bool(requirement.get("strict_admin")),
                "relevant": relevance.get("relevant"),
                "score": relevance.get("score"),
                "hits": relevance.get("hits") or [],
                "missing_required": relevance.get("missing_required") or [],
                "covered_anchor_terms": relevance.get("covered_anchor_terms") or [],
                "missing_anchor_terms": relevance.get("missing_anchor_terms") or relevance.get("missing_required") or [],
                "covered_symptom_terms": relevance.get("covered_symptom_terms") or [],
                "missing_symptom_terms": relevance.get("missing_symptom_terms") or [],
                "exact_terms": relevance.get("exact_terms") or [],
                "covered_exact_terms": relevance.get("covered_exact_terms") or [],
                "missing_exact_terms": relevance.get("missing_exact_terms") or [],
                "evidence_level": relevance.get("evidence_level") or "none",
                "support_tier": relevance.get("support_tier") or "none",
                "decision": relevance.get("decision") or ("accepted" if relevance.get("relevant") else "rejected"),
                "reasons": relevance.get("reasons") or [],
                "evidence": relevance.get("evidence") or {},
                "raw_matches": len(reranked),
                "kept_matches": len(filtered),
            }
            items.append(item)
            per_question.append(
                {
                    "index": index,
                    "label": requirement.get("label"),
                    "queries": queries,
                    "raw_matches": len(reranked),
                    "kept_matches": len(filtered),
                    "evidence_level": item["evidence_level"],
                    "relevant": bool(item["relevant"]),
                    "reasons": item["reasons"],
                }
            )

        all_filtered_matches = self._rerank_matches(
            "\n".join(str(item.get("query") or item.get("label") or "") for item in requirements),
            all_filtered_matches,
        )
        self._remember_debug_matches(generation_metadata, "final_context_matches", all_filtered_matches)
        relevant_count = sum(1 for item in items if item.get("relevant"))
        score = round(relevant_count / max(len(items), 1), 4) if items else 0.0
        source_relevance = {
            "relevant": relevant_count > 0,
            "score": score,
            "hits": sorted({hit for item in items for hit in item.get("hits", [])})[:12],
            "exact_terms": sorted({term for item in items for term in item.get("exact_terms", [])})[:12],
            "covered_exact_terms": sorted({term for item in items for term in item.get("covered_exact_terms", [])})[:12],
            "missing_exact_terms": sorted({term for item in items for term in item.get("missing_exact_terms", [])})[:12],
            "covered_anchor_terms": sorted({term for item in items for term in item.get("covered_anchor_terms", [])})[:12],
            "missing_anchor_terms": sorted({term for item in items for term in item.get("missing_anchor_terms", [])})[:12],
            "covered_symptom_terms": sorted({term for item in items for term in item.get("covered_symptom_terms", [])})[:12],
            "missing_symptom_terms": sorted({term for item in items for term in item.get("missing_symptom_terms", [])})[:12],
            "tokens": [],
            "items": items,
            "evidence_level": self._aggregate_evidence_level(items),
            "support_tier": self._aggregate_support_tier(items),
            "reasons": sorted({reason for item in items for reason in item.get("reasons", [])})[:12],
            "filtered_matches": all_filtered_matches,
            "discarded_count": max(len(all_raw_matches) - len(all_filtered_matches), 0),
            "discarded_preview": self._discarded_match_preview(all_raw_matches, all_filtered_matches),
        }
        confidence = self._rag_confidence(all_filtered_matches)
        return {
            "matches": all_filtered_matches,
            "source_relevance": source_relevance,
            "search_queries": self._unique_texts(all_queries)[: max(8, len(requirements) * 3)],
            "per_question": per_question,
            "preliminary_confidence": confidence,
            "preliminary_confidence_level": self._rag_confidence_level(confidence, all_filtered_matches),
        }

    def _limit_unique_matches(self, matches: list[dict[str, Any]], limit: int) -> list[dict[str, Any]]:
        if limit <= 0:
            return matches
        limited: list[dict[str, Any]] = []
        seen: set[str] = set()
        for item in matches:
            identity = self._match_identity(item)
            if identity in seen:
                continue
            seen.add(identity)
            limited.append(item)
            if len(limited) >= limit:
                break
        return limited

    def _requirement_search_queries(self, query: str, course: str | None) -> list[str]:
        candidates = [query]
        alias_query = self._spelling_alias_query(query)
        if alias_query:
            candidates.append(f"{query}\nНормализованные термины: {alias_query}")
            candidates.append(alias_query)
        phrases = self._search_phrase_query(query)
        if phrases:
            candidates.append(phrases)
        tokens = " ".join(self._tokens(query)[:40])
        if tokens:
            candidates.append(tokens)
        if course:
            candidates.append(f"{course} {query}")
        return self._unique_texts(candidates)[:4]

    def _spelling_alias_query(self, text: str) -> str:
        lower = str(text or "").lower()
        compact = re.sub(r"[\s/_-]+", "", lower)
        aliases: list[str] = []
        for variants, canonical_terms in SPELLING_ALIAS_GROUPS:
            if self._text_has_spelling_variant(lower, compact, variants):
                aliases.extend(canonical_terms)
        return " ".join(self._unique_texts(aliases))[:300]

    def _text_has_spelling_variant(self, lower: str, compact: str, variants: tuple[str, ...]) -> bool:
        for variant in variants:
            variant_lower = variant.lower()
            if len(variant_lower) <= 3:
                if re.search(rf"(?<![a-zа-яё0-9_]){re.escape(variant_lower)}(?![a-zа-яё0-9_])", lower):
                    return True
                continue
            normalized_variant = re.sub(r"[\s/_-]+", "", variant_lower)
            if variant_lower in lower or normalized_variant in compact:
                return True
        return False

    def _search_phrase_query(self, text: str) -> str:
        broad_standalone = {"n8n", "supabase"}
        phrases = [phrase for phrase in self._important_phrases(text) if phrase not in broad_standalone]
        return " ".join(phrases)

    def _unique_texts(self, values: list[str]) -> list[str]:
        unique: list[str] = []
        seen: set[str] = set()
        for value in values:
            normalized = " ".join(str(value or "").split())
            if not normalized or normalized.lower() in seen:
                continue
            seen.add(normalized.lower())
            unique.append(normalized)
        return unique

    def _reranker_question(self, question: str, requirements: list[dict[str, Any]]) -> str:
        if not requirements:
            return question
        requirement_text = "\n".join(f"- {item['label']}" for item in requirements)
        return f"{question}\n\nОбязательные пункты, которые должны быть покрыты источниками:\n{requirement_text}"

    def _resolve_followup_tasks(self, tasks: list[str]) -> list[str]:
        resolved: list[str] = []
        last_specific = ""
        for task in tasks:
            lower = task.lower().strip()
            if self._looks_like_followup(task) and last_specific:
                resolved.append(f"{task} Считай, что это продолжение предыдущего вопроса: {last_specific}")
                continue
            enriched = self._enrich_known_question(task)
            resolved.append(enriched)
            if not self._looks_like_followup(task):
                last_specific = task
        return resolved

    def _enrich_known_question(self, question: str) -> str:
        lower = question.lower()
        if self._looks_like_n8n_ui_question(question) and "n8n" not in lower:
            return (
                f"{question}\n"
                "Контекст для поиска: это похоже на вопрос по интерфейсу n8n. "
                "Ищи по n8n, workflow, webhook, Execute workflow, Production URL, Publish/Опубликовать, Test URL и Executions."
            )
        if "debug rag" in lower or "/debug_last" in lower:
            return (
                f"{question}\n"
                "Важное правило для ответа: Debug RAG и /debug_last относятся к этому Telegram-боту. "
                "Не описывай n8n Executions. Нужно сказать, что в /debug_last видно: блок «Официальная документация», URL найденных official docs страниц, флаг official_docs_used в metadata, поисковые запросы и топ чанков."
            )
        if "match_documents" in lower or "match documents" in lower:
            return (
                f"{question}\n"
                "Важное правило для ответа: match_documents не является встроенной функцией Supabase. "
                "Это RPC-функция, которую создают вручную под конкретную таблицу документов, поле контента, metadata и размерность embedding. "
                "Если даёшь SQL, обязательно оговори, что имена таблиц, полей и vector(N) нужно заменить под проект."
            )
        if self.is_inventory_question(question):
            return f"{question}\nВ смешанном запросе не перечисляй материалы по случайным чанкам; предложи команду /materials для полного списка."
        return question

    def _looks_like_n8n_ui_question(self, question: str) -> bool:
        text = question.lower()
        markers = (
            "execute workflow",
            "execute step",
            "production url",
            "test url",
            "publish",
            "опубликовать",
            "активация",
            "активировать",
            "executions",
            "webhook",
            "send a text message",
            "send message",
            "node has issues",
            "problem in node",
            "bad request",
        )
        hits = sum(1 for marker in markers if marker in text)
        if hits >= 2:
            return True
        if "production url" in text and any(marker in text for marker in ("workflow", "рабочий процесс", "процесс", "сценар", "верси", "рабоч")):
            return True
        if "test url" in text and any(marker in text for marker in ("workflow", "рабочий процесс", "процесс", "сценар", "верси", "рабоч")):
            return True
        return "webhook" in text and ("workflow" in text or "production url" in text)

    def _looks_like_followup(self, question: str) -> bool:
        text = question.strip().lower()
        if self._looks_like_n8n_ui_question(question):
            return False
        if len(text) <= 80:
            if text.startswith(("или ", "а если ", "а ", "и если ")):
                return True
            if text.startswith(("как ", "что ", "почему ", "когда ", "куда ", "можно ли ", "надо ли ", "нужно ли ")):
                explicit_followups = ("как это", "что с этим", "что делать")
                return text.startswith(explicit_followups)
            followup_words = (
                "а ",
                "это",
                "его",
                "ее",
                "её",
                "тут",
                "там",
                "так",
                "такое",
                "этот",
                "эта",
                "эти",
                "исправить",
                "почему",
                "что с этим",
                "как это",
                "что делать",
            )
            return any(re.search(rf"(^|\s){re.escape(word.strip())}(\s|$)", text) for word in followup_words)
        return False

    async def _search_chunks_for_queries(
        self,
        telegram_user_id: int,
        queries: list[str],
        course: str | None,
        generation_metadata: dict[str, Any] | None = None,
    ) -> list[dict[str, Any]]:
        matches: list[dict[str, Any]] = []
        for query_index, query in enumerate(queries or [], start=1):
            search_text = self._embedding_search_text(query, course)
            embedding_started = time.perf_counter()
            query_embedding = await self.embeddings.embed(search_text)
            self._add_stage_timing(generation_metadata, "embedding", embedding_started)
            rag_started = time.perf_counter()
            query_matches = self._match_chunks(
                query_embedding,
                telegram_user_id,
                course,
                self._keyword_search_text(query, course),
            )
            query_matches.extend(self._literal_keyword_matches(query, telegram_user_id, course))
            self._add_stage_timing(generation_metadata, "rag", rag_started)
            for item in query_matches:
                item["search_query_index"] = query_index
                item["search_query"] = query[:240]
            self._remember_debug_matches(generation_metadata, "raw_before_rerank", query_matches)
            matches.extend(query_matches)
        return matches

    def _diversify_matches_by_query(self, matches: list[dict[str, Any]]) -> list[dict[str, Any]]:
        if not matches:
            return matches
        grouped: dict[int, list[dict[str, Any]]] = {}
        for item in matches:
            try:
                query_index = int(item.get("search_query_index") or 0)
            except (TypeError, ValueError):
                query_index = 0
            if query_index <= 0:
                continue
            grouped.setdefault(query_index, []).append(item)

        if len(grouped) < 2:
            return matches

        selected = []
        seen = set()
        per_query = 2 if len(grouped) <= 4 else 1
        for query_index in sorted(grouped):
            for item in sorted(grouped[query_index], key=lambda row: float(row.get("rerank_score") or 0), reverse=True)[:per_query]:
                item_id = str(item.get("id") or f"{item.get('filename')}:{item.get('chunk_index')}")
                if item_id in seen:
                    continue
                seen.add(item_id)
                item["diversity_boost"] = 0.05
                item["rerank_score"] = float(item.get("rerank_score") or 0) + 0.05
                selected.append(item)

        for item in matches:
            item_id = str(item.get("id") or f"{item.get('filename')}:{item.get('chunk_index')}")
            if item_id in seen:
                continue
            seen.add(item_id)
            selected.append(item)
        return selected

    def _literal_keyword_matches(self, question: str, telegram_user_id: int, course: str | None) -> list[dict[str, Any]]:
        exact_terms = self._extract_exact_terms(question)
        phrases = self._important_phrases(question)
        literal_terms = self._unique_texts(
            [
                *[term for term in exact_terms if self._is_specific_exact_term(term)],
                *exact_terms,
                *phrases,
            ]
        )
        literal_terms = sorted(literal_terms, key=lambda term: (self._is_specific_exact_term(term), len(term)), reverse=True)
        if not literal_terms:
            return []

        matches: list[dict[str, Any]] = []
        seen: set[str] = set()
        searchable_columns = (
            "content",
            "filename",
            "document_key",
            "metadata->>course",
            "metadata->>chunk_heading",
        )
        for phrase in literal_terms[:12]:
            for column in searchable_columns:
                path = (
                    "/rest/v1/chunks?"
                    "select=id,document_id,content,filename,file_type,chunk_index,document_key,metadata"
                    f"&workspace_id=eq.{quote(self._workspace_id())}"
                    "&is_active=eq.true"
                    f"&{quote(column, safe='')}=ilike.*{quote(phrase)}*"
                    "&order=chunk_index.asc"
                    "&limit=6"
                )
                if course:
                    path += f"&{quote('metadata->>course', safe='')}=eq.{quote(course)}"
                try:
                    rows = self.supabase.request("GET", path) or []
                except Exception:
                    continue
                for row in rows:
                    row_id = str(row.get("id") or f"{row.get('filename')}:{row.get('chunk_index')}")
                    if row_id in seen:
                        continue
                    seen.add(row_id)
                    row["similarity"] = max(float(row.get("similarity") or 0), 0.5)
                    row["text_rank"] = max(float(row.get("text_rank") or 0), 0.5)
                    row["literal_term"] = phrase
                    row["literal_column"] = column
                    row["search_source"] = "literal"
                    matches.append(row)
        return matches

    def _expand_with_neighbor_chunks(
        self,
        matches: list[dict[str, Any]],
        telegram_user_id: int,
        course: str | None,
    ) -> list[dict[str, Any]]:
        expanded = list(matches or [])
        seen = {str(item.get("id") or f"{item.get('filename')}:{item.get('chunk_index')}") for item in expanded}
        for item in (matches or [])[: self.settings.rag_match_count]:
            document_id = item.get("document_id")
            chunk_index = item.get("chunk_index")
            if not document_id or chunk_index is None:
                continue
            try:
                center = int(chunk_index)
            except (TypeError, ValueError):
                continue
            for neighbor_index in (center - 1, center + 1):
                if neighbor_index < 0:
                    continue
                path = (
                    "/rest/v1/chunks?"
                    "select=id,document_id,content,filename,file_type,chunk_index,metadata"
                    f"&workspace_id=eq.{quote(self._workspace_id())}"
                    "&is_active=eq.true"
                    f"&document_id=eq.{quote(str(document_id))}"
                    f"&chunk_index=eq.{neighbor_index}"
                    "&limit=1"
                )
                if course:
                    path += f"&{quote('metadata->>course', safe='')}=eq.{quote(course)}"
                try:
                    rows = self.supabase.request("GET", path) or []
                except Exception:
                    continue
                for row in rows:
                    row_id = str(row.get("id") or f"{row.get('filename')}:{row.get('chunk_index')}")
                    if row_id in seen:
                        continue
                    seen.add(row_id)
                    row["similarity"] = max(float(item.get("similarity") or 0) - 0.05, 0.2)
                    row["text_rank"] = float(item.get("text_rank") or 0) * 0.5
                    row["search_source"] = "neighbor"
                    expanded.append(row)
        return expanded

    def _format_context(self, matches: list[dict[str, Any]]) -> str:
        parts = []
        total = 0
        for index, item in enumerate((matches or [])[: self.settings.rag_match_count], start=1):
            content = item.get("content", "")
            filename = item.get("filename", "unknown")
            chunk_index = item.get("chunk_index")
            metadata = item.get("metadata") or {}
            course = metadata.get("course")
            similarity = item.get("similarity", 0)
            keyword_score = item.get("keyword_score") or item.get("text_rank") or 0
            actionability_score = item.get("actionability_score") or 0
            exact_score = item.get("exact_score") or 0
            rerank_score = item.get("rerank_score") or similarity
            source = f"{filename}, course={course}" if course else filename
            chunk_label = f", chunk={chunk_index}" if chunk_index is not None else ""
            block = (
                f"[source {index}: {source}{chunk_label}, vector={similarity:.3f}, "
                f"keywords={float(keyword_score):.3f}, exact={float(exact_score):.3f}, action={float(actionability_score):.3f}, "
                f"score={float(rerank_score):.3f}]\n{content}"
            )
            if total + len(block) > self.settings.max_context_chars:
                break
            parts.append(block)
            total += len(block)
        return "\n\n---\n\n".join(parts)

    def _document_summary(self, text: str) -> str:
        lines = []
        for raw_line in text.splitlines():
            line = " ".join(raw_line.strip().split())
            if len(line) < 30:
                continue
            if line.startswith("[image"):
                continue
            lines.append(line)
            if len(" ".join(lines)) > 700:
                break
        summary = " ".join(lines)[:900].strip()
        return summary or text[:900].strip()

    def _document_keywords(self, text: str, filename: str) -> list[str]:
        stopwords = {
            "это",
            "как",
            "что",
            "для",
            "или",
            "при",
            "если",
            "по",
            "на",
            "из",
            "в",
            "и",
            "а",
            "the",
            "and",
            "for",
            "with",
            "from",
            "this",
            "that",
        }
        words = [token for token in self._tokens(f"{filename}\n{text[:80000]}") if token not in stopwords and len(token) > 2]
        counts = Counter(words)
        return [word for word, _ in counts.most_common(24)]

    def _tokens(self, text: str) -> list[str]:
        stopwords = {
            "что",
            "как",
            "где",
            "или",
            "для",
            "это",
            "если",
            "при",
            "под",
            "над",
            "the",
            "and",
            "for",
            "with",
            "this",
            "that",
            "from",
            "you",
            "are",
        }
        seen = set()
        tokens = []
        for match in TOKEN_RE.finditer(text.lower()):
            token = match.group(0).strip(".-")
            if not token:
                continue
            if len(token) < 2 and not token.isdigit():
                continue
            if token in stopwords or token in seen:
                continue
            seen.add(token)
            tokens.append(token)
        return tokens

    def _important_phrases(self, text: str) -> list[str]:
        normalized = " ".join(text.lower().split())
        phrase_candidates = [
            "не пустое",
            "не пустой",
            "не пустая",
            "пустое",
            "больше",
            "меньше",
            "бюджет",
            "условие",
            "условия",
            "фильтр",
            "фильтры",
            "роутер",
            "задержка",
            "лог",
            "логи",
            "ошибка",
            "ошибки",
            "дубль",
            "дубли",
            "повтор",
            "повторы",
            "идемпотент",
            "сделка",
            "сделки",
            "ноль",
            "валид",
            "albato",
            "n8n",
            "supabase",
            "vector store",
            "supabase vector store",
            "match_documents",
            "match documents",
            "pgvector",
            "error workflow",
            "execute workflow on error",
            "retry",
            "notification_sent",
            "send message",
            "execution",
            "executions",
            "http request",
            "authorization failed",
            "unauthorized",
            "credentials",
            "if",
            "switch",
            "budget",
            "execute workflow",
            "execute step",
            "production url",
            "test url",
            "publish",
            "опубликовать",
        ]
        phrases = [phrase for phrase in phrase_candidates if phrase in normalized]
        tokens = self._tokens(text)
        for token in tokens:
            if token.isdigit() and self._searchable_numeric_token(text, token):
                phrases.append(token)
        seen = set()
        result = []
        for phrase in phrases:
            if phrase in seen:
                continue
            seen.add(phrase)
            result.append(phrase)
        for term in self._extract_exact_terms(text):
            normalized_term = term.lower()
            if normalized_term in seen:
                continue
            if len(result) >= 18:
                break
            seen.add(normalized_term)
            result.append(term)
        return result

    def _extract_exact_terms(self, question: str) -> list[str]:
        text = self._strip_vision_failure_noise(self._guardrail_user_intent_text(question) or question)
        if not text:
            return []
        lower = text.lower()
        terms: list[str] = []

        def add(value: str) -> None:
            normalized = self._normalize_exact_term(value)
            if not normalized:
                return
            if not self._looks_like_searchable_exact_term(normalized):
                return
            if normalized.lower() in {item.lower() for item in terms}:
                return
            terms.append(normalized)

        for quoted in re.findall(r"[`\"'«“]([^`\"'»”]{2,120})[`\"'»”]", text):
            add(quoted)

        for expression in re.findall(r"\{\{\s*[^{}]{2,120}\s*\}\}", text):
            add(expression)
            for variable in re.findall(r"\$[A-Za-z_][A-Za-z0-9_]*(?:\.[A-Za-z_][A-Za-z0-9_-]*)+", expression):
                add(variable)

        for variable in re.findall(r"\$[A-Za-z_][A-Za-z0-9_]*(?:\.[A-Za-z_][A-Za-z0-9_-]*)+", text):
            add(variable)

        for url_or_path in re.findall(r"https?://[^\s<>()\"']+|(?<!\w)/(?:api|webhook|hooks|v\d+|rest|rpc|quickpay)[A-Za-z0-9_./:?=&%-]*", text):
            add(url_or_path.rstrip(".,;:)]}"))

        for command in re.findall(
            r"\b(?:docker\s+(?:ps|logs|inspect|compose|run)|ufw|iptables|security\s+group)\b",
            text,
            flags=re.IGNORECASE,
        ):
            add(command)

        for mapping in re.findall(r"(?<!\w)-p\s+\d{2,5}:\d{2,5}\b|\b\d{2,5}:\d{2,5}\b", text, flags=re.IGNORECASE):
            add(mapping)

        for host_port in re.findall(r"\b(?:localhost|127\.0\.0\.1|0\.0\.0\.0):\d{2,5}\b", text, flags=re.IGNORECASE):
            add(host_port)

        for code in re.findall(r"(?<![\w.])\d{3,6}(?![\w.])", text):
            if len(code) >= 4 or re.search(rf"(?i)(?:http|status|статус|код|error|ошибка|unauthorized|authorization)[^\n]{{0,40}}\b{re.escape(code)}\b", text):
                add(code)

        for function_name in re.findall(r"\b([A-Za-z_][A-Za-z0-9_]{2,})\s*\(", text):
            if function_name.lower() not in {"if", "for", "while", "print", "return"}:
                add(function_name)

        for token in re.findall(r"\b[A-Z][A-Z0-9_]{2,}\b", text):
            add(token)

        for token in re.findall(r"\b[A-Za-zА-Яа-яЁё0-9]+[._/-][A-Za-zА-Яа-яЁё0-9._/-]{1,}\b", text):
            add(token)

        for phrase in self._exact_ui_required_markers(text):
            add(phrase)

        node_patterns = (
            r"\b([A-Za-z][A-Za-z0-9]*(?:[\s/_-]+[A-Za-z0-9]+){0,4}\s+(?:Trigger|Node|Request|Store|Loader|Switch|Filter|Credentials?|Webhook|Model))\b",
            r"\b((?:HTTP|Telegram|Supabase|OpenAI|Default|Manual|Schedule|Code|AI|Chat|Vector)[\s/_-]+[A-Za-z0-9]+(?:[\s/_-]+[A-Za-z0-9]+){0,3})\b",
        )
        for pattern in node_patterns:
            for match in re.finditer(pattern, text, flags=re.IGNORECASE):
                add(match.group(1))

        service_terms = {
            "n8n",
            "н8н",
            "supabase",
            "openrouter",
            "gigachat",
            "гигачат",
            "yoomoney",
            "юmoney",
            "юмани",
            "yookassa",
            "юkassa",
            "юкасса",
            "robokassa",
            "робокасса",
            "tilda",
            "тильда",
            "claude code",
            "openai",
            "ollama",
        }
        compact_lower = re.sub(r"[\s/_-]+", "", lower)
        for service in service_terms:
            compact_service = re.sub(r"[\s/_-]+", "", service.lower())
            if service.lower() in lower or compact_service in compact_lower:
                add(service)

        return self._unique_texts(terms)[:24]

    def _normalize_exact_term(self, value: str) -> str:
        normalized = " ".join(str(value or "").strip().split())
        if normalized.startswith("{{") and normalized.endswith("}}"):
            normalized = "{{ " + normalized[2:-2].strip() + " }}"
            return normalized[:140]
        normalized = normalized.strip("`\"'«»“”.,;:()[]{}")
        if (
            "_" not in normalized
            and "." not in normalized
            and "/" not in normalized
            and re.fullmatch(r"[A-Za-zА-Яа-яЁё0-9]+(?:[\s/-]+[A-Za-zА-Яа-яЁё0-9]+){1,5}", normalized)
        ):
            normalized = re.sub(r"[\s/_-]+", " ", normalized)
        return normalized[:140]

    def _looks_like_searchable_exact_term(self, term: str) -> bool:
        lower = term.lower().strip()
        if len(lower) < 2:
            return False
        if lower.startswith(
            (
                "how to ",
                "what to ",
                "where to ",
                "when to ",
                "как ",
                "что ",
                "где ",
                "куда ",
                "когда ",
                "почему ",
            )
        ):
            return False
        generic = {
            "error",
            "ошибка",
            "node",
            "нода",
            "узел",
            "workflow",
            "json",
            "api",
            "http",
            "true",
            "false",
            "message",
            "сообщение",
            "вопрос",
        }
        if lower in generic:
            return False
        if re.fullmatch(r"\d{1,2}", lower):
            return False
        if any(char in lower for char in ("_", ".", "/", "$", "{", "}", "-")):
            return True
        if re.fullmatch(r"\d{3,6}", lower):
            return True
        if lower in {"n8n", "н8н"}:
            return True
        return len(lower) >= 4 and (
            " " in lower
            or any(char.isupper() for char in term)
            or lower
            in {
                "supabase",
                "openrouter",
                "gigachat",
                "гигачат",
                "yoomoney",
                "юmoney",
                "юмани",
                "yookassa",
                "юkassa",
                "юкасса",
                "robokassa",
                "робокасса",
                "tilda",
                "тильда",
                "openai",
                "ollama",
            }
        )

    def _exact_term_variants(self, term: str) -> tuple[str, ...]:
        lower = term.lower().strip()
        variants = {lower}
        normalized_space = re.sub(r"[\s/_-]+", " ", lower).strip()
        compact = re.sub(r"[\s/_-]+", "", lower)
        if normalized_space:
            variants.add(normalized_space)
        if compact:
            variants.add(compact)
        for alias_variants, canonical_terms in SPELLING_ALIAS_GROUPS:
            if lower in alias_variants or normalized_space in alias_variants or compact in {re.sub(r"[\s/_-]+", "", item) for item in alias_variants}:
                variants.update(item.lower() for item in alias_variants)
                variants.update(item.lower() for item in canonical_terms)
        special = {
            "http request": ("http request", "httprequest", "n8n-nodes-base.httprequest"),
            "supabase vector store": (
                "supabase vector store",
                "vector store supabase",
                "vectorstoresupabase",
                "n8n-nodes-langchain.vectorstoresupabase",
            ),
            "telegram trigger": ("telegram trigger", "telegramtrigger", "n8n-nodes-base.telegramtrigger"),
            "match documents": ("match_documents", "match documents"),
            "match_documents": ("match_documents", "match documents"),
        }
        for key, values in special.items():
            if lower == key or normalized_space == key:
                variants.update(values)
        return tuple(sorted(variants, key=len, reverse=True))

    def _exact_term_in_text(self, term: str, text: str) -> bool:
        if not term or not text:
            return False
        lower_text = text.lower()
        normalized_text = re.sub(r"[\s/_-]+", " ", lower_text)
        compact_text = re.sub(r"[\s/_-]+", "", lower_text)
        for variant in self._exact_term_variants(term):
            variant_lower = variant.lower().strip()
            if not variant_lower:
                continue
            normalized_variant = re.sub(r"[\s/_-]+", " ", variant_lower)
            compact_variant = re.sub(r"[\s/_-]+", "", variant_lower)
            if variant_lower in lower_text or normalized_variant in normalized_text or compact_variant in compact_text:
                return True
        return False

    def _is_specific_exact_term(self, term: str) -> bool:
        lower = term.lower().strip()
        broad_services = {
            "n8n",
            "н8н",
            "supabase",
            "openrouter",
            "gigachat",
            "гигачат",
            "openai",
            "ollama",
            "tilda",
            "тильда",
        }
        if lower in broad_services:
            return False
        if re.fullmatch(r"\d{3,6}", lower):
            return True
        return bool(
            any(marker in lower for marker in ("_", ".", "/", "$", "{", "}", "-"))
            or " " in lower
            or lower in {"yoomoney", "юmoney", "юмани", "yookassa", "юkassa", "юкасса", "robokassa", "робокасса"}
        )

    def _match_search_text(self, item: dict[str, Any]) -> str:
        metadata = item.get("metadata") or {}
        metadata_parts = [
            metadata.get("course"),
            metadata.get("document_key"),
            metadata.get("material_key"),
            metadata.get("chunk_heading"),
            metadata.get("chunk_section"),
        ]
        keywords = metadata.get("chunk_keywords")
        if isinstance(keywords, list):
            metadata_parts.extend(str(value) for value in keywords[:24])
        return "\n".join(
            str(value or "")
            for value in (
                item.get("filename"),
                item.get("document_key"),
                *metadata_parts,
                item.get("content"),
            )
        )

    def _exact_terms_coverage(self, question: str, matches: list[dict[str, Any]]) -> dict[str, Any]:
        terms = self._extract_exact_terms(question)
        classification = self._classify_question_terms(question=question, search_question=question)
        term_roles = {
            str(item.get("term") or "").lower(): item
            for item in classification.get("exact_term_details", [])
            if item.get("term")
        }
        haystack = "\n".join(self._match_search_text(item) for item in (matches or [])[:5])
        covered = [term for term in terms if self._exact_term_in_text(term, haystack)]
        missing = [term for term in terms if term not in covered]
        specific = [
            term
            for term in terms
            if self._is_specific_exact_term(term)
            and term_roles.get(term.lower(), {}).get("is_required_for_strong_evidence", True)
        ]
        covered_specific = [term for term in specific if term in covered]
        missing_specific = [term for term in specific if term not in covered_specific]
        symptom_terms = classification.get("symptom_terms") or []
        environment_terms = classification.get("environment_terms") or []
        score = round(len(covered_specific) / max(len(specific), 1), 4) if specific else 0.0
        return {
            "terms": terms[:16],
            "term_roles": classification,
            "specific_terms": specific[:12],
            "covered": covered[:12],
            "missing": missing[:12],
            "covered_symptom_terms": [term for term in symptom_terms if self._exact_term_in_text(term, haystack)][:12],
            "missing_symptom_terms": [term for term in symptom_terms if not self._exact_term_in_text(term, haystack)][:12],
            "covered_environment_terms": [term for term in environment_terms if self._exact_term_in_text(term, haystack)][:12],
            "missing_environment_terms": [term for term in environment_terms if not self._exact_term_in_text(term, haystack)][:12],
            "covered_specific": covered_specific[:12],
            "missing_specific": missing_specific[:12],
            "score": score,
        }

    def _classify_question_terms(
        self,
        question: str,
        search_question: str | None = None,
        intake_sections: dict[str, str] | None = None,
        attachments: list[dict[str, Any]] | None = None,
    ) -> dict[str, Any]:
        text = "\n".join(
            part
            for part in (
                self._strip_vision_failure_noise(question or ""),
                self._strip_vision_failure_noise(search_question or ""),
                (intake_sections or {}).get("FORWARDED_MESSAGES") or "",
                (intake_sections or {}).get("IMAGE_CONTEXT") or "",
                self._format_attachment_history(attachments or [], limit=1200),
            )
            if part
        )
        lower = text.lower()
        exact_terms = self._extract_exact_terms(text)
        anchor_terms: list[str] = []
        symptom_terms: list[str] = []
        environment_terms: list[str] = []

        def add(target: list[str], value: str) -> None:
            normalized = " ".join(str(value or "").strip().strip(".,;:").split())
            if normalized and normalized.lower() not in {item.lower() for item in target}:
                target.append(normalized)

        anchor_groups = (
            ("n8n", "н8н"),
            ("supabase vector store", "vector store", "match_documents", "match documents", "pgvector", "rpc"),
            ("http request", "httprequest", "n8n-nodes-base.httprequest"),
            ("telegram trigger", "telegram node", "telegram"),
            ("webhook", "вебхук"),
            ("docker", "докер"),
            ("dokploy",),
            ("filter", "фильтр", "if"),
            ("router", "роутер", "switch"),
            ("yoomoney", "юmoney", "юмани"),
            ("yookassa", "юkassa", "юкасса"),
            ("robokassa", "робокасс"),
            ("tilda", "тильд", "тилд"),
            ("claude code", "клод код", "код клод"),
            ("openrouter",),
            ("gigachat", "гигачат", "гига чат"),
            ("ollama", "оллама"),
        )
        for variants in anchor_groups:
            matched = next((variant for variant in variants if variant in lower), None)
            if matched:
                add(anchor_terms, variants[0])

        if any(marker in lower for marker in ("установ", "install")):
            add(anchor_terms, "установка")
        if "сервер" in lower or "server" in lower:
            add(anchor_terms, "сервер")
        if "workflow" in lower or "воркфлоу" in lower or "сценар" in lower:
            add(anchor_terms, "workflow")

        for port in re.findall(r"(?<![\d.])(?:localhost|127\.0\.0\.1|0\.0\.0\.0)?\:?(5678|[1-9]\d{3,4})(?![\d.])", text, flags=re.IGNORECASE):
            if port in {"42804"} or re.fullmatch(r"42\d{3}", port):
                continue
            if port == "5678" and any(marker in lower for marker in ("n8n", "н8н", "docker", "докер", "сервер", "server")):
                add(anchor_terms, port)
            else:
                add(environment_terms, port)

        symptom_patterns = (
            r"\bERR_[A-Z0-9_]+\b",
            r"\b(?:authorization failed|unauthorized|bad gateway|forbidden|not found|timeout|connection refused)\b",
            r"\b(?:40[0134]|42P\d{2}|42804|50[0234])\b",
        )
        for pattern in symptom_patterns:
            for match in re.findall(pattern, text, flags=re.IGNORECASE):
                add(symptom_terms, match)
        for marker in (
            "не открывается",
            "не работает",
            "не проходит",
            "не запускается",
            "не отправляет",
            "не приходит",
            "падает",
            "ошибка",
            "соединение отвергнуто",
        ):
            if marker in lower:
                add(symptom_terms, marker)

        for match in re.findall(r"\b\d{1,3}(?:\.\d{1,3}){3}(?::\d{2,5})?\b", text):
            add(environment_terms, match)
        for marker in (
            "vpn выключен",
            "vpn",
            "впн",
            "браузер",
            "browser",
            "vps",
            "ubuntu",
            "прокси",
            "proxy",
            "локально",
            "на сервере",
        ):
            if marker in lower:
                add(environment_terms, marker)

        exact_details: list[dict[str, Any]] = []
        for term in exact_terms:
            role = self._classify_exact_term_role(term, lower, anchor_terms, symptom_terms, environment_terms)
            specificity = self._term_specificity(term, role)
            exact_details.append(
                {
                    "term": term,
                    "type": "exact",
                    "role": role,
                    "specificity": specificity,
                    "is_required_for_strong_evidence": role == "anchor" and specificity >= 0.55,
                }
            )
            if role == "anchor":
                add(anchor_terms, term)
            elif role == "symptom":
                add(symptom_terms, term)
            elif role == "environment":
                add(environment_terms, term)

        required_anchor_terms = [
            item["term"]
            for item in exact_details
            if item.get("role") == "anchor" and item.get("is_required_for_strong_evidence")
        ]
        for anchor in anchor_terms:
            if anchor.lower() in {"n8n", "match_documents", "http request", "supabase vector store", "webhook", "5678"}:
                add(required_anchor_terms, anchor)

        return {
            "anchor_terms": self._unique_texts(anchor_terms)[:18],
            "symptom_terms": self._unique_texts(symptom_terms)[:18],
            "environment_terms": self._unique_texts(environment_terms)[:18],
            "exact_terms": exact_terms[:18],
            "exact_term_details": exact_details[:18],
            "required_anchor_terms": self._unique_texts(required_anchor_terms)[:12],
        }

    def _classify_exact_term_role(
        self,
        term: str,
        lower_text: str,
        anchor_terms: list[str],
        symptom_terms: list[str],
        environment_terms: list[str],
    ) -> str:
        lower = term.lower().strip()
        if re.fullmatch(r"https?://(?:\d{1,3}(?:\.\d{1,3}){3}|localhost|127\.0\.0\.1|0\.0\.0\.0)(?::\d{2,5})?(?:/.*)?", lower):
            return "environment"
        if any(self._exact_term_in_text(term, existing) for existing in environment_terms):
            return "environment"
        if re.fullmatch(r"\d{1,3}(?:\.\d{1,3}){3}(?::\d{2,5})?", lower):
            return "environment"
        if lower in {"vpn", "впн", "browser", "браузер", "proxy", "прокси", "ubuntu", "vps"}:
            return "environment"
        if lower in {"telegram actions", "actions"}:
            return "context"
        if re.fullmatch(r"(?:40[0134]|42p\d{2}|42804|50[0234])", lower):
            if any(
                marker in lower_text
                for marker in (
                    "http request",
                    "httprequest",
                    "match_documents",
                    "rpc",
                    "sql",
                    "postgres",
                    "supabase vector store",
                    "function result type",
                    "integer",
                    "bigint",
                    "column 1",
                    "structure of query",
                )
            ):
                return "anchor"
            return "symptom"
        if any(self._exact_term_in_text(term, existing) for existing in symptom_terms):
            return "symptom"
        if re.fullmatch(r"err_[a-z0-9_]+", lower):
            return "symptom"
        if any(marker in lower for marker in ("unauthorized", "authorization failed", "bad gateway", "timeout", "connection refused")):
            return "symptom"
        if lower == "5678" and any(marker in lower_text for marker in ("n8n", "docker", "докер", "сервер", "server")):
            return "anchor"
        if "/" in lower and any(marker in lower for marker in ("router", "switch", "filter", "if")):
            return "context"
        if any(self._exact_term_in_text(term, existing) for existing in anchor_terms):
            return "anchor"
        if any(marker in lower for marker in ("request", "store", "trigger", "webhook", "match_documents", "$json", "{{", "/", "_", ".")):
            return "anchor"
        return "anchor" if self._is_specific_exact_term(term) else "context"

    def _term_specificity(self, term: str, role: str) -> float:
        lower = term.lower().strip()
        if role in {"symptom", "environment"}:
            return 0.25
        if lower in {"n8n", "н8н", "docker", "докер", "сервер", "установка", "workflow"}:
            return 0.45
        if re.fullmatch(r"\d{3,6}", lower):
            return 0.7
        if any(marker in lower for marker in ("_", ".", "/", "$", "{", "}", "request", "store", "trigger", "webhook")):
            return 0.9
        if " " in lower:
            return 0.75
        return 0.6

    def _supporting_quote_for_question(self, question: str, content: str, max_chars: int = 260) -> str:
        text = " ".join(str(content or "").split())
        if not text:
            return ""
        classification = self._classify_question_terms(question=question, search_question=question)
        anchor_terms = [term for term in classification.get("required_anchor_terms") or [] if str(term).strip()]
        strict_quote = self._requires_source_grounding(question) or self._question_is_actionable(question) or bool(anchor_terms)
        terms = [
            *anchor_terms,
            *[term for term in self._extract_exact_terms(question) if self._is_specific_exact_term(term)],
            *self._important_phrases(question),
        ]
        sentences = re.split(r"(?<=[.!?])\s+|\n+", text)
        for term in self._unique_texts(terms)[:16]:
            for sentence in sentences:
                if self._exact_term_in_text(term, sentence):
                    return sentence[:max_chars].strip()
        if strict_quote:
            return ""
        for sentence in sentences:
            cleaned = sentence.strip()
            if len(cleaned) >= 30:
                return cleaned[:max_chars]
        return text[:max_chars]

    def _searchable_numeric_token(self, text: str, token: str) -> bool:
        if not token.isdigit():
            return False
        if len(token) >= 3:
            return True
        lower = text.lower()
        if token == "0":
            return any(
                marker in lower
                for marker in (
                    "> 0",
                    "больше 0",
                    "равно 0",
                    "ноль",
                    "нул",
                    "zero",
                    "пуст",
                    "услов",
                    "фильтр",
                )
            )
        return bool(re.search(rf"(?i)\b(?:код|error|ошибка|статус|status|http)\s+{re.escape(token)}\b", text))

    def _keyword_score(self, query_tokens: set[str], content: str, filename: str, metadata: dict[str, Any]) -> float:
        if not query_tokens:
            return 0.0
        haystack = "\n".join(
            str(value or "")
            for value in (
                filename,
                metadata.get("course"),
                metadata.get("document_key"),
                metadata.get("chunk_heading"),
                metadata.get("chunk_section"),
                " ".join(str(item) for item in (metadata.get("chunk_keywords") or [])[:24])
                if isinstance(metadata.get("chunk_keywords"), list)
                else "",
                content,
            )
        ).lower()
        hits = sum(1 for token in query_tokens if token in haystack)
        return hits / max(len(query_tokens), 1)

    def _source_relevance(self, question: str, matches: list[dict[str, Any]]) -> dict[str, Any]:
        if not matches:
            return {"relevant": False, "score": 0.0, "hits": [], "tokens": []}

        tokens = self._topic_tokens(question)
        exact_question_terms = self._extract_exact_terms(question)
        if not tokens and not exact_question_terms:
            return {"relevant": False, "score": 0.0, "hits": [], "tokens": []}

        haystack_parts = []
        for item in matches[:5]:
            haystack_parts.append(self._match_search_text(item).lower())
        haystack = "\n".join(haystack_parts)
        hits = [token for token in tokens if self._topic_token_in_haystack(token, haystack)]
        exact_hit_count = len(hits)
        token_score = exact_hit_count / max(min(len(tokens), 12), 1)
        exact_coverage = self._exact_terms_coverage(question, matches)
        term_classification = exact_coverage.get("term_roles") or self._classify_question_terms(question=question, search_question=question)
        exact_score = float(exact_coverage.get("score") or 0.0)
        best_keyword = max((float(item.get("keyword_score") or 0) for item in matches[:5]), default=0.0)
        best_phrase = max((float(item.get("phrase_score") or 0) for item in matches[:5]), default=0.0)
        best_action = max((float(item.get("actionability_score") or 0) for item in matches[:5]), default=0.0)
        score = round(max(token_score, best_keyword, best_phrase * 0.9, best_action * 0.55, exact_score * 0.95), 4)

        required_markers = self._required_topic_markers(question, term_classification)
        missing_required = [marker for marker in required_markers if not self._required_marker_in_haystack(marker, haystack)]
        covered_anchor_terms = [marker for marker in required_markers if marker not in missing_required]
        symptom_terms = list(term_classification.get("symptom_terms") or [])
        environment_terms = list(term_classification.get("environment_terms") or [])
        covered_symptom_terms = [term for term in symptom_terms if self._exact_term_in_text(term, haystack)]
        covered_environment_terms = [term for term in environment_terms if self._exact_term_in_text(term, haystack)]
        has_required = not missing_required
        is_actionable = self._question_is_actionable(question)
        requires_exact_support = self._requires_source_grounding(question) or is_actionable
        has_specific_exact_terms = bool(exact_coverage.get("specific_terms"))
        has_exact_support = not has_specific_exact_terms or bool(exact_coverage.get("covered_specific"))
        min_token_hits = 1 if required_markers or best_phrase >= 0.24 else min(2, len(tokens))
        has_topic_overlap = exact_hit_count >= min_token_hits or best_phrase >= 0.24 or (has_exact_support and exact_score >= 0.34)
        has_practical_evidence = not is_actionable or best_action >= 0.25 or best_phrase >= 0.24 or exact_hit_count >= 2
        if is_actionable and has_exact_support and exact_score >= 0.5 and best_action >= 0.12:
            has_practical_evidence = True
        if requires_exact_support and has_specific_exact_terms and not has_exact_support:
            has_topic_overlap = False
            has_practical_evidence = False
        numeric_hint = self._numeric_zero_condition_hint(question)
        if numeric_hint:
            _, expression = numeric_hint
            if self._haystack_has_numeric_zero_condition(haystack, expression):
                has_topic_overlap = True
                has_practical_evidence = True
                hits = sorted({*hits, expression, "0"})
                score = max(score, 0.72)
            else:
                has_topic_overlap = False
                has_practical_evidence = False
                if expression not in missing_required:
                    missing_required.append(expression)
            has_required = not missing_required
        has_meaningful_hit = has_topic_overlap and has_practical_evidence
        exact_gate_ok = not (requires_exact_support and has_specific_exact_terms) or has_exact_support
        relevant = has_required and exact_gate_ok and has_meaningful_hit and (
            score >= 0.22 or exact_hit_count >= 3 or best_phrase >= 0.24 or exact_score >= 0.5
        )
        partial_but_useful = (
            not relevant
            and has_required
            and has_topic_overlap
            and has_practical_evidence
            and not (requires_exact_support and has_specific_exact_terms and not has_exact_support)
            and (score >= 0.16 or exact_hit_count >= 1 or best_phrase >= 0.18 or best_action >= 0.2)
        )
        if partial_but_useful:
            relevant = True
        evidence_level = self._source_evidence_level(
            relevant=relevant,
            has_required=has_required,
            has_topic_overlap=has_topic_overlap,
            has_practical_evidence=has_practical_evidence,
            score=score,
            exact_hit_count=exact_hit_count,
            best_phrase=best_phrase,
            exact_score=exact_score,
            requires_exact_support=requires_exact_support,
            has_specific_exact_terms=has_specific_exact_terms,
            partial_but_useful=partial_but_useful,
        )
        support_tier = self._source_support_tier(evidence_level, partial_but_useful)
        reasons = self._source_relevance_reasons(
            relevant=relevant,
            evidence_level=evidence_level,
            has_required=has_required,
            has_topic_overlap=has_topic_overlap,
            has_practical_evidence=has_practical_evidence,
            score=score,
            exact_hit_count=exact_hit_count,
            missing_required=missing_required,
            is_actionable=is_actionable,
            exact_score=exact_score,
            requires_exact_support=requires_exact_support,
            has_specific_exact_terms=has_specific_exact_terms,
            has_exact_support=has_exact_support,
            partial_but_useful=partial_but_useful,
        )
        return {
            "relevant": relevant,
            "score": score,
            "hits": hits[:12],
            "tokens": tokens[:12],
            "missing_required": missing_required[:8],
            "covered_anchor_terms": covered_anchor_terms[:12],
            "missing_anchor_terms": missing_required[:8],
            "covered_symptom_terms": covered_symptom_terms[:12],
            "missing_symptom_terms": [term for term in symptom_terms if term not in covered_symptom_terms][:12],
            "covered_environment_terms": covered_environment_terms[:12],
            "missing_environment_terms": [term for term in environment_terms if term not in covered_environment_terms][:12],
            "exact_terms": exact_coverage.get("terms") or [],
            "covered_exact_terms": exact_coverage.get("covered") or [],
            "missing_exact_terms": exact_coverage.get("missing") or [],
            "evidence_level": evidence_level,
            "support_tier": support_tier,
            "decision": "accepted" if relevant else "rejected",
            "reasons": reasons,
            "evidence": {
                "topic_overlap": has_topic_overlap,
                "practical": has_practical_evidence,
                "actionability": round(best_action, 4),
                "phrase": round(best_phrase, 4),
                "exact": {
                    "score": round(exact_score, 4),
                    "terms": exact_coverage.get("terms") or [],
                    "specific_terms": exact_coverage.get("specific_terms") or [],
                    "covered_specific": exact_coverage.get("covered_specific") or [],
                    "missing_specific": exact_coverage.get("missing_specific") or [],
                },
                "term_roles": term_classification,
                "covered_anchor_terms": covered_anchor_terms[:12],
                "missing_anchor_terms": missing_required[:8],
                "covered_symptom_terms": covered_symptom_terms[:12],
                "covered_environment_terms": covered_environment_terms[:12],
                "partial_but_useful": partial_but_useful,
                "support_tier": support_tier,
                "min_token_hits": min_token_hits,
            },
        }

    def _required_marker_in_haystack(self, marker: str, haystack: str) -> bool:
        if self._topic_token_in_haystack(marker, haystack):
            return True
        lower = str(marker or "").lower().strip()
        synonym_groups = {
            "webhook": ("webhook", "вебхук"),
            "вебхук": ("webhook", "вебхук"),
            "filter": ("filter", "фильтр", "if"),
            "фильтр": ("filter", "фильтр", "if"),
            "router": ("router", "роутер", "switch"),
            "роутер": ("router", "роутер", "switch"),
            "switch": ("router", "роутер", "switch"),
            "yoomoney": ("yoomoney", "yoo money", "юmoney", "юмани", "ю мани"),
            "юmoney": ("yoomoney", "yoo money", "юmoney", "юмани", "ю мани"),
            "юмани": ("yoomoney", "yoo money", "юmoney", "юмани", "ю мани"),
            "yookassa": ("yookassa", "yoo kassa", "юkassa", "юкасса", "ю касса"),
            "юкасса": ("yookassa", "yoo kassa", "юkassa", "юкасса", "ю касса"),
            "telegram trigger": ("telegram trigger", "telegramtrigger", "n8n-nodes-base.telegramtrigger"),
            "http request": ("http request", "httprequest", "n8n-nodes-base.httprequest"),
            "supabase vector store": (
                "supabase vector store",
                "vector store supabase",
                "vectorstoresupabase",
                "n8n-nodes-langchain.vectorstoresupabase",
            ),
        }
        variants = synonym_groups.get(lower, ())
        return any(self._topic_token_in_haystack(variant, haystack) for variant in variants)

    def _source_evidence_level(
        self,
        *,
        relevant: bool,
        has_required: bool,
        has_topic_overlap: bool,
        has_practical_evidence: bool,
        score: float,
        exact_hit_count: int,
        best_phrase: float,
        exact_score: float = 0.0,
        requires_exact_support: bool = False,
        has_specific_exact_terms: bool = False,
        partial_but_useful: bool = False,
    ) -> str:
        if requires_exact_support and has_specific_exact_terms and exact_score <= 0.0:
            return "none"
        if relevant and (score >= 0.6 or exact_hit_count >= 4 or best_phrase >= 0.35 or exact_score >= 0.67):
            return "strong"
        if partial_but_useful:
            return "partial"
        if requires_exact_support and relevant and has_required and has_topic_overlap and has_practical_evidence:
            return "partial"
        if has_required and has_topic_overlap and has_practical_evidence and (score >= 0.16 or exact_hit_count >= 1 or best_phrase >= 0.18):
            return "weak"
        return "none"

    def _source_support_tier(self, evidence_level: str, partial_but_useful: bool = False) -> str:
        if evidence_level == "strong":
            return "material_strong"
        if evidence_level == "partial" or partial_but_useful:
            return "material_partial_but_useful"
        if evidence_level == "weak":
            return "material_weak"
        return "none"

    def _source_relevance_reasons(
        self,
        *,
        relevant: bool,
        evidence_level: str,
        has_required: bool,
        has_topic_overlap: bool,
        has_practical_evidence: bool,
        score: float,
        exact_hit_count: int,
        missing_required: list[str],
        is_actionable: bool,
        exact_score: float = 0.0,
        requires_exact_support: bool = False,
        has_specific_exact_terms: bool = False,
        has_exact_support: bool = True,
        partial_but_useful: bool = False,
    ) -> list[str]:
        reasons: list[str] = []
        if partial_but_useful:
            reasons.append("material_partial_but_useful")
        elif relevant:
            reasons.append(f"{evidence_level}_evidence")
        else:
            reasons.append("not_enough_evidence")
        if not has_required:
            reasons.append("missing_required:" + ",".join(missing_required[:4]))
        if not has_topic_overlap:
            reasons.append("low_topic_overlap")
        if is_actionable and not has_practical_evidence:
            reasons.append("no_practical_evidence")
        if requires_exact_support and has_specific_exact_terms and not has_exact_support:
            reasons.append("no_exact_term_support")
        elif has_specific_exact_terms:
            reasons.append(f"exact_score:{round(exact_score, 2)}")
        if score < 0.22 and exact_hit_count < 3:
            reasons.append("score_below_threshold")
        return reasons[:8]

    def _is_budget_condition_question(self, text: str) -> bool:
        lower = text.lower()
        has_budget = "бюджет" in lower or "budget" in lower
        has_zero = self._has_standalone_zero(lower)
        has_condition = any(marker in lower for marker in ("не пуст", "больше", "> 0", "услов", "фильтр", "провер"))
        return has_budget and has_zero and has_condition

    def _has_standalone_zero(self, text: str) -> bool:
        lower = str(text or "").lower()
        return bool(re.search(r"(?<![\w.])0(?![\w.])", lower) or "ноль" in lower or "нул" in lower)

    def _haystack_has_budget_condition(self, text: str) -> bool:
        lower = text.lower()
        if not ("бюджет" in lower or "budget" in lower):
            return False
        return any(marker in lower for marker in ("> 0", "больше 0", "больше нуля", "положительный бюджет"))

    def _haystack_has_numeric_zero_condition(self, text: str, expression: str) -> bool:
        lower = text.lower()
        compact = re.sub(r"\s+", "", lower)
        expression_lower = expression.lower()
        compact_expression = re.sub(r"\s+", "", expression_lower)
        field_name = expression_lower.split(">", 1)[0].strip()
        if compact_expression in compact:
            return True
        if field_name in {"поле", "числовое поле"}:
            return False
        return field_name in lower and any(
            marker in lower
            for marker in (
                "больше 0",
                "больше нуля",
                "положительное",
                "положительный",
                "positive",
                "> 0",
            )
        )

    def _apply_unsupported_answer_guardrail(
        self,
        answer: str,
        question: str,
        source_relevance: dict[str, Any],
        has_official_docs: bool,
    ) -> str:
        if has_official_docs or source_relevance.get("relevant"):
            return answer
        numeric_hint = self._numeric_zero_condition_hint(question)
        if numeric_hint:
            field_label, expression = numeric_hint
            return (
                f"В материалах сейчас нет точного фрагмента по этой настройке, но для числового поля «{field_label}» безопасная логика такая: "
                f"замените проверку «не пустое» на явное сравнение больше нуля: `{expression}`.\n\n"
                "Почему так: значение 0 не пустое, поэтому обычная проверка заполненности его пропускает. "
                "Сравнение больше нуля отсекает 0 и пропускает только положительное числовое значение.\n\n"
                "Проверить можно на тестовой записи со значением 0: откройте лог выполнения или Execution, посмотрите результат условия. "
                "Он должен быть `false`, а ветка отправки уведомления не должна запускаться. Потом проверьте запись со значением больше 0 — она должна пройти в `true`."
            )
        if self._is_unsupported_concrete_workflow_question(question):
            intro = self._missing_source_intro(question, "instruction")
            return (
                f"{intro}, поэтому не буду придумывать конкретные URL, поля, подписи, параметры API или настройки нод.\n\n"
                "Чтобы ответить точно, пришлите материал по этой связке, JSON workflow, скрин настроек, текст ошибки или ссылку на документацию. "
                "Тогда можно будет проверить конкретные входные данные, авторизацию, подписи, статусы и место, где сценарий ломается.\n\n"
                "Пока безопасный общий план такой: определить событие, которое запускает процесс; проверить входящие данные; отдельно проверить авторизацию; выполнить нужное действие; посмотреть лог тестового запуска."
            )
        if self._requires_source_grounding(question):
            intro = self._missing_source_intro(question, "information")
            if self._is_strict_admin_question(question):
                return (
                    f"{intro}\n\n"
                    "Без явного источника я не буду придумывать правила курса, сроки, доступ, зачёт, количество попыток, сертификаты или условия сдачи.\n\n"
                    "Пришлите материал курса, сообщение администратора, скрин из личного кабинета или ссылку на документ с правилами. "
                    "Тогда можно будет ответить точно и отделить подтверждённое от того, что нужно уточнить у куратора."
                )
            return (
                f"{intro}\n\n"
                "Без источника я не буду придумывать точные параметры, поля, URL, токены, правила авторизации или порядок настройки.\n\n"
                "Пришлите документацию, скрин настроек, JSON workflow, текст ошибки или лог выполнения. "
                "Тогда можно будет дать точные шаги и проверить результат."
            )
        if self._question_is_actionable(question):
            intro = self._missing_source_intro(question, "fragment")
            return (
                f"{intro}\n\n"
                "Чтобы не гадать, пришлите скрин настроек, текст ошибки, workflow/json, лог выполнения или кусок материала, на который нужно опереться. "
                "После этого можно будет дать точные шаги и проверить результат.\n\n"
                "Пока можно идти безопасно: сначала определить, на каком шаге возникает проблема, затем посмотреть входные данные и output этого шага, после этого менять только одну настройку и снова запускать тест."
            )
        return answer

    def _missing_source_intro(self, question: str, kind: str) -> str:
        subject = self._compact_missing_source_subject(question)
        if kind == "instruction":
            if subject:
                return f"В загруженной базе сейчас нет точной инструкции по вопросу: «{subject}»"
            return "В загруженной базе сейчас нет точной инструкции под этот сценарий"
        if kind == "information":
            if subject:
                return f"В загруженной базе сейчас нет точной информации по вопросу: «{subject}»."
            return "В загруженной базе сейчас нет точной информации по этому вопросу."
        if subject:
            return f"В загруженной базе сейчас нет точного фрагмента по вопросу: «{subject}»."
        return "В загруженной базе сейчас нет точного фрагмента, который подтверждает ответ по этому вопросу."

    def _compact_missing_source_subject(self, question: str) -> str:
        text = re.sub(r"\[image_context\].*?\[/image_context\]", "скриншот", question, flags=re.IGNORECASE | re.DOTALL)
        text = re.sub(r"(?im)^переслано от.*$", " ", text)
        text = re.sub(r"(?im)^#\S+", " ", text)
        text = re.sub(r"\s+", " ", text).strip(" \t\r\n:;,.")
        if not text:
            return ""
        max_chars = 180
        if len(text) <= max_chars:
            return text
        shortened = text[:max_chars].rsplit(" ", 1)[0].strip(" ,.;:")
        return f"{shortened or text[:max_chars].rstrip(' ,.;:')}..."

    def _should_discard_weak_required_sources(
        self,
        question: str,
        source_relevance: dict[str, Any],
        has_official_docs: bool,
    ) -> bool:
        if has_official_docs:
            return False
        if not self._requires_source_grounding(question):
            return False
        if not source_relevance.get("relevant"):
            return False
        return source_relevance.get("evidence_level") != "strong"

    def _discard_weak_required_source_relevance(self, source_relevance: dict[str, Any]) -> dict[str, Any]:
        updated = dict(source_relevance or {})
        reasons = list(updated.get("reasons") or [])
        if "weak_required_sources_discarded" not in reasons:
            reasons.append("weak_required_sources_discarded")
        updated["relevant"] = False
        updated["evidence_level"] = "none"
        updated["decision"] = "rejected"
        updated["reasons"] = reasons[:8]
        updated["filtered_matches"] = []
        if updated.get("items"):
            items = []
            for item in updated.get("items") or []:
                item_copy = dict(item)
                if item_copy.get("evidence_level") != "strong":
                    item_copy["relevant"] = False
                    item_copy["evidence_level"] = "none"
                    item_reasons = list(item_copy.get("reasons") or [])
                    if "weak_required_sources_discarded" not in item_reasons:
                        item_reasons.append("weak_required_sources_discarded")
                    item_copy["reasons"] = item_reasons[:8]
                items.append(item_copy)
            updated["items"] = items
        return updated

    def _numeric_zero_condition_hint(self, text: str) -> tuple[str, str] | None:
        cleaned_text = self._strip_vision_failure_noise(text)
        lower = cleaned_text.lower()
        has_zero = self._has_standalone_zero(lower)
        asks_condition = any(marker in lower for marker in ("не пуст", "not empty", "пустое", "услов", "фильтр", "больше", "> 0"))
        if not (has_zero and asks_condition):
            return None
        field_candidates = (
            ("бюджет", "Бюджет", "budget"),
            ("budget", "budget", "budget"),
            ("сумм", "Сумма", "amount"),
            ("amount", "amount", "amount"),
            ("цен", "Цена", "price"),
            ("price", "price", "price"),
            ("колич", "Количество", "quantity"),
            ("quantity", "quantity", "quantity"),
        )
        for marker, label, field_name in field_candidates:
            if marker in lower:
                return label, f"{field_name} > 0"
        field_match = re.search(
            r"(?i)\bполе\s+([a-zA-Z_][\w.-]{1,40})\s+(?:равно|=|со\s+значением|приходит\s+как)\s*0\b",
            cleaned_text,
        )
        if field_match:
            field_name = field_match.group(1).strip(" ._-")
            blocked_fields = {"hash", "sha1_hash", "sign", "signature", "token", "id", "url"}
            if field_name and field_name.lower() not in blocked_fields:
                return field_name, f"{field_name} > 0"
        if "числ" in lower:
            return "числовое поле", "поле > 0"
        return None

    def _is_unsupported_concrete_workflow_question(self, text: str) -> bool:
        lower = text.lower()
        service_terms = (
            "api",
            "endpoint",
            "webhook",
            "вебхук",
            "callback",
            "токен",
            "ключ",
            "подпис",
            "signature",
            "payment",
            "оплат",
            "crm",
            "http request",
            "robokassa",
            "робокасс",
            "yookassa",
            "юкасс",
            "yoomoney",
            "юмани",
            "tilda",
            "тильд",
            "supabase",
            "claude",
            "gigachat",
            "гигачат",
            "yandex",
            "яндекс",
            "openrouter",
            "ollama",
            "n8n",
        )
        workflow_terms = (
            "workflow",
            "воркфлоу",
            "сценар",
            "связк",
            "как состав",
            "как собрать",
            "как настро",
            "подключ",
            "интеграц",
            "api",
            "webhook",
            "вебхук",
            "нод",
            "node",
            "http request",
        )
        return any(term in lower for term in service_terms) and any(term in lower for term in workflow_terms)

    def _source_relevance_for_requirements(
        self,
        question: str,
        requirements: list[dict[str, Any]],
        matches: list[dict[str, Any]],
    ) -> dict[str, Any]:
        if len(requirements or []) <= 1:
            requirement = (requirements or [{}])[0]
            requirement_query = str(requirement.get("query") or requirement.get("label") or question).strip()
            relevance = self._source_relevance(requirement_query, matches)
            if requirement.get("strict_admin") and not self._strict_admin_source_supported(requirement_query, matches):
                relevance = {
                    **relevance,
                    "relevant": False,
                    "missing_required": [*(relevance.get("missing_required") or []), "explicit_admin_source"],
                    "evidence_level": "none",
                    "decision": "rejected",
                    "reasons": [*(relevance.get("reasons") or []), "missing_explicit_admin_source"],
                }
            relevant_match_ids = set()
            if relevance.get("relevant"):
                for match in (matches or [])[: self.settings.rag_match_count * 2]:
                    if requirement.get("strict_admin") and not self._strict_admin_source_supported(requirement_query, [match]):
                        continue
                    if self._source_relevance(requirement_query, [match]).get("relevant"):
                        relevant_match_ids.add(self._match_identity(match))
            filtered_matches = self._filter_matches_with_same_source_support(
                requirement_query,
                matches,
                relevant_match_ids,
            )
            result = {
                **relevance,
                "filtered_matches": filtered_matches if relevance.get("relevant") else [],
                "discarded_count": max(len(matches) - len(filtered_matches), 0),
                "discarded_preview": self._discarded_match_preview(matches, filtered_matches),
            }
            if requirement.get("evidence_source") == "image_context":
                result["items"] = [
                    {
                        **relevance,
                        "index": 1,
                        "label": requirement.get("label") or "Ответить на основной вопрос пользователя",
                        "query": requirement_query,
                        "evidence_source": "image_context",
                    }
                ]
            return result

        relevant_match_ids: set[str] = set()
        items: list[dict[str, Any]] = []
        for index, requirement in enumerate(requirements, start=1):
            requirement_query = str(requirement.get("query") or requirement.get("label") or "").strip()
            relevance = self._source_relevance(requirement_query, matches)
            if requirement.get("strict_admin") and not self._strict_admin_source_supported(requirement_query, matches):
                relevance = {
                    **relevance,
                    "relevant": False,
                    "missing_required": [*(relevance.get("missing_required") or []), "explicit_admin_source"],
                    "evidence_level": "none",
                    "decision": "rejected",
                    "reasons": [*(relevance.get("reasons") or []), "missing_explicit_admin_source"],
                }
            item = {
                "index": index,
                "label": requirement.get("label"),
                "query": requirement_query[:300],
                "strict_admin": bool(requirement.get("strict_admin")),
                "relevant": relevance.get("relevant"),
                "score": relevance.get("score"),
                "hits": relevance.get("hits") or [],
                "missing_required": relevance.get("missing_required") or [],
                "covered_anchor_terms": relevance.get("covered_anchor_terms") or [],
                "missing_anchor_terms": relevance.get("missing_anchor_terms") or relevance.get("missing_required") or [],
                "covered_symptom_terms": relevance.get("covered_symptom_terms") or [],
                "missing_symptom_terms": relevance.get("missing_symptom_terms") or [],
                "exact_terms": relevance.get("exact_terms") or [],
                "covered_exact_terms": relevance.get("covered_exact_terms") or [],
                "missing_exact_terms": relevance.get("missing_exact_terms") or [],
                "evidence_level": relevance.get("evidence_level") or "none",
                "support_tier": relevance.get("support_tier") or "none",
                "decision": relevance.get("decision") or ("accepted" if relevance.get("relevant") else "rejected"),
                "reasons": relevance.get("reasons") or [],
                "evidence": relevance.get("evidence") or {},
            }
            items.append(item)
            if not relevance.get("relevant"):
                continue
            for match in (matches or [])[: self.settings.rag_match_count * 2]:
                if requirement.get("strict_admin") and not self._strict_admin_source_supported(requirement_query, [match]):
                    continue
                if self._source_relevance(requirement_query, [match]).get("relevant"):
                    relevant_match_ids.add(self._match_identity(match))

        filtered_matches = self._filter_matches_with_same_source_support(question, matches, relevant_match_ids)
        relevant_count = sum(1 for item in items if item.get("relevant"))
        score = round(relevant_count / max(len(items), 1), 4)
        return {
            "relevant": relevant_count > 0,
            "score": score,
            "hits": sorted({hit for item in items for hit in item.get("hits", [])})[:12],
            "exact_terms": sorted({term for item in items for term in item.get("exact_terms", [])})[:12],
            "covered_exact_terms": sorted({term for item in items for term in item.get("covered_exact_terms", [])})[:12],
            "missing_exact_terms": sorted({term for item in items for term in item.get("missing_exact_terms", [])})[:12],
            "covered_anchor_terms": sorted({term for item in items for term in item.get("covered_anchor_terms", [])})[:12],
            "missing_anchor_terms": sorted({term for item in items for term in item.get("missing_anchor_terms", [])})[:12],
            "covered_symptom_terms": sorted({term for item in items for term in item.get("covered_symptom_terms", [])})[:12],
            "missing_symptom_terms": sorted({term for item in items for term in item.get("missing_symptom_terms", [])})[:12],
            "tokens": [],
            "items": items,
            "evidence_level": self._aggregate_evidence_level(items),
            "support_tier": self._aggregate_support_tier(items),
            "reasons": sorted({reason for item in items for reason in item.get("reasons", [])})[:12],
            "filtered_matches": filtered_matches,
            "discarded_count": max(len(matches) - len(filtered_matches), 0),
            "discarded_preview": self._discarded_match_preview(matches, filtered_matches),
        }

    def _aggregate_evidence_level(self, items: list[dict[str, Any]]) -> str:
        levels = {str(item.get("evidence_level") or "none") for item in items}
        if "strong" in levels:
            return "strong"
        if "partial" in levels:
            return "partial"
        if "weak" in levels:
            return "weak"
        return "none"

    def _aggregate_support_tier(self, items: list[dict[str, Any]]) -> str:
        tiers = {str(item.get("support_tier") or "") for item in items}
        if "material_strong" in tiers:
            return "material_strong"
        if "material_partial_but_useful" in tiers:
            return "material_partial_but_useful"
        if "material_weak" in tiers:
            return "material_weak"
        return "none"

    def _discarded_match_preview(
        self,
        matches: list[dict[str, Any]],
        filtered_matches: list[dict[str, Any]],
        limit: int = 5,
    ) -> list[dict[str, Any]]:
        kept = {self._match_identity(item) for item in filtered_matches or []}
        preview: list[dict[str, Any]] = []
        for item in matches or []:
            if self._match_identity(item) in kept:
                continue
            metadata = item.get("metadata") or {}
            preview.append(
                {
                    "filename": item.get("filename") or "unknown",
                    "chunk_index": item.get("chunk_index"),
                    "course": metadata.get("course"),
                    "score": round(float(item.get("rerank_score") or 0), 4),
                    "vector": round(float(item.get("similarity") or 0), 4),
                    "keywords": round(float(item.get("keyword_score") or item.get("text_rank") or 0), 4),
                    "phrase": round(float(item.get("phrase_score") or 0), 4),
                    "exact": round(float(item.get("exact_score") or 0), 4),
                    "action": round(float(item.get("actionability_score") or 0), 4),
                    "source": item.get("search_source") or "hybrid",
                    "query_index": item.get("search_query_index"),
                    "query": item.get("search_query"),
                    "covered_exact": item.get("covered_exact_terms") or [],
                    "missing_exact": item.get("missing_exact_terms") or [],
                    "preview": " ".join((item.get("content") or "")[:420].split()),
                }
            )
            if len(preview) >= limit:
                break
        return preview

    def _debug_match_preview(self, matches: list[dict[str, Any]], limit: int = 20) -> list[dict[str, Any]]:
        preview: list[dict[str, Any]] = []
        for item in matches or []:
            metadata = item.get("metadata") or {}
            preview.append(
                {
                    "filename": item.get("filename") or "unknown",
                    "chunk_index": item.get("chunk_index"),
                    "course": metadata.get("course"),
                    "heading": metadata.get("chunk_heading"),
                    "score": round(float(item.get("rerank_score") or 0), 4),
                    "vector": round(float(item.get("similarity") or 0), 4),
                    "keywords": round(float(item.get("keyword_score") or item.get("text_rank") or 0), 4),
                    "phrase": round(float(item.get("phrase_score") or 0), 4),
                    "exact": round(float(item.get("exact_score") or 0), 4),
                    "action": round(float(item.get("actionability_score") or 0), 4),
                    "llm": round(float(item.get("llm_rerank_score") or 0), 4),
                    "source": item.get("search_source") or "hybrid",
                    "literal_term": item.get("literal_term") or "",
                    "literal_column": item.get("literal_column") or "",
                    "query_index": item.get("search_query_index"),
                    "query": item.get("search_query"),
                    "supporting_quote": item.get("supporting_quote") or "",
                    "covered_exact": item.get("covered_exact_terms") or [],
                    "missing_exact": item.get("missing_exact_terms") or [],
                    "preview": " ".join((item.get("content") or "")[:420].split()),
                }
            )
            if len(preview) >= limit:
                break
        return preview

    def _remember_debug_matches(
        self,
        generation_metadata: dict[str, Any] | None,
        stage: str,
        matches: list[dict[str, Any]],
        limit: int = 20,
    ) -> None:
        if generation_metadata is None:
            return
        retrieval_debug = generation_metadata.setdefault("rag_retrieval_debug", {})
        if not isinstance(retrieval_debug, dict):
            return
        current = retrieval_debug.setdefault(stage, [])
        if not isinstance(current, list):
            current = []
            retrieval_debug[stage] = current
        seen = {
            f"{item.get('filename')}:{item.get('chunk_index')}:{item.get('query_index')}:{item.get('source')}"
            for item in current
        }
        for item in self._debug_match_preview(matches, limit=limit):
            key = f"{item.get('filename')}:{item.get('chunk_index')}:{item.get('query_index')}:{item.get('source')}"
            if key in seen:
                continue
            seen.add(key)
            current.append(item)
            if len(current) >= limit:
                break

    def _strict_admin_source_supported(self, question: str, matches: list[dict[str, Any]]) -> bool:
        if not matches:
            return False
        text = question.lower()
        if not self._is_strict_admin_question(text):
            return True
        submission_question_markers = (
            "когда сдать",
            "когда сдавать",
            "сдать итог",
            "сдача итог",
            "итоговый проект",
            "финальный проект",
            "зачет",
            "зачёт",
            "засчитать",
            "дедлайн",
            "срок сдачи",
            "правила курса",
            "критерии курса",
        )
        submission_support_markers = (
            "сдать итог",
            "сдавать итог",
            "сдача итог",
            "срок сдачи",
            "дедлайн",
            "зачет",
            "зачёт",
            "засчит",
            "сертификат",
            "критери",
            "правил",
            "прием итог",
            "приём итог",
            "защита проект",
            "форма сдачи",
            "отправить проект",
            "ссылка на проект",
        )
        certificate_support_markers = ("сертификат",)
        access_support_markers = ("доступ к курсу", "доступ")
        module_support_markers = ("модул",)
        schedule_question_markers = (
            "по каким дня",
            "по каким дат",
            "в какие дни",
            "когда выходят урок",
            "когда публикуют урок",
            "когда публикуются урок",
            "выходят уроки",
            "расписание урок",
            "график урок",
            "новые уроки",
            "даты урок",
        )
        schedule_support_markers = (
            "расписан",
            "график",
            "выходят урок",
            "выход новых урок",
            "публикуются урок",
            "публикация урок",
            "дата выхода",
            "даты выхода",
            "новые уроки",
            "каждый понедель",
            "каждый вторник",
            "каждую сред",
            "каждый четверг",
            "каждую пятниц",
            "каждую суббот",
            "каждое воскрес",
            "еженедел",
            "понедель",
            "вторник",
            "сред",
            "четверг",
            "пятниц",
            "суббот",
            "воскрес",
        )

        support_markers: tuple[str, ...] = ()
        if any(marker in text for marker in submission_question_markers):
            support_markers += submission_support_markers
        if any(marker in text for marker in schedule_question_markers):
            support_markers += schedule_support_markers
        if "сертификат" in text:
            support_markers += certificate_support_markers
        if "доступ" in text:
            support_markers += access_support_markers
        if "сколько модул" in text or "количество модул" in text:
            support_markers += module_support_markers
        if not support_markers:
            support_markers = (
                *submission_support_markers,
                *certificate_support_markers,
                *access_support_markers,
                *module_support_markers,
                *schedule_support_markers,
            )

        for match in (matches or [])[: self.settings.rag_match_count * 2]:
            haystack = f"{match.get('filename') or ''}\n{match.get('content') or ''}\n{match.get('metadata') or {}}".lower()
            if any(marker in haystack for marker in support_markers):
                return True
        return False

    def _match_identity(self, item: dict[str, Any]) -> str:
        return str(item.get("id") or f"{item.get('filename')}:{item.get('chunk_index')}:{item.get('document_id')}")

    def _match_source_key(self, item: dict[str, Any]) -> str:
        metadata = item.get("metadata") or {}
        document_id = item.get("document_id")
        if document_id:
            return str(document_id)
        return f"{item.get('filename') or ''}:{metadata.get('course') or ''}:{item.get('document_key') or ''}"

    def _filter_matches_with_same_source_support(
        self,
        question: str,
        matches: list[dict[str, Any]],
        relevant_match_ids: set[str],
    ) -> list[dict[str, Any]]:
        if not relevant_match_ids:
            return []
        supported_source_keys = {
            self._match_source_key(match)
            for match in matches or []
            if self._match_identity(match) in relevant_match_ids
        }
        filtered: list[dict[str, Any]] = []
        for match in matches or []:
            identity = self._match_identity(match)
            if identity in relevant_match_ids:
                self._apply_match_relevance_metadata(question, match)
                filtered.append(match)
                continue
            if self._match_source_key(match) in supported_source_keys and self._same_source_match_supports_question(question, match):
                self._apply_match_relevance_metadata(question, match)
                filtered.append(match)
        return filtered

    def _apply_match_relevance_metadata(self, question: str, match: dict[str, Any]) -> None:
        relevance = self._source_relevance(question, [match])
        match["support_tier"] = relevance.get("support_tier") or ""
        match["covered_anchor_terms"] = relevance.get("covered_anchor_terms") or []
        match["missing_anchor_terms"] = relevance.get("missing_anchor_terms") or []
        match["covered_symptom_terms"] = relevance.get("covered_symptom_terms") or []
        match["missing_symptom_terms"] = relevance.get("missing_symptom_terms") or []
        if not match.get("supporting_quote"):
            match["supporting_quote"] = self._supporting_quote_for_question(question, match.get("content") or "")

    def _same_source_match_supports_question(self, question: str, match: dict[str, Any]) -> bool:
        relevance = self._source_relevance(question, [match])
        evidence = relevance.get("evidence") or {}
        exact = evidence.get("exact") or {}
        specific_terms = exact.get("specific_terms") or []
        covered_specific = exact.get("covered_specific") or []
        covered_anchor_terms = relevance.get("covered_anchor_terms") or evidence.get("covered_anchor_terms") or []
        missing_required = relevance.get("missing_required") or []
        has_primary_anchor = any(
            str(term).lower() not in {"n8n", "н8н", "workflow", "сервер", "server", "docker", "докер"}
            and not re.fullmatch(r"(?:40[0134]|42p\d{2}|42804|50[0234]|\d{4,6})", str(term).lower())
            for term in covered_anchor_terms
        )
        exact_ok = bool(covered_specific) if specific_terms else True
        if not exact_ok and has_primary_anchor:
            exact_ok = True
        return (
            (not bool(missing_required) or has_primary_anchor)
            and bool(evidence.get("topic_overlap"))
            and bool(evidence.get("practical"))
            and exact_ok
            and float(relevance.get("score") or 0.0) >= 0.16
        )

    def _format_source_relevance(self, relevance: dict[str, Any]) -> str:
        items = relevance.get("items") or []
        if not items:
            if relevance.get("relevant"):
                return "Основной вопрос: источники из базы выглядят релевантными."
            return (
                "Основной вопрос: точных источников в базе не найдено. "
                "Нужно честно сказать об этом и отвечать вне базы только осторожно, без ссылки на материалы."
            )
        lines = []
        for item in items:
            status = "по базе" if item.get("relevant") else "вне базы"
            details = ", ".join(item.get("hits") or []) or "совпадений нет"
            exact_details = ", ".join(item.get("covered_exact_terms") or []) or "точных терминов нет"
            strict_note = ""
            if item.get("strict_admin"):
                strict_note = "; организационный пункт — если точного источника нет, не отвечай по существу"
            lines.append(f"{item.get('index')}. {status}: {item.get('label')} (совпадения: {details}; exact: {exact_details}{strict_note})")
        lines.append(
            "Если пункт помечен как «вне базы», не ссылайся по нему на материалы и не выдавай догадку за факт. "
            "Если пункт помечен как «по базе», отвечай по найденным источникам. "
            "Если это организационный пункт про курс, расписание уроков, зачёт, дедлайн, доступ или сертификат, отвечай только при явной опоре в источниках; иначе попроси проверить у администратора/куратора."
        )
        return "\n".join(lines)

    def _build_evidence_cards(
        self,
        requirements: list[dict[str, Any]],
        source_relevance: dict[str, Any],
        matches: list[dict[str, Any]],
        official_pages: list[OfficialDocPage],
        official_docs_required: bool,
        routed_domains: list[str],
        per_question_official_docs: list[dict[str, Any]] | None = None,
    ) -> list[dict[str, Any]]:
        items = source_relevance.get("items") or []
        if not items:
            label = str((requirements or [{}])[0].get("label") or "Основной вопрос")
            items = [
                {
                    "index": 1,
                    "label": label,
                    "relevant": bool(source_relevance.get("relevant")),
                    "evidence_level": source_relevance.get("evidence_level") or ("strong" if source_relevance.get("relevant") else "none"),
                    "support_tier": source_relevance.get("support_tier") or "none",
                    "hits": source_relevance.get("hits") or [],
                    "covered_anchor_terms": source_relevance.get("covered_anchor_terms") or [],
                    "missing_anchor_terms": source_relevance.get("missing_anchor_terms") or source_relevance.get("missing_required") or [],
                    "covered_symptom_terms": source_relevance.get("covered_symptom_terms") or [],
                    "missing_symptom_terms": source_relevance.get("missing_symptom_terms") or [],
                    "covered_exact_terms": source_relevance.get("covered_exact_terms") or [],
                    "missing_exact_terms": source_relevance.get("missing_exact_terms") or [],
                    "reasons": source_relevance.get("reasons") or [],
                    "strict_admin": bool((requirements or [{}])[0].get("strict_admin")),
                }
            ]

        top_sources = self._evidence_top_sources(matches)
        official_sources = self._official_sources_for_pages(official_pages)
        docs_by_index = {int(item.get("index") or 0): item for item in (per_question_official_docs or [])}
        pages_by_url = {page.url: page for page in official_pages or []}
        cards: list[dict[str, Any]] = []
        for item in items:
            evidence_level = str(item.get("evidence_level") or "none")
            support_tier = str(item.get("support_tier") or self._source_support_tier(evidence_level))
            has_material = bool(item.get("relevant"))
            evidence_source = str(item.get("evidence_source") or "materials")
            has_image_context = evidence_source == "image_context"
            if has_image_context:
                has_material = False
            docs_item = docs_by_index.get(int(item.get("index") or 0))
            if docs_item is not None:
                item_pages = [pages_by_url[url] for url in docs_item.get("urls") or [] if url in pages_by_url]
                item_official_sources = self._official_sources_for_pages(item_pages)
                item_routed_domains = docs_item.get("routed_domains") or []
                item_docs_required = bool(docs_item.get("required"))
            elif per_question_official_docs:
                item_official_sources = []
                item_routed_domains = []
                item_docs_required = False
            else:
                item_official_sources = official_sources
                item_routed_domains = routed_domains
                item_docs_required = official_docs_required
            has_docs = bool(item_official_sources)
            answer_mode = "answer_from_materials"
            if has_image_context:
                answer_mode = "answer_from_image_context"
            if has_docs and item_docs_required:
                answer_mode = "answer_from_materials_and_official_docs" if has_material else "answer_from_official_docs"
            elif not has_material and not has_docs:
                answer_mode = "say_missing_evidence"
            elif support_tier == "material_partial_but_useful":
                answer_mode = "materials_partial"
            if has_image_context:
                answer_mode = "answer_from_image_context"
            if item.get("strict_admin") and evidence_level == "none" and not has_docs:
                answer_mode = "say_admin_info_missing"
            cards.append(
                {
                    "index": item.get("index") or len(cards) + 1,
                    "question": str(item.get("label") or "")[:220],
                    "answer_mode": answer_mode,
                    "evidence_level": evidence_level,
                    "support_tier": support_tier,
                    "evidence_source": evidence_source,
                    "material_hits": item.get("hits") or [],
                    "covered_anchor_terms": item.get("covered_anchor_terms") or [],
                    "missing_anchor_terms": item.get("missing_anchor_terms") or item.get("missing_required") or [],
                    "covered_symptom_terms": item.get("covered_symptom_terms") or [],
                    "missing_symptom_terms": item.get("missing_symptom_terms") or [],
                    "covered_exact_terms": item.get("covered_exact_terms") or [],
                    "missing_exact_terms": item.get("missing_exact_terms") or [],
                    "reasons": item.get("reasons") or [],
                    "strict_admin": bool(item.get("strict_admin")),
                    "routed_docs_domains": item_routed_domains[:3],
                    "top_material_sources": top_sources[:3] if has_material else [],
                    "official_sources": item_official_sources if has_docs else [],
                }
            )
        return cards[:8]

    def _official_sources_for_pages(self, pages: list[OfficialDocPage] | None) -> list[dict[str, Any]]:
        return [
            {"title": page.title or page.url, "url": page.url, "score": round(float(page.score or 0), 4)}
            for page in (pages or [])[:3]
        ]

    def _evidence_top_sources(self, matches: list[dict[str, Any]]) -> list[dict[str, Any]]:
        sources: list[dict[str, Any]] = []
        seen: set[str] = set()
        for item in matches or []:
            identity = self._match_identity(item)
            if identity in seen:
                continue
            seen.add(identity)
            metadata = item.get("metadata") or {}
            sources.append(
                {
                    "filename": item.get("filename") or "unknown",
                    "chunk_index": item.get("chunk_index"),
                    "course": metadata.get("course"),
                    "score": round(float(item.get("rerank_score") or 0), 4),
                    "supporting_quote": item.get("supporting_quote") or "",
                    "covered_exact_terms": item.get("covered_exact_terms") or [],
                    "missing_exact_terms": item.get("missing_exact_terms") or [],
                }
            )
            if len(sources) >= 5:
                break
        return sources

    def _format_evidence_cards(self, cards: list[dict[str, Any]]) -> str:
        if not cards:
            return "Нет evidence-card. Отвечай осторожно и не ссылайся на материалы без подтверждения."
        lines = []
        for card in cards:
            hits = ", ".join(card.get("material_hits") or []) or "нет"
            reasons = ", ".join(card.get("reasons") or []) or "нет"
            docs = ", ".join(card.get("routed_docs_domains") or []) or "нет"
            covered_exact = ", ".join(card.get("covered_exact_terms") or []) or "нет"
            missing_exact = ", ".join(card.get("missing_exact_terms") or []) or "нет"
            covered_anchor = ", ".join(card.get("covered_anchor_terms") or []) or "нет"
            missing_anchor = ", ".join(card.get("missing_anchor_terms") or []) or "нет"
            covered_symptom = ", ".join(card.get("covered_symptom_terms") or []) or "нет"
            missing_symptom = ", ".join(card.get("missing_symptom_terms") or []) or "нет"
            sources = []
            for source in card.get("top_material_sources") or []:
                sources.append(f"{source.get('filename')}#chunk={source.get('chunk_index')}")
            quotes = []
            for source in card.get("top_material_sources") or []:
                quote_text = str(source.get("supporting_quote") or "").strip()
                if quote_text:
                    quotes.append(quote_text[:180])
            official = []
            for source in card.get("official_sources") or []:
                official.append(str(source.get("url") or source.get("title") or "")[:160])
            lines.append(
                f"{card.get('index')}. {card.get('question')}\n"
                f"   mode={card.get('answer_mode')}; evidence={card.get('evidence_level')}; "
                f"support_tier={card.get('support_tier') or 'none'}; "
                f"source={card.get('evidence_source') or 'materials'}; strict_admin={card.get('strict_admin')}\n"
                f"   material_hits={hits}; reasons={reasons}; routed_docs={docs}\n"
                f"   anchors_covered={covered_anchor}; anchors_missing={missing_anchor}\n"
                f"   symptoms_covered={covered_symptom}; symptoms_missing={missing_symptom}\n"
                f"   exact_covered={covered_exact}; exact_missing={missing_exact}\n"
                f"   material_sources={'; '.join(sources) or 'нет'}\n"
                f"   supporting_quotes={'; '.join(quotes) or 'нет'}\n"
                f"   official_sources={'; '.join(official) or 'нет'}"
            )
        lines.append(
            "Используй mode как правило ответа: answer_from_* — отвечай только по подтверждённым данным; "
            "materials_partial — скажи, что материалы покрывают базовую часть, но точная причина симптома напрямую не подтверждена; "
            "say_missing_evidence/say_admin_info_missing — честно скажи, что точных данных нет, и попроси нужный источник."
        )
        return "\n".join(lines)

    def _format_evidence_rules(self, source_relevance: dict[str, Any], cards: list[dict[str, Any]]) -> str:
        evidence_level = str(source_relevance.get("evidence_level") or "none")
        modes = [str(card.get("answer_mode") or "") for card in cards or []]
        weak_cards = [
            str(card.get("index") or index + 1)
            for index, card in enumerate(cards or [])
            if str(card.get("evidence_level") or "none") in {"weak", "none"}
        ]
        missing_cards = [
            str(card.get("index") or index + 1)
            for index, card in enumerate(cards or [])
            if str(card.get("answer_mode") or "") in {"say_missing_evidence", "say_admin_info_missing"}
        ]
        partial_cards = [
            str(card.get("index") or index + 1)
            for index, card in enumerate(cards or [])
            if str(card.get("support_tier") or "") == "material_partial_but_useful"
        ]
        lines = [
            "Оценивай ответ по evidence-card, а не только по тексту RAG Context.",
            "Strong evidence означает: источник прямо покрывает вопрос и содержит нужные точные маркеры или supporting quote.",
            "Partial evidence означает: материал полезен для базового шага/темы, но точный симптом или причина не подтверждены; отвечай с явной оговоркой.",
            "Weak/none evidence нельзя использовать как подтверждение точного технического ответа, команд, SQL, JSON, URL, credentials, правил курса или дедлайнов.",
            "Если по пункту answer_mode=say_missing_evidence или say_admin_info_missing, прямо скажи, что в базе нет точного фрагмента по этому пункту, и попроси нужный источник/скрин/лог.",
            "Не добавляй фразу «по материалам» и не называй материалы источником внутри ответа: финальную строку источников добавляет бот только после проверки.",
        ]
        if evidence_level in {"partial", "weak", "none"}:
            lines.append(f"Общий evidence_level={evidence_level}: отвечай осторожно и не выдавай точные настройки как подтверждённые базой.")
        if partial_cards:
            lines.append("Пункты с partial material support: " + ", ".join(partial_cards[:8]) + ". Не говори, что материалов нет, но отдели подтверждённую базу от неподтверждённой причины симптома.")
        if weak_cards:
            lines.append("Пункты со слабым или отсутствующим evidence: " + ", ".join(weak_cards[:8]) + ".")
        if missing_cards:
            lines.append("Пункты, где нужно сказать о нехватке точного источника: " + ", ".join(missing_cards[:8]) + ".")
        if modes:
            lines.append("Answer modes: " + ", ".join(modes[:8]) + ".")
        return "\n".join(lines)

    def _topic_tokens(self, question: str) -> list[str]:
        generic = {
            "можно",
            "нужно",
            "надо",
            "будет",
            "есть",
            "нет",
            "помочь",
            "поможете",
            "вопрос",
            "ответ",
            "ответь",
            "сколько",
            "какой",
            "какая",
            "какие",
            "каким",
            "чем",
            "где",
            "куда",
            "когда",
            "почему",
            "зачем",
            "курс",
            "курса",
            "материал",
            "материалы",
            "менеджер",
            "менеджера",
            "поддержка",
            "тех",
            "сейчас",
            "ранее",
            "самостоятельно",
            "потому",
            "которые",
            "который",
            "получится",
            "установить",
            "настроить",
            "исправить",
            "проверить",
            "скажите",
            "please",
            "help",
            "issue",
            "problem",
            "searching",
            "documents",
            "document",
            "structure",
            "query",
            "does",
            "not",
            "match",
            "function",
            "result",
            "returned",
            "expected",
            "type",
            "column",
            "integer",
            "bigint",
        }
        tokens = []
        for token in self._tokens(question):
            if token in generic:
                continue
            if len(token) < 3 and not token.isdigit():
                continue
            tokens.append(token)
        return tokens[:30]

    def _required_topic_markers(self, question: str, term_classification: dict[str, Any] | None = None) -> list[str]:
        text = question.lower()
        classification = term_classification or self._classify_question_terms(question=question, search_question=question)
        required = list(classification.get("required_anchor_terms") or [])
        environment_terms = {str(term).lower() for term in (classification.get("environment_terms") or [])}
        symptom_terms = {str(term).lower() for term in (classification.get("symptom_terms") or [])}
        marker_groups = [
            ("workflow", "воркфлоу", "сценарий", "сценария", "сценариев"),
            ("два раза", "дважды", "дубл", "повтор"),
            ("бюджет", "budget"),
            ("фильтр", "filter"),
            ("роутер", "router", "switch"),
            ("docker", "докер"),
            ("webhook", "вебхук"),
            ("ios", "айос"),
            ("mac", "мак", "macos", "макос"),
            ("iphone", "айфон"),
            ("ipad", "айпад"),
            ("n8n",),
            ("supabase",),
            ("match_documents", "match documents"),
            ("robokassa", "робокасс"),
            ("yookassa", "юкасс", "юkassa"),
            ("yoomoney", "юмани", "юmoney"),
            ("tilda", "тильд", "тилд"),
            ("claude", "клод"),
            ("gigachat", "гигачат", "гига чат"),
            ("yandexgpt", "yandex gpt", "яндекс gpt", "яндексгпт"),
            ("openrouter",),
            ("ollama", "оллама"),
        ]
        if self._looks_like_n8n_ui_question(question):
            required.append("n8n")
        required.extend(self._exact_ui_required_markers(question))
        for variants in marker_groups:
            if variants[0] in {"mac", "ios", "iphone", "ipad"} and any(marker in text for marker in ("docker", "докер")):
                continue
            matched = next((variant for variant in variants if variant in text), None)
            if matched:
                if matched.lower() in environment_terms or matched.lower() in symptom_terms:
                    continue
                required.append(matched)
        return self._unique_texts(required)

    def _exact_ui_required_markers(self, question: str) -> list[str]:
        text = self._guardrail_user_intent_text(question)
        lower = text.lower()
        if not any(
            marker in lower
            for marker in (
                "n8n",
                "workflow",
                "воркфлоу",
                "сценар",
                "нода",
                "ноду",
                "нодой",
                "ноде",
                "node",
                "узел",
                "trigger",
                "credential",
                "credentials",
                "vector store",
                "http request",
            )
        ):
            return []

        phrases: list[str] = []
        for quoted in re.findall(r"[`\"'«“]([^`\"'»”]{3,70})[`\"'»”]", text):
            phrase = self._normalize_exact_ui_phrase(quoted)
            if self._looks_like_exact_ui_entity(phrase):
                phrases.append(phrase)

        for match in re.finditer(
            r"\b([a-z][a-z0-9]*(?:[\s/_-]+[a-z0-9]+){0,4}[\s/_-]+(?:trigger|node|request|store|loader|model|webhook|switch|filter|credentials?))\b",
            lower,
        ):
            phrase = self._normalize_exact_ui_phrase(match.group(1))
            if self._looks_like_exact_ui_entity(phrase):
                phrases.append(phrase)

        for match in re.finditer(
            r"(?:ноду?|узел|node)\s+([a-z][a-z0-9]*(?:[\s/_-]+[a-z0-9]+){0,4})",
            lower,
        ):
            phrase = self._normalize_exact_ui_phrase(match.group(1))
            if self._looks_like_exact_ui_entity(phrase):
                phrases.append(phrase)

        for match in re.finditer(
            r"\b([a-z][a-z0-9]*(?:[\s/_-]+[a-z0-9]+){0,4})\s+(?:нод[а-яё]*|узел|node)\b",
            lower,
        ):
            phrase = self._normalize_exact_ui_phrase(match.group(1))
            if phrase == "http":
                phrases.append("http request")
            elif self._looks_like_exact_ui_entity(phrase):
                phrases.append(phrase)

        return self._unique_texts(phrases)[:6]

    def _normalize_exact_ui_phrase(self, phrase: str) -> str:
        normalized = re.sub(r"[^a-z0-9а-яё$_.\s/_-]+", " ", phrase.lower(), flags=re.IGNORECASE)
        normalized = re.sub(r"[\s/_-]+", " ", normalized).strip()
        normalized = re.sub(r"^n8n\s+", "", normalized).strip()
        return normalized

    def _looks_like_exact_ui_entity(self, phrase: str) -> bool:
        if not phrase or len(phrase) < 4:
            return False
        words = phrase.split()
        if len(words) > 5:
            return False
        generic = {
            "node",
            "нода",
            "узел",
            "workflow",
            "trigger",
            "request",
            "store",
            "loader",
            "model",
            "credentials",
            "credential",
        }
        if all(word in generic for word in words):
            return False
        entity_markers = (
            "trigger",
            "request",
            "store",
            "loader",
            "model",
            "webhook",
            "switch",
            "filter",
            "credentials",
            "credential",
        )
        service_markers = (
            "telegram",
            "supabase",
            "openai",
            "http",
            "webhook",
            "google",
            "sheets",
            "airtable",
            "notion",
            "execute",
            "default",
            "vector",
            "chat",
            "data",
            "manual",
            "schedule",
            "code",
            "merge",
            "wait",
        )
        return any(marker in phrase for marker in entity_markers) and any(marker in phrase for marker in service_markers)

    def _topic_token_in_haystack(self, token: str, haystack: str) -> bool:
        token = token.lower()
        variants = {
            "докер": ("докер", "docker"),
            "docker": ("docker", "докер"),
            "мак": ("мак", "mac", "macos", "mac os", "macbook"),
            "mac": ("mac", "macos", "mac os", "мак", "macbook"),
            "macos": ("macos", "mac os", "мак"),
            "н8н": ("н8н", "n8n"),
            "n8n": ("n8n", "н8н"),
            "роутер": ("роутер", "router", "switch"),
            "router": ("router", "роутер", "switch"),
            "фильтр": ("фильтр", "filter", "if", "услов", "condition"),
            "filter": ("filter", "фильтр", "if", "услов", "condition"),
            "бюджет": ("бюджет", "budget"),
            "бюджета": ("бюджет", "бюджета", "budget"),
            "budget": ("budget", "бюджет"),
            "юмани": ("юмани", "юmoney", "yoomoney", "yoo money", "ю мани"),
            "юmoney": ("юmoney", "юмани", "yoomoney", "yoo money", "ю мани"),
            "yoomoney": ("yoomoney", "yoo money", "юmoney", "юмани", "ю мани"),
            "юкасса": ("юкасса", "юкасс", "юkassa", "yookassa", "yoo kassa", "ю касса"),
            "юкасс": ("юкасс", "юкасса", "юkassa", "yookassa", "yoo kassa", "ю касса"),
            "юkassa": ("юkassa", "юкасса", "юкасс", "yookassa", "yoo kassa", "ю касса"),
            "yookassa": ("yookassa", "yoo kassa", "юkassa", "юкасса", "юкасс", "ю касса"),
            "ютуб": ("ютуб", "ютьюб", "youtube", "you tube", "ю туб"),
            "youtube": ("youtube", "you tube", "ютуб", "ютьюб", "ю туб"),
            "телеграм": ("телеграм", "telegram", "тг", "telegram bot"),
            "telegram": ("telegram", "телеграм", "тг", "telegram bot"),
            "супабейс": ("супабейс", "супабейз", "супабаза", "supabase"),
            "supabase": ("supabase", "супабейс", "супабейз", "супабаза"),
            "опенроутер": ("опенроутер", "опен роутер", "openrouter", "open router"),
            "openrouter": ("openrouter", "open router", "опенроутер", "опен роутер"),
            "http request": ("http request", "httprequest", "n8n-nodes-base.httprequest"),
            "telegram trigger": ("telegram trigger", "telegramtrigger", "telegram trigger node", "n8n-nodes-base.telegramtrigger", "триггер telegram"),
            "supabase vector store": (
                "supabase vector store",
                "vector store supabase",
                "vectorstoresupabase",
                "n8n-nodes-langchain.vectorstoresupabase",
            ),
            "execute workflow trigger": (
                "execute workflow trigger",
                "executeworkflowtrigger",
                "execute workflow trigger node",
                "n8n-nodes-base.executeworkflowtrigger",
            ),
        }.get(token, (token,))
        normalized_haystack = re.sub(r"[\s/_-]+", " ", haystack.lower())
        normalized_haystack_compact = re.sub(r"[\s/_-]+", "", haystack.lower())
        for variant in variants:
            normalized_variant = re.sub(r"[\s/_-]+", " ", variant.lower()).strip()
            compact_variant = re.sub(r"[\s/_-]+", "", variant.lower())
            if variant in haystack or normalized_variant in normalized_haystack or compact_variant in normalized_haystack_compact:
                return True
        return False

    def _phrase_score(self, question: str, content: str, filename: str, metadata: dict[str, Any]) -> float:
        phrases = self._important_phrases(question)
        if not phrases:
            return 0.0
        haystack = f"{filename}\n{metadata.get('course', '')}\n{content}".lower()
        score = 0.0
        for phrase in phrases:
            if phrase not in haystack:
                continue
            if " " in phrase:
                score += 0.35
            elif phrase.isdigit():
                score += 0.08
            else:
                score += 0.12
        return min(score, 1.0)

    def _question_is_actionable(self, question: str) -> bool:
        lower = question.lower()
        markers = (
            "как настроить",
            "как исправить",
            "что сделать",
            "как проверить",
            "ошибка",
            "не работает",
            "падает",
            "условие",
            "лог",
            "logs",
            "execution",
            "workflow",
            "webhook",
            "api",
        )
        return any(marker in lower for marker in markers)

    def _actionability_score(self, question: str, content: str, filename: str, metadata: dict[str, Any]) -> float:
        haystack = f"{filename}\n{metadata.get('course', '')}\n{content}".lower()
        if self._looks_like_empty_visual_description_chunk(haystack):
            return 0.0
        indicators = (
            "нажмите",
            "откройте",
            "выберите",
            "укажите",
            "вставьте",
            "добавьте",
            "создайте",
            "включите",
            "замените",
            "проверьте",
            "если",
            "то",
            "пример",
            "условие",
            "filter",
            "if",
            "switch",
            "router",
            "execution",
            "logs",
            "лог",
            "true",
            "false",
            "error",
            "sql",
            "json",
            "{{",
            ">",
            "=",
        )
        hits = sum(1 for marker in indicators if marker in haystack)
        score = min(hits / 8, 1.0)
        if self._question_is_actionable(question):
            return score
        return score * 0.35

    def _looks_like_empty_visual_description_chunk(self, text: str) -> bool:
        lower = text.lower()
        return (
            "подробное описание изображений" in lower
            and "не обнаружено" in lower
            and (
                "стандартных элементов интерфейса учебной платформы" in lower
                or "страница состоит в основном" in lower
            )
        )

    def _rerank_matches(self, question: str, matches: list[dict[str, Any]]) -> list[dict[str, Any]]:
        query_tokens = set(self._tokens(question))
        unique: dict[str, dict[str, Any]] = {}
        for item in matches or []:
            item_id = str(item.get("id") or f"{item.get('filename')}:{item.get('chunk_index')}")
            if item_id not in unique:
                unique[item_id] = item
                continue
            current = unique[item_id]
            if float(item.get("similarity") or 0) > float(current.get("similarity") or 0):
                unique[item_id] = item

        reranked = []
        for item in unique.values():
            metadata = item.get("metadata") or {}
            keyword_score = self._keyword_score(
                query_tokens,
                item.get("content") or "",
                item.get("filename") or "",
                metadata,
            )
            phrase_score = self._phrase_score(
                question,
                item.get("content") or "",
                item.get("filename") or "",
                metadata,
            )
            vector_score = float(item.get("similarity") or 0)
            sql_text_rank = float(item.get("text_rank") or 0)
            combined_keyword = max(keyword_score, min(sql_text_rank, 1.0))
            if item.get("search_source") == "literal":
                combined_keyword = max(combined_keyword, 0.5)
            actionability_score = self._actionability_score(
                question,
                item.get("content") or "",
                item.get("filename") or "",
                metadata,
            )
            exact_coverage = self._exact_terms_coverage(question, [item])
            exact_score = float(exact_coverage.get("score") or 0.0)
            source_boost = 0.05 if metadata.get("course") else 0.0
            content = item.get("content") or ""
            visual_placeholder_penalty = 0.35 if self._looks_like_empty_visual_description_chunk(content) else 1.0
            rerank_score = (
                (vector_score * 0.32)
                + (combined_keyword * 0.24)
                + (phrase_score * 0.18)
                + (actionability_score * 0.11)
                + (exact_score * 0.12)
                + source_boost
            ) * visual_placeholder_penalty
            item["keyword_score"] = combined_keyword
            item["phrase_score"] = phrase_score
            item["actionability_score"] = actionability_score
            item["exact_score"] = exact_score
            item["covered_exact_terms"] = exact_coverage.get("covered") or []
            item["missing_exact_terms"] = exact_coverage.get("missing") or []
            item["supporting_quote"] = item.get("supporting_quote") or self._supporting_quote_for_question(question, content)
            item["rerank_score"] = rerank_score
            reranked.append(item)

        return sorted(reranked, key=lambda item: float(item.get("rerank_score") or 0), reverse=True)

    async def _llm_rerank_matches(
        self,
        question: str,
        matches: list[dict[str, Any]],
        provider: str | None,
        model: str | None,
        fallback_models: list[str] | None,
        generation_metadata: dict[str, Any] | None,
    ) -> list[dict[str, Any]]:
        if not matches or not self.settings.rag_llm_rerank_enabled:
            return matches

        selected_provider = (provider or self.settings.rag_llm_rerank_provider or "auto").lower()
        if selected_provider not in {"auto", "openrouter", "gigachat", "off"}:
            selected_provider = "auto"
        if selected_provider == "off":
            if generation_metadata is not None:
                generation_metadata["reranker_provider"] = "off"
            return matches

        candidates = matches[: max(3, min(self.settings.rag_llm_rerank_top_n, 8))]
        if len(candidates) < 2:
            return matches

        system_prompt = (
            "You are a strict RAG reranker. Choose only the chunks that are useful for answering the user's question. "
            "Return valid JSON only. Do not explain."
        )
        user_prompt = self._build_rerank_prompt(question, candidates)
        errors: list[str] = []

        if selected_provider in {"auto", "openrouter"} and self.openrouter:
            openrouter_models = self._unique_models(
                [model or self.settings.rag_llm_rerank_model or self.settings.openrouter_default_model, *(fallback_models or [])]
            )[:3]
            for candidate_model in openrouter_models:
                try:
                    response = await asyncio.wait_for(
                        self.openrouter.answer(system_prompt, user_prompt, candidate_model),
                        timeout=12,
                    )
                    ranking = self._parse_rerank_response(response, len(candidates))
                    if ranking:
                        if generation_metadata is not None:
                            generation_metadata["reranker_provider"] = "openrouter"
                            generation_metadata["reranker_model"] = candidate_model
                            if candidate_model != (model or self.settings.rag_llm_rerank_model):
                                generation_metadata["reranker_fallback"] = candidate_model
                        return self._apply_llm_ranking(matches, candidates, ranking)
                    errors.append(f"{candidate_model}: invalid_json")
                except Exception as exc:
                    errors.append(f"{candidate_model}: {exc}")

        if selected_provider in {"auto", "gigachat"}:
            giga_model = self.settings.gigachat_lite_model
            try:
                response = await asyncio.wait_for(
                    self.gigachat.answer(system_prompt, user_prompt, model=giga_model),
                    timeout=12,
                )
                ranking = self._parse_rerank_response(response, len(candidates))
                if ranking:
                    if generation_metadata is not None:
                        generation_metadata["reranker_provider"] = "gigachat"
                        generation_metadata["reranker_model"] = giga_model
                        if selected_provider in {"auto", "openrouter"}:
                            generation_metadata["reranker_fallback"] = "openrouter_failed -> gigachat_lite"
                    return self._apply_llm_ranking(matches, candidates, ranking)
                errors.append(f"{giga_model}: invalid_json")
            except Exception as exc:
                errors.append(f"{giga_model}: {exc}")

        if generation_metadata is not None:
            generation_metadata["reranker_provider"] = "local"
            generation_metadata["reranker_model"] = "local_keyword_vector"
            generation_metadata["reranker_errors"] = errors[:8]
        return matches

    def _build_rerank_prompt(self, question: str, candidates: list[dict[str, Any]]) -> str:
        payload = {
            "question": question[:2500],
            "instructions": (
                "Rank candidates by usefulness for answering the question. "
                "Prefer exact error text, tool names, settings, button names, and direct explanations from course materials. "
                "For practical questions prefer chunks with concrete actions, exact conditions, values, commands, logs, checks, or examples. "
                "Lower the score for chunks that only mention the broad topic but do not contain a usable instruction. "
                "If the user asks several sub-questions, keep candidates that cover different sub-questions instead of many duplicates from one topic. "
                "For each selected candidate include a short supporting_quote copied from the chunk, covered_terms, missing_terms and reason. "
                "The supporting_quote must directly support the answer, not merely mention a broad topic. "
                "If there is no short direct quote in the chunk, return use=false or score below 0.2; such a chunk cannot be strong evidence. "
                "If the chunk is not useful set use=false or score below 0.2. Use score 0.0 to 1.0. Return at most 8 candidates."
            ),
            "return_schema": {
                "ranking": [
                    {
                        "index": 1,
                        "use": True,
                        "score": 0.95,
                        "reason": "directly explains the exact error",
                        "supporting_quote": "short quote from the chunk",
                        "covered_terms": ["term"],
                        "missing_terms": [],
                    }
                ]
            },
            "candidates": [],
        }
        for index, item in enumerate(candidates, start=1):
            metadata = item.get("metadata") or {}
            payload["candidates"].append(
                {
                    "index": index,
                    "filename": item.get("filename") or "unknown",
                    "chunk_index": item.get("chunk_index"),
                    "course": metadata.get("course"),
                    "local_score": round(float(item.get("rerank_score") or 0), 4),
                    "text": (item.get("content") or "")[:1200],
                }
            )
        return json.dumps(payload, ensure_ascii=False)

    def _parse_rerank_response(self, response: str, max_index: int) -> list[dict[str, Any]]:
        text = (response or "").strip()
        if not text:
            return []
        match = re.search(r"\{.*\}", text, flags=re.DOTALL)
        if not match:
            match = re.search(r"\[.*\]", text, flags=re.DOTALL)
        if match:
            text = match.group(0)
        try:
            data = json.loads(text)
        except json.JSONDecodeError:
            return []

        if isinstance(data, list):
            raw_ranking = data
        elif isinstance(data, dict):
            raw_ranking = data.get("ranking") or data.get("ranked") or data.get("results") or []
        else:
            return []
        ranking: list[dict[str, Any]] = []
        seen: set[int] = set()
        for position, item in enumerate(raw_ranking, start=1):
            details: dict[str, Any] = {}
            if isinstance(item, int):
                index = item
                score = max(0.0, 1.0 - (position - 1) * 0.08)
            elif isinstance(item, dict):
                use_value = item.get("use", item.get("useful", True))
                if isinstance(use_value, str) and use_value.lower() in {"false", "no", "нет", "0"}:
                    continue
                if use_value is False:
                    continue
                try:
                    index = int(item.get("index") or item.get("candidate") or item.get("id"))
                except (TypeError, ValueError):
                    continue
                try:
                    score = float(item.get("score", max(0.0, 1.0 - (position - 1) * 0.08)))
                except (TypeError, ValueError):
                    score = max(0.0, 1.0 - (position - 1) * 0.08)
                details = {
                    "reason": str(item.get("reason") or "")[:240],
                    "supporting_quote": str(item.get("supporting_quote") or item.get("quote") or "")[:360],
                    "covered_terms": [str(term)[:80] for term in (item.get("covered_terms") or [])[:12]]
                    if isinstance(item.get("covered_terms"), list)
                    else [],
                    "missing_terms": [str(term)[:80] for term in (item.get("missing_terms") or [])[:12]]
                    if isinstance(item.get("missing_terms"), list)
                    else [],
                }
                if not details["supporting_quote"] and score >= 0.2:
                    continue
            else:
                continue
            if index < 1 or index > max_index or index in seen:
                continue
            if score < 0.2:
                continue
            seen.add(index)
            ranking.append({"index": index, "score": min(max(score, 0.0), 1.0), **details})
            if len(ranking) >= self.settings.rag_match_count:
                break
        return ranking

    def _apply_llm_ranking(
        self,
        matches: list[dict[str, Any]],
        candidates: list[dict[str, Any]],
        ranking: list[dict[str, Any]],
    ) -> list[dict[str, Any]]:
        ranked = []
        used_ids = set()
        for position, decision in enumerate(ranking, start=1):
            candidate_index = int(decision.get("index") or 0)
            score = float(decision.get("score") or 0.0)
            item = candidates[candidate_index - 1]
            item_id = str(item.get("id") or f"{item.get('filename')}:{item.get('chunk_index')}")
            if item_id in used_ids:
                continue
            used_ids.add(item_id)
            item["llm_rerank_score"] = score
            item["llm_rerank_reason"] = decision.get("reason") or ""
            item["supporting_quote"] = decision.get("supporting_quote") or ""
            item["llm_covered_terms"] = decision.get("covered_terms") or []
            item["llm_missing_terms"] = decision.get("missing_terms") or []
            item["rerank_score"] = max(float(item.get("rerank_score") or 0), score) + max(0, 10 - position) * 0.01
            ranked.append(item)

        for item in matches:
            item_id = str(item.get("id") or f"{item.get('filename')}:{item.get('chunk_index')}")
            if item_id in used_ids:
                continue
            used_ids.add(item_id)
            ranked.append(item)
        return ranked

    def _build_debug_payload(
        self,
        question: str,
        search_queries: list[str],
        matches: list[dict[str, Any]],
        course: str | None,
        official_pages: list[OfficialDocPage] | None = None,
    ) -> dict[str, Any]:
        top_matches = []
        for item in (matches or [])[:8]:
            metadata = item.get("metadata") or {}
            top_matches.append(
                {
                    "filename": item.get("filename") or "unknown",
                    "chunk_index": item.get("chunk_index"),
                    "course": metadata.get("course"),
                    "source_type": metadata.get("source_type"),
                    "score": round(float(item.get("rerank_score") or 0), 4),
                    "vector": round(float(item.get("similarity") or 0), 4),
                    "keywords": round(float(item.get("keyword_score") or item.get("text_rank") or 0), 4),
                    "phrase": round(float(item.get("phrase_score") or 0), 4),
                    "exact": round(float(item.get("exact_score") or 0), 4),
                    "action": round(float(item.get("actionability_score") or 0), 4),
                    "llm": round(float(item.get("llm_rerank_score") or 0), 4),
                    "llm_reason": item.get("llm_rerank_reason") or "",
                    "supporting_quote": item.get("supporting_quote") or "",
                    "support_tier": item.get("support_tier") or "",
                    "covered_anchor": item.get("covered_anchor_terms") or [],
                    "missing_anchor": item.get("missing_anchor_terms") or [],
                    "covered_symptom": item.get("covered_symptom_terms") or [],
                    "missing_symptom": item.get("missing_symptom_terms") or [],
                    "covered_exact": item.get("covered_exact_terms") or [],
                    "missing_exact": item.get("missing_exact_terms") or [],
                    "source": item.get("search_source") or "hybrid",
                    "query_index": item.get("search_query_index"),
                    "query": item.get("search_query"),
                    "preview": " ".join((item.get("content") or "")[:420].split()),
                }
            )
        return {
            "question": question[:600],
            "exact_terms": self._extract_exact_terms(question)[:16],
            "course": course,
            "search_queries": search_queries,
            "top_matches": top_matches,
            "official_docs": [
                {"url": page.url, "title": page.title, "score": round(page.score, 4), "tier": self._official_doc_tier(page)}
                for page in (official_pages or [])
            ],
        }

    async def _official_docs_fallback(
        self,
        telegram_user_id: int,
        question: str,
        matches: list[dict[str, Any]],
        generation_metadata: dict[str, Any] | None,
        force: bool = False,
    ) -> list[OfficialDocPage]:
        if not self.settings.official_docs_enabled or not self.official_docs:
            return []
        if not self._needs_official_docs(question, matches, force=force):
            if generation_metadata is not None:
                generation_metadata["official_docs_used"] = False
                generation_metadata["official_docs_cache_hit"] = False
                generation_metadata["rag_confidence"] = self._rag_confidence(matches)
            return []

        try:
            pages = await self.official_docs.search(question)
        except Exception as exc:
            if generation_metadata is not None:
                generation_metadata["official_docs_error"] = str(exc)
                generation_metadata["official_docs_used"] = False
            return []
        raw_pages_count = len(pages)
        pages = self._filter_weak_official_docs(question, pages, matches=matches)

        if generation_metadata is not None:
            generation_metadata["official_docs_used"] = bool(pages)
            generation_metadata["official_docs_urls"] = [page.url for page in pages]
            generation_metadata["official_docs_tiers"] = [
                {"url": page.url, "tier": self._official_doc_tier(page)}
                for page in pages
            ]
            generation_metadata["official_docs_filtered"] = raw_pages_count - len(pages)
            generation_metadata["rag_confidence"] = self._rag_confidence(matches)
            generation_metadata["official_docs_cache_hit"] = bool(getattr(self.official_docs, "last_search_cache_hit", False))

        for page in pages:
            await self._cache_official_doc_page(telegram_user_id, page)
        return pages

    async def _official_docs_for_requirements(
        self,
        telegram_user_id: int,
        requirements: list[dict[str, Any]],
        matches: list[dict[str, Any]],
        recent_messages: list[dict[str, Any]],
        generation_metadata: dict[str, Any] | None,
        verify_official_docs: bool,
    ) -> dict[str, Any]:
        pages: list[OfficialDocPage] = []
        seen_urls: set[str] = set()
        routed_domains: list[str] = []
        per_question: list[dict[str, Any]] = []
        docs_queries: list[str] = []
        required_any = False
        filtered_total = 0
        cache_hit_any = False
        errors: list[str] = []

        for index, requirement in enumerate(requirements, start=1):
            base_query = str(requirement.get("query") or requirement.get("label") or "").strip()
            if not base_query:
                continue
            docs_query = self._official_docs_search_question(
                base_query,
                recent_messages,
                include_history=verify_official_docs,
            )
            should_verify = self._should_verify_with_official_docs(docs_query)
            force = verify_official_docs or should_verify
            domains = (
                self.official_docs.route_domains(docs_query)
                if self.official_docs and self.settings.official_docs_enabled
                else []
            )
            docs_queries.append(docs_query)
            routed_domains.extend(domains)

            temp_metadata: dict[str, Any] = {}
            item_pages = await self._official_docs_fallback(
                telegram_user_id=telegram_user_id,
                question=docs_query,
                matches=matches,
                generation_metadata=temp_metadata,
                force=force,
            )
            item_used = bool(item_pages)
            item_required = bool(force or temp_metadata.get("official_docs_used"))
            required_any = required_any or item_required
            filtered_total += int(temp_metadata.get("official_docs_filtered") or 0)
            cache_hit_any = cache_hit_any or bool(temp_metadata.get("official_docs_cache_hit"))
            if temp_metadata.get("official_docs_error"):
                errors.append(str(temp_metadata["official_docs_error"])[:240])

            item_urls: list[str] = []
            for page in item_pages:
                item_urls.append(page.url)
                if page.url in seen_urls:
                    continue
                seen_urls.add(page.url)
                pages.append(page)
            per_question.append(
                {
                    "index": index,
                    "query": docs_query[:500],
                    "required": item_required,
                    "used": item_used,
                    "routed_domains": domains,
                    "urls": item_urls,
                    "filtered": int(temp_metadata.get("official_docs_filtered") or 0),
                    "cache_hit": bool(temp_metadata.get("official_docs_cache_hit")),
                }
            )

        if generation_metadata is not None:
            generation_metadata["official_docs_used"] = bool(pages)
            generation_metadata["official_docs_urls"] = [page.url for page in pages]
            generation_metadata["official_docs_tiers"] = [
                {"url": page.url, "tier": self._official_doc_tier(page)}
                for page in pages
            ]
            generation_metadata["official_docs_filtered"] = filtered_total
            generation_metadata["official_docs_cache_hit"] = cache_hit_any
            generation_metadata["rag_confidence"] = self._rag_confidence(matches)
            if errors:
                generation_metadata["official_docs_error"] = "; ".join(errors[:3])

        return {
            "pages": pages[: self.settings.official_docs_max_pages],
            "query": "\n".join(self._unique_texts(docs_queries))[:2000],
            "required": required_any,
            "routed_domains": self._unique_texts(routed_domains)[:6],
            "per_question": per_question,
        }

    def _filter_weak_official_docs(
        self,
        question: str,
        pages: list[OfficialDocPage],
        matches: list[dict[str, Any]] | None = None,
    ) -> list[OfficialDocPage]:
        if not pages:
            return []
        material_relevance = self._source_relevance(question, matches or []) if matches else {}
        has_useful_material = str(material_relevance.get("evidence_level") or "none") in {"strong", "partial"}
        scored_pages = []
        for page in pages:
            if has_useful_material and self._is_generic_official_doc_page(page):
                continue
            quality = self._official_doc_quality_score(question, page)
            if quality < 0.32:
                continue
            scored_pages.append((quality, page))
        scored_pages.sort(key=lambda item: item[0], reverse=True)
        return [page for _, page in scored_pages[: self.settings.official_docs_max_pages]]

    def _official_doc_quality_score(self, question: str, page: OfficialDocPage) -> float:
        text = f"{page.title}\n{page.url}\n{page.text[:6000]}".lower()
        if self._is_unrelated_http_request_credentials_doc(question, page):
            return 0.0
        if self._is_n8n_http_request_auth_question(question) and self._is_unrelated_n8n_credentials_doc(text):
            return 0.0
        exact_ui_markers = self._exact_ui_required_markers(question)
        if exact_ui_markers and not all(self._topic_token_in_haystack(marker, text) for marker in exact_ui_markers):
            return 0.0
        if self._is_match_documents_docs_question(question):
            exact_markers = (
                "match_documents",
                "supabase vector store",
                "vectorstoresupabase",
                "n8n-nodes-langchain.vectorstoresupabase",
                "query_embedding",
                "pgvector",
                "rpc",
            )
            if "automatic-embeddings" in text:
                return 0.0
            if not any(marker in text for marker in exact_markers):
                return 0.0
        query_tokens = [token for token in self._tokens(question) if len(token) > 2 and not token.isdigit()]
        generic_tokens = {
            "документация",
            "официальная",
            "официальной",
            "docs",
            "как",
            "что",
            "есть",
            "сейчас",
            "настроить",
            "проверить",
            "исправить",
        }
        useful_tokens = [token for token in query_tokens if token not in generic_tokens]
        hits = sum(1 for token in useful_tokens[:18] if token in text)
        token_score = hits / max(min(len(useful_tokens), 18), 1)

        requirement_score = 0.0
        for group in self._official_doc_term_groups(question):
            if any(term in text for term in group):
                requirement_score += 0.18
        requirement_score = min(requirement_score, 0.45)

        score = token_score * 0.55 + min(float(page.score), 2.0) * 0.15 + requirement_score
        if self._is_generic_official_doc_page(page):
            score -= 0.35
        if self._is_specific_official_doc_page(page):
            score += 0.12
        return max(score, 0.0)

    def _is_n8n_http_request_auth_question(self, question: str) -> bool:
        lower = question.lower()
        has_auth_error = any(marker in lower for marker in ("authorization failed", "unauthorized", "401"))
        has_http_request = any(marker in lower for marker in ("http request", "httprequest", "n8n-nodes-base.httprequest"))
        has_n8n_context = "n8n" in lower or "execute step" in lower or "nodeapierror" in lower
        return has_auth_error and has_http_request and has_n8n_context

    def _is_unrelated_n8n_credentials_doc(self, text: str) -> bool:
        path_or_title_markers = (
            "/integrations/builtin/credentials/",
            "/deploy/host-n8n/",
            "/credentials/mailcheck",
            "mailcheck",
            "environment variables",
        )
        if not any(marker in text for marker in path_or_title_markers):
            return False
        exact_http_request_markers = (
            "http request",
            "httprequest",
            "n8n-nodes-base.httprequest",
            "/integrations/builtin/core-nodes/n8n-nodes-base.httprequest",
        )
        return not any(marker in text for marker in exact_http_request_markers)

    def _is_match_documents_docs_question(self, question: str) -> bool:
        lower = question.lower()
        return "match_documents" in lower or (
            "supabase" in lower and "vector store" in lower
        )

    def _official_doc_term_groups(self, question: str) -> list[tuple[str, ...]]:
        lower = question.lower()
        groups: list[tuple[str, ...]] = []
        if any(term in lower for term in ("if", "filter", "услов", "фильтр", "condition")):
            groups.append(("if", "filter", "condition", "услов", "фильтр"))
        if any(term in lower for term in ("лог", "logs", "execution", "debug", "output", "input")):
            groups.append(("logs", "execution", "executions", "debug", "output", "input", "лог"))
        if any(term in lower for term in ("webhook", "вебхук")):
            groups.append(("webhook", "webhooks", "вебхук"))
        if any(term in lower for term in ("api", "endpoint", "token", "токен", "ключ")):
            groups.append(("api", "endpoint", "token", "authorization", "auth", "токен"))
        if any(term in lower for term in ("credentials", "credential", "authorization", "auth", "http request", "httprequest", "авторизац")):
            groups.append(("http request", "httprequest", "credentials", "credential", "authorization", "auth", "token", "api", "endpoint", "токен"))
        if any(term in lower for term in ("payment", "оплат", "счет", "счёт", "invoice", "robokassa", "yookassa")):
            groups.append(("payment", "invoice", "оплат", "счет", "счёт", "receipt"))
        return groups

    def _is_unrelated_http_request_credentials_doc(self, question: str, page: OfficialDocPage) -> bool:
        if not self._is_http_request_credentials_question(question):
            return False
        lower_question = question.lower()
        page_key = f"{page.title}\n{page.url}".lower()
        if ("pagination" in page_key or "пагинац" in page_key) and not any(
            marker in lower_question for marker in ("pagination", "пагинац")
        ):
            return True
        user_management_markers = ("user management", "/user-management/", "пользовател")
        if any(marker in page_key for marker in user_management_markers):
            return True
        return False

    def _is_http_request_credentials_question(self, question: str) -> bool:
        lower = question.lower()
        has_http_request = any(
            marker in lower
            for marker in (
                "http request",
                "httprequest",
                "n8n-nodes-base.httprequest",
            )
        )
        has_auth_context = any(
            marker in lower
            for marker in (
                "credentials",
                "credential",
                "authorization",
                "auth",
                "unauthorized",
                "401",
                "токен",
                "token",
                "ключ",
                "авторизац",
                "учетн",
                "учётн",
            )
        )
        return has_http_request and has_auth_context

    def _is_generic_official_doc_page(self, page: OfficialDocPage) -> bool:
        parsed_path = page.url.lower().rstrip("/")
        title = (page.title or "").lower()
        generic_url_markers = (
            "docs.n8n.io",
            "/migration",
            "migration-checklist",
            "breaking-changes",
            "changelog",
            "/release",
            "/releases",
            "/overview",
            "/getting-started",
            "choose-how-to-use-n8n",
            "build-your-first-workflow",
            "try-it-out",
            "quickstart",
        )
        if parsed_path in {"https://docs.n8n.io", "https://docs.n8n.io/"}:
            return True
        if any(marker in parsed_path for marker in generic_url_markers[1:]):
            return True
        return any(
            marker in title
            for marker in (
                "migration",
                "breaking changes",
                "overview",
                "getting started",
                "choose how to use",
                "first workflow",
                "quickstart",
            )
        )

    def _official_doc_tier(self, page: OfficialDocPage) -> str:
        if self._is_generic_official_doc_page(page):
            return "docs_generic"
        if self._is_specific_official_doc_page(page):
            return "docs_specific"
        return "docs_generic"

    def _is_specific_official_doc_page(self, page: OfficialDocPage) -> bool:
        path = page.url.lower()
        specific_markers = (
            "/integrations/",
            "/code/",
            "/api/",
            "/webhooks",
            "/nodes/",
            "/credentials",
            "/developers/",
            "/payments/",
            "/using-api/",
            "/process-payments/",
            "/reference/",
        )
        return any(marker in path for marker in specific_markers)

    def _official_docs_search_question(
        self,
        question: str,
        recent_messages: list[dict[str, Any]],
        include_history: bool = False,
    ) -> str:
        compact_question = self._compact_official_docs_query(question)
        text = question.lower()
        docs_markers = ("документац", "официальн", "на сайте", "docs", "api docs")
        service_terms = (
            "n8n",
            "supabase",
            "docker",
            "openai",
            "anthropic",
            "claude",
            "claude code",
            "код клод",
            "клод код",
            "python",
            "tilda",
            "тильд",
            "тилд",
            "robokassa",
            "робокасс",
            "yoomoney",
            "юmoney",
            "юмани",
            "юмоней",
            "yookassa",
            "юkassa",
            "юкасс",
            "gigachat",
            "giga chat",
            "гигачат",
            "гига чат",
            "yandexgpt",
            "yandex gpt",
            "яндексgpt",
            "яндекс gpt",
            "яндекс гпт",
            "yandex ai studio",
            "ai studio",
            "аистуди",
        )
        if not include_history and not any(marker in text for marker in docs_markers):
            return compact_question
        if any(term in text for term in service_terms):
            return compact_question

        history_parts = []
        for message in recent_messages[-6:]:
            content = " ".join((message.get("content") or "").split())
            if not content:
                continue
            history_parts.append(f"{message.get('role') or 'message'}: {content[:300]}")
        history = "\n".join(history_parts)[-1200:]
        if not history:
            return compact_question
        return f"{compact_question}\nКонтекст текущей темы для выбора документации:\n{history}"

    def _compact_official_docs_query(self, question: str) -> str:
        text = " ".join(str(question or "").split())
        if not text:
            return ""
        lower = text.lower()
        terms: list[str] = []

        def add(term: str) -> None:
            normalized = " ".join(str(term or "").strip().split())
            if normalized and normalized.lower() not in {item.lower() for item in terms}:
                terms.append(normalized)

        phrase_markers = (
            "supabase vector store",
            "match_documents",
            "match documents",
            "query_embedding",
            "pgvector",
            "quickpay/confirm",
            "quickpay-form",
            "paymentType",
            "sha1_hash",
            "sign",
            "webhook",
            "callback",
            "api",
            "endpoint",
            "token",
            "authorization",
            "bearer",
            "execution",
            "production url",
            "test url",
            "publish",
            "execute workflow",
        )
        for marker in phrase_markers:
            if marker.lower() in lower:
                add(marker)

        service_markers = (
            "n8n",
            "supabase",
            "docker",
            "openai",
            "anthropic",
            "claude",
            "tilda",
            "robokassa",
            "yoomoney",
            "юmoney",
            "юмани",
            "yookassa",
            "юkassa",
            "юкасс",
            "gigachat",
            "гигачат",
            "yandexgpt",
            "яндекс gpt",
            "ai studio",
        )
        for marker in service_markers:
            if marker in lower:
                add(marker)

        for token in re.findall(r"[A-Za-z][A-Za-z0-9_.:/-]{2,}|\d{3,}", text):
            if token.lower() in {"error", "documents", "returned", "expected", "message", "image", "photo"}:
                continue
            add(token)

        russian_markers = (
            "ошибка",
            "документация",
            "официальная документация",
            "оплата",
            "платеж",
            "платёж",
            "уведомление",
            "подпись",
            "вебхук",
            "ключ",
            "токен",
            "ссылка",
            "форма",
            "интеграция",
            "настройка",
        )
        for marker in russian_markers:
            if marker in lower:
                add(marker)

        if len(terms) >= 2:
            return " ".join(terms[:28])
        return text[:900]

    def _needs_official_docs(self, question: str, matches: list[dict[str, Any]], force: bool = False) -> bool:
        if force:
            return True
        text = question.lower()
        if self._is_budget_condition_question(question):
            explicit_docs_markers = ("документац", "официальн", "на сайте", "docs", "как сейчас", "актуальн")
            if not any(marker in text for marker in explicit_docs_markers):
                return False
        docs_markers = (
            "документац",
            "официальн",
            "на сайте",
            "docs",
            "help center",
        )
        service_terms = (
            "n8n",
            "supabase",
            "docker",
            "openai",
            "anthropic",
            "claude",
            "claude code",
            "код клод",
            "клод код",
            "python",
            "tilda",
            "тильд",
            "тилд",
            "robokassa",
            "робокасс",
            "yoomoney",
            "юmoney",
            "юмани",
            "юмоней",
            "yookassa",
            "юkassa",
            "юкасс",
            "gigachat",
            "giga chat",
            "гигачат",
            "гига чат",
            "yandexgpt",
            "yandex gpt",
            "яндексgpt",
            "яндекс gpt",
            "яндекс гпт",
            "yandex ai studio",
            "ai studio",
            "аистуди",
        )
        if any(marker in text for marker in docs_markers) and any(term in text for term in service_terms):
            return True
        docs_terms = (
            "match_documents",
            "supabase vector store",
            "pgvector",
            "docs.",
            "api",
            "docker",
            "openai",
            "anthropic",
            "claude",
            "claude code",
            "код клод",
            "клод код",
            "python",
            "tilda",
            "тильда",
            "тилда",
            "robokassa",
            "робокасса",
            "робокасс",
            "yoomoney",
            "юмани",
            "юмоней",
            "юmoney",
            "yookassa",
            "юкасса",
            "юкасс",
            "юkassa",
            "gigachat",
            "giga chat",
            "гигачат",
            "гига чат",
            "yandexgpt",
            "yandex gpt",
            "яндексgpt",
            "яндекс gpt",
            "яндекс гпт",
            "yandex ai studio",
            "ai studio",
            "аистуди",
        )
        if any(term in text for term in docs_terms):
            return True
        return self._rag_confidence(matches) < self.settings.official_docs_min_rag_score

    def _should_verify_with_official_docs(self, question: str) -> bool:
        text = question.lower()
        if self._looks_like_n8n_ui_question(question):
            return True
        explicit_docs_markers = (
            "документац",
            "официальн",
            "на сайте",
            "docs",
            "help center",
            "как сейчас",
            "актуальн",
            "последн",
            "изменил",
            "обновил",
        )
        if self._is_budget_condition_question(question) and not any(marker in text for marker in explicit_docs_markers):
            return False
        service_terms = (
            "n8n",
            "supabase",
            "claude",
            "claude code",
            "код клод",
            "клод код",
            "tilda",
            "тильд",
            "тилд",
            "robokassa",
            "робокасс",
            "yoomoney",
            "юmoney",
            "юмани",
            "юмоней",
            "yookassa",
            "юkassa",
            "юкасс",
            "gigachat",
            "giga chat",
            "гигачат",
            "гига чат",
            "yandexgpt",
            "yandex gpt",
            "яндексgpt",
            "яндекс gpt",
            "яндекс гпт",
            "yandex ai studio",
            "ai studio",
            "аистуди",
        )
        has_service = any(term in text for term in service_terms)
        has_explicit_docs = any(marker in text for marker in explicit_docs_markers)
        if has_explicit_docs and has_service:
            return True
        routine_course_terms = (
            "фильтр",
            "услов",
            "бюджет",
            "budget",
            "не пуст",
            "больше 0",
            "больше нуля",
            "лог",
            "logs",
            "execution",
            "роутер",
            "router",
            "switch",
        )
        high_risk_terms = (
            "match_documents",
            "vector store",
            "pgvector",
            "rpc",
            "endpoint",
            "webhook",
            "вебхук",
            "callback",
            "54-фз",
            "токен",
            "ключ",
            "api key",
            "api-ключ",
        )
        if has_service and any(term in text for term in high_risk_terms):
            return True
        if any(term in text for term in routine_course_terms) and not has_explicit_docs:
            return False
        volatile_terms = (
            "api",
            "webhook",
            "вебхук",
            "документац",
            "официальн",
            "интеграц",
            "оплат",
            "платеж",
            "платёж",
            "ссылк",
            "токен",
            "ключ",
            "ошибк",
            "настро",
            "подключ",
            "метод",
            "endpoint",
            "vector",
            "vector store",
            "pgvector",
            "match_documents",
            "rpc",
            "функц",
            "callback",
            "уведом",
            "чек",
            "54-фз",
        )
        return has_service and has_explicit_docs and any(term in text for term in volatile_terms)

    async def refresh_stale_official_docs(self, telegram_user_id: int) -> dict[str, int]:
        if not self.settings.official_docs_enabled or not self.official_docs:
            return {"checked": 0, "refreshed": 0, "failed": 0, "skipped": 0}
        rows = (
            self.supabase.table("documents")
            .select("id,filename,metadata,uploaded_at")
            .eq("workspace_id", self._workspace_id())
            .eq("status", "active")
            .limit(1000)
            .execute()
            .data
            or []
        )
        cutoff = datetime.now(timezone.utc) - timedelta(days=self.settings.official_docs_refresh_interval_days)
        checked = refreshed = failed = skipped = 0
        for row in rows:
            metadata = row.get("metadata") or {}
            if metadata.get("source_type") != "official_docs":
                continue
            checked += 1
            url = metadata.get("url")
            domain = metadata.get("domain")
            if not url:
                skipped += 1
                continue
            last_checked = self._parse_datetime(
                metadata.get("last_checked_at") or metadata.get("cached_at") or row.get("uploaded_at")
            )
            if last_checked and last_checked > cutoff:
                skipped += 1
                continue
            if refreshed >= self.settings.official_docs_refresh_limit:
                skipped += 1
                continue
            try:
                page = await self.official_docs.fetch_url(url, domain)
                await self._cache_official_doc_page(telegram_user_id, page, refresh_reason="scheduled")
                refreshed += 1
            except Exception:
                failed += 1
        return {"checked": checked, "refreshed": refreshed, "failed": failed, "skipped": skipped}

    async def cache_official_doc_url(self, telegram_user_id: int, url: str) -> OfficialDocPage:
        if not self.settings.official_docs_enabled or not self.official_docs:
            raise RuntimeError("Official docs are disabled")
        page = await self.official_docs.fetch_url(url)
        await self._cache_official_doc_page(telegram_user_id, page, refresh_reason="manual")
        return page

    def _parse_datetime(self, value: Any) -> datetime | None:
        if not value:
            return None
        if isinstance(value, datetime):
            return value if value.tzinfo else value.replace(tzinfo=timezone.utc)
        try:
            parsed = datetime.fromisoformat(str(value).replace("Z", "+00:00"))
        except ValueError:
            return None
        return parsed if parsed.tzinfo else parsed.replace(tzinfo=timezone.utc)

    def _rag_confidence(self, matches: list[dict[str, Any]]) -> float:
        if not matches:
            return 0.0
        top = matches[:3]
        best = max(float(item.get("rerank_score") or item.get("similarity") or 0) for item in top)
        coverage = min(len(top), 3) / 3
        return round((best * 0.75) + (coverage * 0.25), 4)

    def _rag_confidence_level(self, confidence: float, matches: list[dict[str, Any]]) -> str:
        if not matches or confidence < 0.45:
            return "low"
        if confidence < 0.72:
            return "medium"
        return "high"

    def _source_guardrail_note(
        self,
        question: str,
        confidence_level: str,
        has_official_docs: bool,
        docs_required: bool,
        context_discarded: bool = False,
    ) -> str:
        if docs_required and has_official_docs:
            return (
                "Вопрос относится к сервису, API, оплатам, webhook, ошибкам или актуальным настройкам. "
                "Обязательно сверяй ответ с блоком официальной документации. Если материалы курса и документация расходятся, "
                "прямо скажи об этом и ориентируйся на официальную документацию. "
                "Если пользователь спрашивает, что сказано в документации, раздели ответ по смыслу: что есть в материалах, что прямо подтверждено official docs, что осталось неясным."
            )
        if docs_required and not has_official_docs:
            return (
                "Вопрос требует актуальной официальной документации, но найти её не удалось. "
                "Не выдавай догадки за факт. Если точного подтверждения нет в RAG-контексте, попроси ссылку, скриншот, текст ошибки или уточнение."
            )
        if confidence_level == "low":
            if self._can_answer_from_general_knowledge(question):
                return (
                    "Это похоже на общий вопрос, который не требует материалов базы. "
                    "Можно ответить из общих знаний, но не ссылайся на материалы и не пиши «по материалам». "
                    "Если вопрос окажется связан с курсом, документами, API, ошибкой или настройками, попроси источник или уточнение."
                )
            if context_discarded:
                return (
                    "Найденные RAG-чанки тематически не совпали с вопросом и были отброшены. "
                    "Не ссылайся на материалы и не пиши «по материалам». Скажи, что в загруженной базе нет точного ответа по этой теме. "
                    "После этого помоги как обычный деловой помощник: уточни вводные, укажи 2-4 практичных следующих шага, не делай уверенных технических выводов без данных, "
                    "не используй водяные фразы вроде «вызывает разные шаги» и не обещай невозможное."
                )
            return (
                "Найденные чанки слабо подтверждают ответ. Не придумывай детали. "
                "Скажи, что в базе нет точного ответа, и предложи, какие данные прислать для проверки."
            )
        if confidence_level == "medium":
            return (
                "Контекст частично подходит. Отвечай осторожно: отделяй подтверждённое материалами от предположений."
            )
        return "Контекст выглядит достаточно релевантным. Всё равно не добавляй неподтверждённые детали."

    async def _verify_answer_if_needed(
        self,
        answer: str,
        question: str,
        context: str,
        official_context: str,
        confidence_level: str,
        answer_quality: str,
        requirements: list[dict[str, Any]] | None,
        answer_patterns: list[dict[str, Any]] | None,
        source_relevance: dict[str, Any] | None = None,
        evidence_cards: list[dict[str, Any]] | None = None,
        generation_metadata: dict[str, Any] | None = None,
    ) -> str:
        if not answer.strip():
            return answer
        needs_quality_gate = self._answer_needs_quality_gate(answer, question, requirements or [], answer_patterns or [])
        if not needs_quality_gate:
            if generation_metadata is not None:
                generation_metadata["answer_verification_skipped_reason"] = "not_risky"
            return answer

        source_text = (
            f"RAG context:\n{context or 'No relevant RAG context.'}\n\n"
            f"Official docs context:\n{official_context or 'No official docs context.'}"
        )
        requirements_text = self._format_answer_requirements(requirements or [])
        patterns_text = self._format_answer_patterns(answer_patterns or [])
        evidence_text = (
            f"Source relevance:\n{self._format_source_relevance(source_relevance or {})}\n\n"
            f"Evidence rules:\n{self._format_evidence_rules(source_relevance or {}, evidence_cards or [])}\n\n"
            f"Evidence cards:\n{self._format_evidence_cards(evidence_cards or [])}"
        )
        verifier_prompt = (
            "You are a strict factual verifier and practical editor for a RAG Telegram bot. "
            "Rewrite the answer in Russian so that every concrete claim is supported by the provided RAG context, "
            "official docs context, or is clearly marked as an assumption. "
            "Use the evidence cards as a higher-priority grounding contract than broad RAG context. "
            "If evidence_level is weak or none, the draft must not present material-based claims as confirmed. "
            "If answer_mode is say_missing_evidence or say_admin_info_missing, the final answer must say that the exact fragment is missing in the knowledge base. "
            "If the draft says or implies 'по материалам' while evidence is weak or none, remove that wording and rewrite the answer as not confirmed by the base. "
            "Also check whether the answer can be applied by a human: it must include the concrete action, the check/result, "
            "and all required parts when the sources support them. "
            "If the question asks how to configure, fix, or verify something, do not replace exact values with vague words. "
            "For example, if the user asks about a numeric budget equal to zero, use the exact condition budget > 0 or 'Бюджет больше 0' when this follows from the question/context. "
            "Remove repeated instructions: if two sentences say the same action, keep the clearer one with the exact condition or value. "
            "If the draft is too general, rewrite it once into a short but complete practical answer. "
            "For organizational course questions about lesson schedule, lesson release dates, deadlines, final project submission, certificates, access, credits, module count, or course rules, do not invent requirements. "
            "If the provided sources do not explicitly confirm the answer, replace that part with a short statement that the exact information is missing and should be checked with the course administrator/curator or personal account. "
            "Never invent MVP requirements, repository submission rules, deadlines, certificates, or grading criteria from general knowledge. "
            "If sources do not contain enough information, say exactly what is missing and ask for the needed screenshot, error text, workflow, setting, or link. "
            "If the draft contains SQL, code, API parameters, or configuration names, verify them especially strictly. "
            "Never invent full n8n workflow JSON, node type names, credential names, table names, URLs, API parameters, or exact node configs unless the question or sources explicitly provide them. "
            "If the sources support only a direction, give field-level steps in the interface and ask for an exported workflow or lesson fragment for exact JSON/config. "
            "If the answer contains a terminal command, Docker command, npm/npx command, curl command, or multi-line command, make sure it is complete and copy-pasteable. "
            "Do not leave a command ending with a trailing backslash unless the next line continues it. For Docker run commands, the image name must be present at the end. "
            "If you cannot confirm the exact command from the sources, do not invent a full command; ask for the missing environment or say what needs to be checked. "
            "For n8n Supabase Vector Store and match_documents: match_documents is not built into Supabase; it is a user-created RPC function. "
            "Reject dynamic SQL examples with table_name, id_column, content_column, or EXECUTE format unless the sources explicitly require them. "
            "Never use a content/text column as the vector column in similarity expressions; similarity must use the embedding/vector column. "
            "For PostgreSQL pgvector SQL, do not use cosine_similarity unless the sources explicitly define such a custom function. Prefer the pgvector distance operator <=>. "
            "Do not hardcode vector dimensions such as vector(1536) unless the question or sources explicitly confirm that dimension; otherwise say vector(N) and explain that N must match the embedding model. "
            "Keep the tone friendly and businesslike. Avoid decorative markdown and long lists. Do not add a sources section. "
            "Return only the final answer text."
        )
        user_prompt = (
            f"Confidence level: {confidence_level}\n\n"
            f"Required answer parts:\n{requirements_text}\n\n"
            f"Answer patterns:\n{patterns_text}\n\n"
            f"Evidence:\n{evidence_text[:5000]}\n\n"
            f"Question:\n{question}\n\n"
            f"Draft answer:\n{answer}\n\n"
            f"Sources:\n{source_text[:9000]}"
        )
        checked = await self._run_answer_verifier(
            verifier_prompt,
            user_prompt[: self.settings.max_context_chars],
            generation_metadata,
        )
        if not checked:
            return answer

        checked = (checked or "").strip()
        if generation_metadata is not None:
            if needs_quality_gate:
                generation_metadata["answer_quality_gate"] = "practicality"
        return checked or answer

    async def _run_answer_verifier(
        self,
        system_prompt: str,
        user_prompt: str,
        generation_metadata: dict[str, Any] | None,
    ) -> str:
        provider = (self.settings.answer_verifier_provider or "auto").strip().lower()
        if provider == "off":
            if generation_metadata is not None:
                generation_metadata["answer_verification_skipped_reason"] = "verifier_off"
            return ""

        errors: list[str] = []
        if provider in {"auto", "gigachat", "max"}:
            model = self.settings.answer_verifier_gigachat_model or self.settings.gigachat_max_model
            try:
                checked = await self.gigachat.answer(system_prompt, user_prompt, model=model)
                if generation_metadata is not None:
                    generation_metadata["answer_verification"] = "gigachat"
                    generation_metadata["answer_verification_model"] = model
                return (checked or "").strip()
            except Exception as exc:
                errors.append(f"gigachat:{model}: {exc}")
                if provider in {"gigachat", "max"}:
                    if generation_metadata is not None:
                        generation_metadata["answer_verification"] = "failed"
                        generation_metadata["answer_verification_error"] = "; ".join(errors[:3])
                    return ""

        if provider in {"auto", "openrouter"} and self.openrouter:
            model = self.settings.answer_verifier_openrouter_model or self.settings.openrouter_default_model
            try:
                checked = await self.openrouter.answer(system_prompt, user_prompt, model)
                if generation_metadata is not None:
                    generation_metadata["answer_verification"] = "openrouter"
                    generation_metadata["answer_verification_model"] = model
                    if errors:
                        generation_metadata["answer_verification_fallback"] = "gigachat_failed -> openrouter"
                return (checked or "").strip()
            except Exception as exc:
                errors.append(f"openrouter:{model}: {exc}")

        if generation_metadata is not None:
            generation_metadata["answer_verification"] = "failed"
            generation_metadata["answer_verification_error"] = "; ".join(errors[:3])
        return ""

    def _answer_needs_quality_gate(
        self,
        answer: str,
        question: str,
        requirements: list[dict[str, Any]],
        answer_patterns: list[dict[str, Any]],
    ) -> bool:
        lower_question = question.lower()
        lower_answer = answer.lower()
        pattern_ids = {str(item.get("id") or "") for item in answer_patterns}

        if len(requirements) >= 3 and (len(question) > 240 or len(answer) > 900 or len(answer) < 700):
            return True
        if any(item.get("strict_admin") for item in requirements):
            return True
        if pattern_ids & {"course_admin", "docs_check", "outdated_interface"}:
            return True
        if "project_or_diploma" in pattern_ids and self._is_strict_admin_question(question):
            return True
        if self._should_verify_with_official_docs(question):
            return True
        if self._has_technical_snippet(answer):
            return True
        if any(marker in lower_question for marker in ("api", "webhook", "вебхук", "endpoint", "токен", "ключ", "документац", "официальн", "docker", "докер", "терминал", "terminal", "команд", "установ", "запуск", "npm", "npx")):
            return True

        if "budget" in lower_question or "бюджет" in lower_question:
            asks_zero_budget = "0" in lower_question or "ноль" in lower_question or "нул" in lower_question
            if asks_zero_budget and not any(marker in lower_answer for marker in ("> 0", "больше 0", "больше нуля")):
                return True

        if pattern_ids & {"setup", "fix", "error", "workflow_review"}:
            action_words = (
                "постав",
                "укаж",
                "выбер",
                "открой",
                "добав",
                "замен",
                "включ",
                "создай",
                "проверь",
            )
            detail_markers = (">", "=", "{{", "true", "false", "sql", "json", "лог", "execution", "output")
            has_action = any(word in lower_answer for word in action_words)
            has_detail = any(marker in lower_answer for marker in detail_markers) or bool(re.search(r"\d+", answer))
            if not (has_action and has_detail):
                return True

        if pattern_ids & {"logs_check"} and not any(marker in lower_answer for marker in ("лог", "logs", "execution", "output", "input", "true", "false")):
            return True

        generic_phrases = (
            "обычно это включает",
            "рекомендуется проверить",
            "следуйте документации",
            "необходимо проанализировать",
            "может быть связано с различными причинами",
        )
        return any(phrase in lower_answer for phrase in generic_phrases)

    def _has_technical_snippet(self, answer: str) -> bool:
        lower = answer.lower()
        markers = (
            "create or replace function",
            "returns table",
            "language sql",
            "select ",
            "insert ",
            "update ",
            "curl ",
            "docker ",
            "docker run",
            "docker compose",
            "npm ",
            "npx ",
            "terminal",
            "терминал",
            "json",
            "{{",
            "vector(",
            "<=>",
            "cosine_similarity",
            "api",
            "webhook",
        )
        return any(marker in lower for marker in markers)

    async def _cache_official_doc_page(
        self,
        telegram_user_id: int,
        page: OfficialDocPage,
        refresh_reason: str = "answer",
    ) -> None:
        text = page.text.strip()
        if len(text) < 300:
            return
        now = datetime.now(timezone.utc).isoformat()
        metadata = {
            "source_type": "official_docs",
            "url": page.url,
            "domain": page.domain,
            "title": page.title,
            "official_docs_score": page.score,
            "cache_ttl_hours": self.settings.official_docs_cache_ttl_hours,
            "cached_at": now,
            "last_checked_at": now,
            "refresh_reason": refresh_reason,
        }
        document_key = self._normalize_document_key(f"official_docs::{page.url}")
        try:
            await self.ingest_document(
                telegram_user_id=telegram_user_id,
                filename=f"official_docs_{page.domain}_{page.title or page.url}".replace("/", "_")[:180],
                file_type="html",
                text=f"URL: {page.url}\nTitle: {page.title}\n\n{text}",
                metadata=metadata,
                document_key=document_key,
            )
        except Exception:
            return

    def _clean_answer_for_question(self, answer: str, question: str) -> str:
        if not answer:
            return answer
        answer = self._strip_model_artifacts(answer)
        lower_question = question.lower()
        if "бюджет" in lower_question and "> 0" in answer:
            answer = re.sub(r"\s*\([^)]*>+\s*1[^)]*\)", "", answer)
            answer = re.sub(r"\s+или\s*>+\s*1[^.?!\n]*", "", answer, flags=re.IGNORECASE)
            answer = re.sub(r"\s+или\s+«?больше»?\s+1[^.?!\n]*", "", answer, flags=re.IGNORECASE)
            answer = answer.replace("или больше 1", "")
            answer = answer.replace("или «Больше 1»", "")
        if "match_documents" in lower_question:
            answer = self._sanitize_match_documents_answer(answer)
            answer = re.sub(
                r"match_documents\s*[—-]\s*встроенная функция Supabase pgvector",
                "match_documents — RPC-функция, которую нужно создать вручную",
                answer,
                flags=re.IGNORECASE,
            )
            answer = answer.replace("match_documents — встроенная функция Supabase pgvector", "match_documents — RPC-функция, которую нужно создать вручную")
        if self._looks_like_pg_function_result_type_error(lower_question):
            answer = self._sanitize_pg_function_result_type_answer(answer)
        answer = self._ensure_visible_error_subject(answer, question)
        answer = self._sanitize_authorization_failed_answer(answer, question)
        if "debug rag" in lower_question or "/debug_last" in lower_question:
            answer = re.sub(
                r"В режиме Debug RAG в n8n[^.\n]*\.",
                "В Debug RAG этого Telegram-бота нужно смотреть блок «Официальная документация», URL страниц и список найденных чанков.",
                answer,
                flags=re.IGNORECASE,
            )
        return answer

    def _strip_model_artifacts(self, answer: str) -> str:
        cleaned = (answer or "").strip()
        if not cleaned:
            return cleaned

        answer_match = re.search(r"(?im)^\s*answer\s*:\s*", cleaned)
        if answer_match:
            cleaned = cleaned[answer_match.end() :].strip()

        cleaned = re.sub(r'^\s*["\',;{}\]\)]+', "", cleaned).strip()
        cut_markers = (
            r"(?im)^\s*sources\s*:\s*$",
            r"(?im)^\s*источники\s*:\s*$",
            r"(?im)^\s*rag context\s*:\s*$",
            r"(?im)^\s*rag-контекст\s*:\s*$",
            r"(?im)^\s*раг-контекст\s*:\s*$",
            r"(?im)^\s*official docs context\s*:\s*$",
            r"(?im)^\s*source context\s*:\s*$",
        )
        cut_positions = [match.start() for pattern in cut_markers for match in [re.search(pattern, cleaned)] if match]
        if cut_positions:
            cleaned = cleaned[: min(cut_positions)].strip()

        cleaned = re.sub(r"(?im)^\s*\[source\s+\d+:[^\n]*(?:\n|$)", "", cleaned).strip()
        return cleaned

    def _sanitize_technical_answer(
        self,
        answer: str,
        question: str,
        generation_metadata: dict[str, Any] | None = None,
    ) -> str:
        sanitized = answer
        lower_question = question.lower()
        lower_answer = answer.lower()
        is_compound_question = bool(generation_metadata and len(generation_metadata.get("question_tasks") or []) > 1)
        is_pg_function_result_type_error = self._looks_like_pg_function_result_type_error(lower_question)
        if is_pg_function_result_type_error:
            sanitized = self._sanitize_pg_function_result_type_answer(sanitized)
            lower_answer = sanitized.lower()
        if not is_pg_function_result_type_error and (
            any(marker in lower_question for marker in ("match_documents", "vector store", "pgvector", "supabase"))
            or self._answer_contains_pgvector_sql(lower_answer)
        ):
            if is_compound_question:
                sanitized = self._sanitize_pgvector_sql_in_compound_answer(sanitized)
            else:
                sanitized = self._sanitize_pgvector_sql_answer(sanitized)
        sanitized = self._sanitize_unreachable_service_advice(sanitized, question, generation_metadata)
        sanitized = self._sanitize_node_recreation_advice(sanitized, question, generation_metadata)
        sanitized = self._sanitize_unsupported_workflow_json(sanitized, question, generation_metadata)
        sanitized = self._sanitize_context_dependent_answer(sanitized, question, generation_metadata)
        if sanitized != answer and generation_metadata is not None:
            generation_metadata["technical_answer_sanitized"] = True
        return sanitized

    def _sanitize_unreachable_service_advice(
        self,
        answer: str,
        question: str,
        generation_metadata: dict[str, Any] | None = None,
    ) -> str:
        if not self._looks_like_service_unreachable(question):
            return answer
        pieces = re.split(r"(?<=[.!?])(\s+)", answer)
        kept: list[str] = []
        removed = False
        forbidden_markers = (
            "execution",
            "executions",
            "execute workflow",
            "input/output",
            "input output",
            "output ноды",
            "input ноды",
            "тестовые данные",
            "загрузите тестовые",
            "запустите workflow",
            "запустите воркфлоу",
        )
        for index in range(0, len(pieces), 2):
            sentence = pieces[index]
            separator = pieces[index + 1] if index + 1 < len(pieces) else ""
            lower_sentence = sentence.lower()
            if any(marker in lower_sentence for marker in forbidden_markers):
                removed = True
                continue
            kept.append(sentence + separator)

        sanitized = re.sub(r"\s{2,}", " ", "".join(kept)).strip()
        lower_sanitized = sanitized.lower()
        required_checks = (
            ("docker ps", "статус контейнера"),
            ("docker logs", "логи"),
            ("порт", "port"),
            ("firewall", "фаервол", "security group"),
        )
        if not all(any(marker in lower_sanitized for marker in group) for group in required_checks[:3]):
            safe_note = (
                "Для такой ошибки сначала проверьте серверный уровень: `docker ps` или статус процесса, "
                "`docker logs` за момент ошибки, проброс и прослушивание порта 5678, а также firewall/security group. "
                "Журнал запусков внутри n8n стоит смотреть только после того, как сам интерфейс n8n открывается."
            )
            sanitized = f"{sanitized}\n\n{safe_note}".strip() if sanitized else safe_note
            removed = True
        if removed and generation_metadata is not None:
            generation_metadata["unreachable_service_advice_sanitized"] = True
        return sanitized or answer

    def _sanitize_context_dependent_answer(
        self,
        answer: str,
        question: str,
        generation_metadata: dict[str, Any] | None = None,
    ) -> str:
        if not self._context_dependent_answer_requested(question):
            return answer
        sanitized = answer
        generic_patterns = (
            r"(?is)\bЗагрузите\s+тестовые\s+данные[^.?!]*(?:[.?!]|$)",
            r"(?is)\bПопробуйте\s+загрузить\s+небольшие\s+тестовые\s+данные[^.?!]*(?:[.?!]|$)",
            r"(?is)\bЕсли\s+после\s+выполнения\s+указанных\s+шагов[^.?!]*(?:[.?!]|$)",
            r"(?is)\bЕсли\s+после\s+этого\s+проблема\s+не\s+решится[^.?!]*(?:[.?!]|$)",
            r"(?is)\bчтобы\s+мы\s+могли\s+глубже\s+разобраться[^.?!]*(?:[.?!]|$)",
        )
        for pattern in generic_patterns:
            sanitized = re.sub(pattern, " ", sanitized)
        sanitized = re.sub(r"\n{3,}", "\n\n", sanitized).strip()

        if len(sanitized) <= 1050:
            if sanitized != answer and generation_metadata is not None:
                generation_metadata["context_dependent_answer_sanitized"] = True
            return sanitized

        sentences = re.split(r"(?<=[.!?])\s+", sanitized)
        keep: list[str] = []
        priority_markers = (
            "разбира",
            "вопрос",
            "скрин",
            "видно",
            "нод",
            "узел",
            "соедин",
            "подключ",
            "не удал",
            "не пересозд",
            "сначала",
            "проверь",
            "execute step",
        )
        for sentence in sentences:
            stripped = sentence.strip()
            if not stripped:
                continue
            lower = stripped.lower()
            if any(marker in lower for marker in priority_markers):
                keep.append(stripped)
            if len(" ".join(keep)) >= 850 or len(keep) >= 5:
                break
        if keep:
            sanitized = " ".join(keep)
        if generation_metadata is not None and sanitized != answer:
            generation_metadata["context_dependent_answer_sanitized"] = True
        return sanitized.strip() or answer

    def _context_dependent_answer_requested(self, question: str) -> bool:
        lower = " ".join((question or "").lower().split())
        return any(
            marker in lower
            for marker in (
                "кратко понять смысл пересланного вопроса",
                "разбор намерения",
                "что он хотел",
                "что она хотела",
                "что они хотели",
                "что разбирают",
                "о чем вопрос",
                "о чём вопрос",
                "что тут имелось",
                "что здесь имелось",
            )
        )

    def _sanitize_unsupported_workflow_json(
        self,
        answer: str,
        question: str,
        generation_metadata: dict[str, Any] | None = None,
    ) -> str:
        if not self._answer_contains_n8n_workflow_json(answer):
            return answer
        if self._question_requests_exact_workflow_json(question):
            return answer

        removed = False

        def replace_fence(match: re.Match[str]) -> str:
            nonlocal removed
            body = match.group(2) or ""
            if self._looks_like_n8n_workflow_json_block(body):
                removed = True
                return ""
            return match.group(0)

        sanitized = re.sub(r"```([a-z0-9_-]+)?\s*\n(.*?)```", replace_fence, answer, flags=re.IGNORECASE | re.DOTALL)
        if not removed and self._looks_like_n8n_workflow_json_block(answer):
            sanitized = ""
            removed = True

        if not removed:
            return answer

        note = (
            "Точный JSON workflow без исходного экспорта, материала или официальной инструкции не привожу: "
            "в таком блоке легко выдумать типы нод, credentials, поля и связи.\n\n"
            "Безопаснее идти по настройкам в интерфейсе: определить триггер, проверить входные данные, настроить следующую ноду, "
            "запустить тест и сверить input/output. Для точного JSON пришлите экспорт workflow, скрин настроек или фрагмент урока."
        )
        sanitized = re.sub(r"\n{3,}", "\n\n", sanitized).strip()
        if note.lower() not in sanitized.lower():
            sanitized = f"{sanitized}\n\n{note}".strip() if sanitized else note
        if generation_metadata is not None:
            generation_metadata["workflow_json_sanitized"] = True
        return sanitized

    def _answer_contains_n8n_workflow_json(self, answer: str) -> bool:
        lower = (answer or "").lower()
        return (
            "n8n-nodes-" in lower
            or ("\"nodes\"" in lower and "\"connections\"" in lower)
            or ("'nodes'" in lower and "'connections'" in lower)
        )

    def _looks_like_n8n_workflow_json_block(self, text: str) -> bool:
        lower = (text or "").lower()
        if "n8n-nodes-" in lower:
            return True
        return (
            any(marker in lower for marker in ("\"nodes\"", "'nodes'", "nodes:"))
            and any(marker in lower for marker in ("\"connections\"", "'connections'", "connections:"))
            and any(marker in lower for marker in ("\"type\"", "'type'", "type:"))
        )

    def _question_requests_exact_workflow_json(self, question: str) -> bool:
        lower = (question or "").lower()
        exact_markers = (
            "json workflow",
            "workflow json",
            "json воркфлоу",
            "воркфлоу json",
            "экспорт workflow",
            "экспорт воркфлоу",
            "экспортируй workflow",
            "экспортируй воркфлоу",
            "готовый json",
            "полный json",
        )
        return any(marker in lower for marker in exact_markers)

    def _ensure_visible_error_subject(self, answer: str, question: str) -> str:
        error_phrase = self._visible_error_phrase(question)
        if not error_phrase:
            return answer
        lower_answer = answer.lower()
        if error_phrase.lower() in lower_answer:
            if "студент" in question.lower() and "студент" not in lower_answer:
                return f"Студент спрашивает про ошибку {error_phrase}. {answer.strip()}"
            return answer
        subject = f"Студент спрашивает про ошибку {error_phrase}." if "студент" in question.lower() else f"Речь про ошибку {error_phrase}."
        return f"{subject} {answer.strip()}".strip()

    def _visible_error_phrase(self, question: str) -> str:
        text = self._guardrail_user_intent_text(question)
        exact_phrases = (
            "Authorization failed",
            "Unauthorized",
            "Bad request",
            "Error searching for documents",
            "NodeApiError",
        )
        lower = text.lower()
        for phrase in exact_phrases:
            if phrase.lower() in lower:
                return phrase
        code_match = re.search(r"\b(?:HTTP\s*)?(?:40[0134]|42P\d{2}|42804|500|502|503)\b", text, flags=re.IGNORECASE)
        if code_match:
            return code_match.group(0)
        return ""

    def _sanitize_authorization_failed_answer(self, answer: str, question: str) -> str:
        if "authorization failed" not in (question or "").lower():
            return answer
        sanitized = re.sub(
            r"(?is)\s*Если\s+проблема\s+сохраняется[^.?!]*(?:[.?!]|$)(?:\s*Если\s+ничего\s+не\s+помогает[^.?!]*(?:[.?!]|$))?",
            " ",
            answer,
        )
        sanitized = re.sub(
            r"(?is)\s*Если\s+ничего\s+не\s+помогает[^.?!]*(?:[.?!]|$)",
            " ",
            sanitized,
        )
        if "credentials" not in sanitized.lower():
            first_sentence = re.search(r"^(.+?[.!?])(\s+|$)", sanitized.strip(), flags=re.DOTALL)
            note = "В первую очередь проверьте credentials, выбранные в ноде, и актуальность токена."
            if first_sentence:
                insert_at = first_sentence.end(1)
                sanitized = f"{sanitized[:insert_at]} {note}{sanitized[insert_at:]}"
            else:
                sanitized = f"{note} {sanitized}".strip()
        return re.sub(r"\n{3,}", "\n\n", sanitized).strip()

    def _sanitize_node_recreation_advice(
        self,
        answer: str,
        question: str,
        generation_metadata: dict[str, Any] | None = None,
    ) -> str:
        combined = f"{question}\n{answer}".lower()
        if not any(marker in combined for marker in ("n8n", "node", "workflow", "нода", "ноду", "узел", "узла")):
            return answer
        if not any(marker in answer.lower() for marker in ("удал", "пересозд", "delete", "recreate")):
            answer_mentions_recreation = False
        else:
            answer_mentions_recreation = True

        pieces = re.split(r"(?<=[.!?])(\s+)", answer)
        kept: list[str] = []
        removed = False
        if answer_mentions_recreation:
            for index in range(0, len(pieces), 2):
                sentence = pieces[index]
                separator = pieces[index + 1] if index + 1 < len(pieces) else ""
                if self._sentence_recommends_node_recreation(sentence):
                    removed = True
                    continue
                kept.append(sentence + separator)
        else:
            kept = [answer]

        guardrail_question = self._guardrail_user_intent_text(question)
        question_lower = guardrail_question.lower()
        answer_lower = answer.lower()
        asks_recreation = self._sentence_recommends_node_recreation(guardrail_question)
        asks_connection = any(marker in question_lower for marker in ("соедин", "подключ", "connect", "connection"))
        already_safe = "не удал" in answer_lower and "сначала" in answer_lower
        already_answers_connection = not asks_connection or "соедин" in answer_lower
        if not removed and not asks_recreation and not asks_connection:
            return answer
        if not removed and not asks_recreation and already_answers_connection:
            return answer
        if not removed and already_safe and already_answers_connection:
            return answer

        if self._context_dependent_answer_requested(question):
            safe_note = (
                "По смыслу тут спрашивают, должны ли ноды быть соединены и стоит ли пересоздавать узел. "
                "Да, нужные выходы должны быть подключены к подходящим входам; удалять или пересоздавать ноду первым шагом не стоит. "
                "Сначала проверьте линии подключения, обязательные поля, credentials, модель, Dimensions и результат Execute step."
            )
        else:
            safe_note = (
                "Да, ноды должны соединяться: нужный выход одной ноды должен быть подключен к подходящему входу другой. "
                "Не удалять и не пересоздавать ноду первым шагом. "
                "Сначала проверьте, что нужный выход одной ноды подключен к входу другой, нет красных обязательных полей, выбраны правильные credentials, модель и размерность, затем запустите Execute step. "
                "Пересоздание имеет смысл только в самом конце, если после проверки соединений и настроек интерфейс явно не сохраняет связь."
            )
        sanitized = re.sub(r"\s{2,}", " ", "".join(kept)).strip()
        sanitized = f"{sanitized}\n\n{safe_note}".strip() if sanitized else safe_note
        if generation_metadata is not None:
            generation_metadata["node_recreation_advice_sanitized"] = True
        return sanitized

    def _guardrail_user_intent_text(self, question: str) -> str:
        text = re.sub(r"\[IMAGE_CONTEXT\].*?\[/IMAGE_CONTEXT\]", " ", question, flags=re.IGNORECASE | re.DOTALL)
        text = re.sub(r"\[IMAGE_CONTEXT\].*$", " ", text, flags=re.IGNORECASE | re.DOTALL)
        text = re.sub(
            r"Текст\s+и\s+контекст\s+с\s+изображения\s*:.*?(?=\n\s*\[[A-Z_]+\]|\Z)",
            " ",
            text,
            flags=re.IGNORECASE | re.DOTALL,
        )
        text = re.sub(r"Распознанный\s+текст/контекст(?:\s+изображения)?\s*:.*$", " ", text, flags=re.IGNORECASE | re.DOTALL)
        return " ".join(text.split())

    def _sentence_recommends_node_recreation(self, sentence: str) -> bool:
        lower = sentence.lower()
        if "не удал" in lower or "не пересозд" in lower or "do not delete" in lower:
            return False
        russian_recreate = ("удал" in lower and ("созда" in lower or "заново" in lower)) or "пересозд" in lower
        english_recreate = "recreate" in lower or ("delete" in lower and ("create" in lower or "new node" in lower))
        return russian_recreate or english_recreate

    def _looks_like_pg_function_result_type_error(self, text: str) -> bool:
        lower = text.lower()
        return (
            "42804" in lower
            and "structure of query does not match function result type" in lower
            and ("returned type" in lower or "expected type" in lower)
        )

    def _sanitize_pg_function_result_type_answer(self, answer: str) -> str:
        lower = answer.lower()
        unsafe_markers = (
            "alter table",
            "alter column",
            "id::bigint",
            "where id::bigint",
            "измените тип данных столбца",
            "изменить тип данных столбца",
            "измените тип данных колонки",
            "изменить тип данных колонки",
            "изменить тип данных в колонке",
            "измените тип данных в запросе",
            "если в запросе используется тип integer, измените его на bigint",
            "изменить определение столбца в базе данных с bigint на integer",
        )
        required_markers = ("42804", "function result type", "returns table", "select")
        if not any(marker in lower for marker in unsafe_markers) and all(marker in lower for marker in required_markers):
            return answer
        return (
            "В сообщении или на скриншоте видна ошибка PostgreSQL 42804: `structure of query does not match function result type`. "
            "Она обычно означает не то, что нужно менять тип колонки в таблице, а то, что SQL-функция объявила один набор возвращаемых колонок, а `select` внутри функции возвращает другой тип или другой порядок колонок.\n\n"
            "Что проверить:\n"
            "1. Откройте RPC-функцию, которую вызывает узел поиска документов. В n8n Supabase Vector Store это часто `match_documents` или похожая функция.\n"
            "2. Сравните блок `returns table (...)` с `select` внутри функции: количество колонок, порядок и тип каждой колонки должны совпадать один в один.\n"
            "3. Если в ошибке сказано `Returned type integer does not match expected type bigint in column 1`, значит первая колонка в `select` сейчас возвращает `integer`, а в `returns table` объявлен `bigint`. Исправлять нужно именно сигнатуру функции или явный cast в `select`, а не всю таблицу вслепую.\n"
            "4. Если это функция для pgvector-поиска, проверьте ещё, что similarity считается по колонке embedding/vector через `<=>`, а размерность `vector(N)` совпадает с embedding-моделью.\n\n"
            "Безопасная проверка после правки: выполните функцию в SQL Editor с тестовым embedding и убедитесь, что она возвращает строки без 42804. Если не уверены, пришлите текст функции `match_documents`/RPC целиком: по нему можно точно сказать, какая колонка не совпадает."
        )

    def _sanitize_command_formatting(
        self,
        answer: str,
        generation_metadata: dict[str, Any] | None = None,
    ) -> str:
        sanitized = answer
        fence_count = sanitized.count("```")
        if fence_count == 1:
            fence_pos = sanitized.find("```")
            before = sanitized[:fence_pos]
            command_before = bool(re.search(r"(?im)^\s*(docker|npm|npx|curl|python|pip|git|ollama|supabase)\b", before))
            if command_before:
                sanitized = sanitized.replace("```", "", 1)
            else:
                sanitized = sanitized.rstrip() + "\n```"
        elif fence_count % 2 == 1:
            sanitized = sanitized.rstrip() + "\n```"

        lines = sanitized.splitlines()
        fixed_lines: list[str] = []
        changed = sanitized != answer
        for index, line in enumerate(lines):
            stripped = line.rstrip()
            next_nonempty = next((item.strip() for item in lines[index + 1 :] if item.strip()), "")
            if stripped.endswith("\\") and not next_nonempty.startswith(("-", "--")) and not self._looks_like_command_continuation(next_nonempty):
                stripped = stripped.rstrip("\\").rstrip()
                changed = True
            fixed_lines.append(stripped)

        sanitized = "\n".join(fixed_lines).strip()
        if changed and generation_metadata is not None:
            generation_metadata["command_formatting_sanitized"] = True
        return sanitized

    def _normalize_answer_text(
        self,
        answer: str,
        generation_metadata: dict[str, Any] | None = None,
    ) -> str:
        if not answer:
            return answer
        sanitized = (
            answer.replace("\u00a0", " ")
            .replace("\u202f", " ")
            .replace("\u2007", " ")
            .replace("\u200b", "")
            .replace("\u2010", "-")
            .replace("\u2011", "-")
            .replace("\u2012", "-")
        )
        sanitized = re.sub(r"\bпо-умолчанию\b", "по умолчанию", sanitized, flags=re.IGNORECASE)
        sanitized = re.sub(r"[ \t]{2,}", " ", sanitized)
        if sanitized != answer and generation_metadata is not None:
            generation_metadata["answer_text_normalized"] = True
        return sanitized

    def _sanitize_answer_markdown(
        self,
        answer: str,
        generation_metadata: dict[str, Any] | None = None,
    ) -> str:
        if not answer:
            return answer
        changed = False
        in_code_fence = False
        cleaned_lines: list[str] = []
        for raw_line in answer.splitlines():
            line = raw_line.rstrip()
            if line.strip().startswith("```"):
                in_code_fence = not in_code_fence
                cleaned_lines.append(line)
                continue
            if in_code_fence:
                cleaned_lines.append(line)
                continue

            cleaned = re.sub(r"^\s{0,3}#{1,6}\s+", "", line)
            cleaned = re.sub(r"(?<!\w)\s*#{1,6}\s+", " ", cleaned)
            if re.fullmatch(r"\s*[-*_]{3,}\s*", cleaned):
                changed = True
                continue
            cleaned = re.sub(r"\*\*([^*\n]+)\*\*", r"\1", cleaned)
            cleaned = re.sub(r"__([^_\n]+)__", r"\1", cleaned)
            cleaned = re.sub(r"(?<!\*)\*([^*\n]+)\*(?!\*)", r"\1", cleaned)
            if cleaned != line:
                changed = True
            cleaned_lines.append(cleaned)

        sanitized = re.sub(r"\n{3,}", "\n\n", "\n".join(cleaned_lines)).strip()
        if changed and generation_metadata is not None:
            generation_metadata["answer_markdown_sanitized"] = True
        return sanitized

    def _looks_like_command_continuation(self, text: str) -> bool:
        if not text:
            return False
        lower = text.lower()
        return lower.startswith(("-", "--", "docker.", "docker/", "ghcr.io/", "http://", "https://")) or "/" in text or ":" in text

    def _answer_contains_pgvector_sql(self, lower_answer: str) -> bool:
        return (
            "match_documents" in lower_answer
            and (
                "create or replace function" in lower_answer
                or "create function" in lower_answer
                or "returns table" in lower_answer
                or "pgvector" in lower_answer
                or "query_embedding" in lower_answer
            )
        )

    def _sanitize_pgvector_sql_answer(self, answer: str) -> str:
        lower_answer = answer.lower()
        unsafe_markers = (
            "cosine_similarity",
            "vector(1536)",
            "vector(3072)",
            "vector(1024)",
            "query_embedding vector(1536)",
            "query_embedding vector(3072)",
        )
        if self._has_invalid_match_documents_sql(answer):
            return self._safe_match_documents_answer()
        if not any(marker in lower_answer for marker in unsafe_markers):
            return answer
        if "match_documents" in lower_answer:
            return self._safe_match_documents_answer()
        return (
            "В ответе нужен SQL для pgvector, но точную размерность embeddings и схему таблицы нельзя надёжно вывести из вопроса.\n\n"
            "Безопасное правило такое: в PostgreSQL с pgvector обычно используют оператор расстояния `<=>`, а не `cosine_similarity`, если такая функция не создана отдельно в вашей базе. Размерность `vector(N)` должна совпадать с embedding-моделью.\n\n"
            "Проверьте в Supabase: включено ли расширение `vector`, как называется колонка с embedding и какая у неё размерность. После этого SQL нужно собрать под вашу таблицу, а не копировать универсальный пример."
        )

    def _sanitize_pgvector_sql_in_compound_answer(self, answer: str) -> str:
        if not self._has_invalid_match_documents_sql(answer):
            return answer

        replacement = (
            "Для `match_documents` нужен безопасный RPC под вашу таблицу: функция не встроена в Supabase, "
            "её создают вручную, а поиск должен идти по колонке `embedding` через оператор pgvector `<=>`. "
            "Размерность `vector(N)`, тип `id` и названия полей нужно брать из вашей схемы."
        )

        sanitized = re.sub(
            r"```(?:sql)?\s*.*?match_documents.*?```",
            replacement,
            answer,
            flags=re.IGNORECASE | re.DOTALL,
        )
        if sanitized == answer:
            sanitized = re.sub(
                r"create\s+(?:or\s+replace\s+)?function\s+(?:public\.)?match_documents\b.*?(?:\$\$;|;\s*(?=\n\s*\d+[.)]|\n\n|$))",
                replacement,
                answer,
                flags=re.IGNORECASE | re.DOTALL,
            )
        if sanitized == answer:
            return answer
        return sanitized

    def _has_invalid_match_documents_sql(self, answer: str) -> bool:
        lower_answer = answer.lower()
        if "match_documents" not in lower_answer:
            return False
        has_sql = "create or replace function" in lower_answer or "create function" in lower_answer or "returns table" in lower_answer
        if not has_sql:
            return False
        unsafe_markers = (
            "cosine_similarity",
            "table_name text",
            "id_column text",
            "content_column text",
            "execute format",
            "d ->> 'embedding'",
            "d->>'embedding'",
            "documents ->> 'embedding'",
            "embedding')::vector",
            "'embedding'::vector",
        )
        if any(marker in lower_answer for marker in unsafe_markers):
            return True
        for dim in re.findall(r"vector\s*\(\s*(\d+)\s*\)", lower_answer):
            try:
                if int(dim) != int(self.settings.ollama_embedding_dim):
                    return True
            except ValueError:
                return True
        if "<=>" not in answer:
            return True
        if "returns table" in lower_answer and not re.search(
            r"returns\s+table\s*\([^)]*similarity\s+(?:float|double precision|real)[^)]*\)\s*language",
            lower_answer,
            flags=re.DOTALL,
        ):
            return True
        function_match = re.search(
            r"create\s+(?:or\s+replace\s+)?function\s+(?:public\.)?match_documents\b(?P<body>.*?)(?:\$\$;|;)",
            answer,
            flags=re.IGNORECASE | re.DOTALL,
        )
        if function_match and not self._balanced_parentheses(function_match.group("body")):
            return True
        return False

    def _balanced_parentheses(self, text: str) -> bool:
        balance = 0
        in_single_quote = False
        previous = ""
        for char in text:
            if char == "'" and previous != "\\":
                in_single_quote = not in_single_quote
            if in_single_quote:
                previous = char
                continue
            if char == "(":
                balance += 1
            elif char == ")":
                balance -= 1
                if balance < 0:
                    return False
            previous = char
        return balance == 0

    def _deduplicate_answer(self, answer: str) -> str:
        if not answer:
            return answer
        lines = answer.splitlines()
        cleaned_lines: list[str] = []
        seen_lines: set[str] = set()
        previous_budget_condition = False

        for raw_line in lines:
            line = raw_line.rstrip()
            normalized = self._normalize_answer_line(line)
            if normalized and normalized in seen_lines:
                continue
            is_budget_condition = self._line_has_budget_condition(line)
            if is_budget_condition and previous_budget_condition:
                continue
            if normalized:
                seen_lines.add(normalized)
            cleaned_lines.append(line)
            if line.strip():
                previous_budget_condition = is_budget_condition

        text = "\n".join(cleaned_lines)
        text = self._deduplicate_sentences_in_paragraphs(text)
        text = re.sub(r"\n{3,}", "\n\n", text).strip()
        return text

    def _normalize_answer_line(self, line: str) -> str:
        normalized = line.strip().lower()
        normalized = re.sub(r"^\s*[-*•]?\s*\d+[.)]\s*", "", normalized)
        normalized = normalized.replace("`", "").replace('"', "").replace("«", "").replace("»", "")
        normalized = re.sub(r"\s+", " ", normalized)
        normalized = re.sub(r"[.?!:;,\s]+$", "", normalized)
        normalized = normalized.replace("бюджет больше 0", "budget > 0")
        normalized = normalized.replace("budget>0", "budget > 0")
        return normalized

    def _line_has_budget_condition(self, line: str) -> bool:
        lower = line.lower().replace("`", "")
        if "budget > 0" in lower or "budget>0" in lower:
            return True
        return "бюджет" in lower and ("больше 0" in lower or "больше нуля" in lower)

    def _deduplicate_sentences_in_paragraphs(self, text: str) -> str:
        paragraphs = text.split("\n\n")
        result: list[str] = []
        for paragraph in paragraphs:
            if "\n" in paragraph:
                result.append(paragraph)
                continue
            sentences = re.split(r"(?<=[.!?])\s+", paragraph.strip())
            seen: set[str] = set()
            kept: list[str] = []
            for sentence in sentences:
                normalized = self._normalize_answer_line(sentence)
                if not normalized:
                    continue
                if normalized in seen:
                    continue
                seen.add(normalized)
                kept.append(sentence)
            result.append(" ".join(kept) if kept else paragraph)
        return "\n\n".join(result)

    def _sanitize_match_documents_answer(self, answer: str) -> str:
        lower_answer = answer.lower()
        unsafe_markers = (
            "table_name text",
            "id_column text",
            "content_column text",
            "execute format",
            "format('select %i",
            "format(\"select %i",
        )
        if not any(marker in lower_answer for marker in unsafe_markers):
            return answer

        return self._safe_match_documents_answer()

    def _safe_match_documents_answer(self) -> str:
        return (
            "Ошибка означает, что n8n пытается вызвать RPC-функцию match_documents, "
            "а в вашей базе Supabase такой функции нет или её сигнатура не совпадает с тем, что ждёт узел Supabase Vector Store.\n\n"
            "match_documents не встроена в Supabase. Её создают вручную под свою таблицу, свои поля и размерность embeddings.\n\n"
            "Сначала включите pgvector:\n\n"
            "```sql\n"
            "create extension if not exists vector;\n\n"
            "```\n\n"
            "Безопасный шаблон выглядит так. Для этого бота с Ollama nomic-embed-text обычно нужна размерность vector(768). Если вы используете другую embedding-модель, замените 768 на её размерность, а названия таблицы и полей берите из вашей схемы. В текущей схеме этого проекта embeddings лежат в `public.chunks`, а не в `public.documents`:\n\n"
            "```sql\n"
            "create or replace function public.match_documents(\n"
            "  query_embedding vector(768),\n"
            "  match_count int default 5,\n"
            "  filter jsonb default '{}'\n"
            ")\n"
            "returns table (\n"
            "  id uuid,\n"
            "  content text,\n"
            "  metadata jsonb,\n"
            "  similarity float\n"
            ")\n"
            "language sql stable\n"
            "as $$\n"
            "  select\n"
            "    chunks.id,\n"
            "    chunks.content,\n"
            "    chunks.metadata,\n"
            "    1 - (chunks.embedding <=> query_embedding) as similarity\n"
            "  from public.chunks\n"
            "  where chunks.is_active = true\n"
            "    and chunks.embedding is not null\n"
            "    and (filter = '{}'::jsonb or chunks.metadata @> filter)\n"
            "  order by chunks.embedding <=> query_embedding\n"
            "  limit match_count;\n"
            "$$;\n\n"
            "```\n\n"
            "Проверить, что функция появилась, можно так:\n\n"
            "```sql\n"
            "select proname\n"
            "from pg_proc\n"
            "where proname = 'match_documents';\n"
            "```\n\n"
            "Главное: сравнение должно идти по колонке `chunks.embedding`, а не по `content`. "
            "Если у вашей таблицы другие названия колонок, другой тип id или данные лежат не в `chunks`, их нужно заменить в SQL."
        )

    def _append_sources(
        self,
        answer: str,
        matches: list[dict[str, Any]],
        official_pages: list[OfficialDocPage] | None = None,
        source_relevance: dict[str, Any] | None = None,
        question: str | None = None,
    ) -> str:
        sources = []
        seen = set()
        seen_files = set()
        source_candidates = []
        has_live_official_pages = bool(official_pages)
        has_material_support = self._source_relevance_has_material_support(source_relevance)
        grounded_question = bool(question and self._requires_source_grounding(question))

        def source_item_supported(item: dict[str, Any]) -> bool:
            if not question:
                return True
            item_relevance = self._source_relevance(question, [item])
            if not item_relevance.get("relevant"):
                return False
            evidence_level = str(item_relevance.get("evidence_level") or "none")
            support_tier = str(item_relevance.get("support_tier") or "")
            if grounded_question and evidence_level not in {"strong", "partial"}:
                return False
            if grounded_question:
                quote = item.get("supporting_quote") or self._supporting_quote_for_question(question, item.get("content") or "")
                if not quote:
                    return False
                item["supporting_quote"] = quote
                item["support_tier"] = support_tier or self._source_support_tier(evidence_level)
            return True

        if has_material_support:
            for item in matches or []:
                metadata = item.get("metadata") or {}
                if has_live_official_pages and metadata.get("source_type") == "official_docs":
                    continue
                if not source_item_supported(item):
                    continue
                filename = item.get("filename") or "unknown"
                if filename not in seen_files:
                    source_candidates.append(item)
                    seen_files.add(filename)
                if len(source_candidates) >= 3:
                    break
            if len(source_candidates) < 3:
                for item in matches or []:
                    metadata = item.get("metadata") or {}
                    if has_live_official_pages and metadata.get("source_type") == "official_docs":
                        continue
                    if item in source_candidates:
                        continue
                    if not source_item_supported(item):
                        continue
                    source_candidates.append(item)
                    if len(source_candidates) >= 3:
                        break

        for item in source_candidates[:3]:
            filename = item.get("filename") or "unknown"
            chunk_index = item.get("chunk_index")
            metadata = item.get("metadata") or {}
            course = metadata.get("course")
            key = (filename, chunk_index, course)
            if key in seen:
                continue
            seen.add(key)
            chunk_text = f", чанк {chunk_index}" if chunk_index is not None else ""
            course_text = f", курс: {course}" if course else ""
            sources.append(f"{filename}{chunk_text}{course_text}")
            if len(sources) >= 3:
                break

        for page in official_pages or []:
            if has_material_support and self._is_generic_official_doc_page(page):
                continue
            key = ("official", page.url)
            if key in seen:
                continue
            seen.add(key)
            sources.append(page.url)
            if len(sources) >= 5:
                break

        if not sources:
            return answer.strip()
        has_material_sources = bool(source_candidates[:3])
        has_official_sources = bool(official_pages)
        source_label = self._source_label(
            source_relevance,
            has_material_sources=has_material_sources,
            has_official_sources=has_official_sources,
        )
        return f"{answer.strip()}\n\n{source_label}: " + "; ".join(sources)

    def _source_relevance_has_material_support(self, source_relevance: dict[str, Any] | None) -> bool:
        if not source_relevance:
            return True
        items = source_relevance.get("items") or []
        if items:
            return any(item.get("relevant") and item.get("evidence_source") != "image_context" for item in items)
        if source_relevance.get("evidence_source") == "image_context":
            return False
        if source_relevance.get("relevant") is False and source_relevance.get("evidence_level") in {None, "none"}:
            return False
        return True

    def _source_label(
        self,
        source_relevance: dict[str, Any] | None = None,
        *,
        has_material_sources: bool = True,
        has_official_sources: bool = False,
    ) -> str:
        if has_official_sources and not has_material_sources:
            return "По official docs"
        if has_official_sources and has_material_sources:
            return "По материалам и official docs"
        items = (source_relevance or {}).get("items") or []
        if not items:
            return "По материалам"
        relevant_indexes = [
            str(item.get("index"))
            for item in items
            if item.get("relevant") and item.get("index") and item.get("evidence_source") != "image_context"
        ]
        if relevant_indexes and len(relevant_indexes) < len(items):
            return f"По материалам найденных пунктов ({', '.join(relevant_indexes)})"
        if relevant_indexes:
            return "По материалам всех пунктов"
        return "По материалам"

    def _unique_models(self, models: list[str | None]) -> list[str]:
        seen = set()
        unique = []
        for model in models:
            if not model or model in seen:
                continue
            seen.add(model)
            unique.append(model)
        return unique

    async def _try_openrouter_answer(
        self,
        system_prompt: str,
        answer_prompt: str,
        model: str | None,
        fallback_models: list[str] | None,
    ) -> tuple[str, str, list[str]]:
        if not self.openrouter:
            return "", "", ["OpenRouter client is not configured"]
        candidates = self._unique_models([model or self.settings.openrouter_default_model, *(fallback_models or [])])
        errors: list[str] = []
        for candidate in candidates:
            try:
                return await self.openrouter.answer(system_prompt, answer_prompt, candidate), candidate, errors
            except OpenRouterError as exc:
                errors.append(f"{candidate}: {exc}")
        return "", "", errors

    def _load_system_prompt(self) -> str:
        fallback = (
            "Ты AI kurator — помощник куратора образовательных программ. Сначала обращайся к RAG-базе знаний, "
            "затем учитывай историю диалога и только потом дополняй ответ своими знаниями, если это нужно."
        )
        path = self.settings.system_prompt_path
        if not path.exists():
            return fallback
        prompt = path.read_text(encoding="utf-8").strip()
        return prompt or fallback

    def _format_history(self, summary: str, messages: list[dict[str, Any]]) -> str:
        lines = []
        if summary:
            lines.append(f"Краткое резюме: {summary}")
        for message in messages:
            content = (message.get("content") or "").strip()
            attachment_context = self._format_attachment_history(message.get("attachments") or [], limit=1200)
            if attachment_context:
                content = f"{content}\n{attachment_context}".strip()
            if not content:
                continue
            role = "Пользователь" if message.get("role") == "user" else "Ассистент"
            lines.append(f"{role}: {content[:1200]}")
        return "\n".join(lines) if lines else "Истории пока нет."

    def _format_attachment_history(self, attachments: list[dict[str, Any]], limit: int = 1000) -> str:
        if not attachments:
            return ""
        lines: list[str] = []
        for index, attachment in enumerate(attachments[:4], start=1):
            attachment_type = str(attachment.get("type") or "attachment")
            filename = attachment.get("original_filename") or attachment.get("filename") or attachment.get("local_path") or ""
            prefix = f"Вложение {index}: {attachment_type}"
            if filename:
                prefix += f" ({filename})"
            vision_text = str(attachment.get("vision_text") or "").strip()
            if vision_text:
                lines.append(f"{prefix}. Распознанный текст/контекст изображения: {vision_text[:limit]}")
                continue
            if attachment.get("vision_error"):
                lines.append(f"{prefix}. Изображение было приложено, но распознавание не удалось: {str(attachment.get('vision_error'))[:300]}")
                continue
            if attachment.get("local_file_deleted"):
                lines.append(f"{prefix}. Файл был приложен; локальная копия удалена после обработки.")
        return "\n".join(lines)
