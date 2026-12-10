from __future__ import annotations

import asyncio
import contextlib
import logging
import re
from html import escape
from pathlib import Path
from typing import Any
from uuid import uuid4

from telegram import ReplyKeyboardMarkup, Update
from telegram.constants import ChatAction
from telegram.error import TelegramError
from telegram.ext import Application, CommandHandler, ContextTypes, MessageHandler, filters
from telegram.request import HTTPXRequest

from config import get_settings
from services.dialog_manager import DialogManager
from services.document_textifier import prepare_document_text
from services.file_loader import detect_file_type, is_image, load_file_text
from services.gigachat_client import GigaChatAuthError, GigaChatClient, GigaChatError, GigaChatRateLimitError
from services.ollama_embeddings import OllamaEmbeddingError, OllamaEmbeddings
from services.ollama_vision import OllamaVision, OllamaVisionError
from services.official_docs import OfficialDocsClient
from services.openrouter_client import OpenRouterAuthError, OpenRouterClient, OpenRouterError, OpenRouterRateLimitError
from services.rag import RagService
from services.supabase_client import get_supabase
from services.user_access import UserAccessService
from services.user_preferences import UserPreferenceStore
from services.telegram_format import format_for_telegram
from services.text_routing import classify_intake_note_text, should_store_intake_note


logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
logger = logging.getLogger(__name__)
logging.getLogger("httpx").setLevel(logging.WARNING)
COPIED_FORWARD_RE = re.compile(r"^\[[^\]\r\n]{3,80}\]\s+[^:\r\n]{1,120}:\s+", re.MULTILINE)
RELATED_ATTACHMENT_WORDS = (
    "скрин",
    "скриншот",
    "фото",
    "картин",
    "изображ",
    "файл",
    "вложен",
)
RELATED_ATTACHMENT_ACTIONS = (
    "прикреп",
    "прилож",
    "выкладыв",
    "скин",
    "отправ",
    "добав",
    "в чат",
    "ниже",
    "следующ",
    "несколько",
    "два",
    "три",
    "2 ",
    "3 ",
)
def _h(value: Any) -> str:
    return escape(str(value), quote=False)


def _code(value: Any) -> str:
    return f"<code>{escape(str(value), quote=False)}</code>"


def _short(value: Any, limit: int = 80) -> str:
    text = str(value or "")
    if len(text) <= limit:
        return text
    return text[: max(0, limit - 1)].rstrip() + "…"


def _duration_ms(value: Any) -> str:
    try:
        ms = float(value)
    except (TypeError, ValueError):
        return "?"
    if ms >= 1000:
        return f"{ms / 1000:.1f} с"
    return f"{ms:.0f} мс"


def _system_text(title: str, sections: list[tuple[str, list[str]]], footer: str | None = None) -> str:
    lines = [f"<b>{_h(title)}</b>"]
    for section_title, items in sections:
        clean_items = [item for item in items if item]
        if not clean_items:
            continue
        lines.extend(["", f"<b>{_h(section_title)}</b>"])
        lines.extend(clean_items)
    if footer:
        lines.extend(["", footer])
    return "\n".join(lines)


async def _reply_system(message: Any, text: str, reply_markup: ReplyKeyboardMarkup | None = None) -> None:
    if len(text) <= 3900:
        await message.reply_text(text, parse_mode="HTML", reply_markup=reply_markup)
        return

    chunks: list[str] = []
    current: list[str] = []
    current_len = 0
    for line in text.splitlines():
        line_len = len(line) + 1
        if current and current_len + line_len > 3900:
            chunks.append("\n".join(current))
            current = []
            current_len = 0
        if line_len > 3900:
            chunks.append(line[:3900])
            continue
        current.append(line)
        current_len += line_len
    if current:
        chunks.append("\n".join(current))

    for index, chunk in enumerate(chunks):
        await message.reply_text(
            chunk,
            parse_mode="HTML",
            reply_markup=reply_markup if index == len(chunks) - 1 else None,
        )

settings = get_settings()
settings.upload_dir.mkdir(parents=True, exist_ok=True)
settings.processed_dir.mkdir(parents=True, exist_ok=True)
user_preferences = UserPreferenceStore(Path("data/user_preferences.json"))

supabase = get_supabase()
dialogs = DialogManager(supabase, settings.max_history_messages)
access = UserAccessService(supabase, settings.owner_ids, settings.admin_ids)
embeddings = OllamaEmbeddings(settings.ollama_base_url, settings.ollama_embedding_model)
local_vision = OllamaVision(settings.ollama_base_url, settings.ollama_vision_model)
gigachat = GigaChatClient(
    auth_key=settings.gigachat_auth_key,
    scope=settings.gigachat_scope,
    auth_url=settings.gigachat_auth_url,
    api_url=settings.gigachat_api_url,
    model=settings.gigachat_model,
    verify_ssl=settings.gigachat_verify_ssl,
)
openrouter = OpenRouterClient(
    api_key=settings.openrouter_api_key,
    base_url=settings.openrouter_base_url,
    site_url=settings.openrouter_site_url,
    app_name=settings.openrouter_app_name,
)
official_docs = OfficialDocsClient(
    allowed_domains=settings.official_docs_allowed_domains,
    timeout_seconds=settings.official_docs_timeout_seconds,
    max_pages=settings.official_docs_max_pages,
    max_chars=settings.official_docs_max_chars,
    search_cache_ttl_seconds=settings.official_docs_cache_ttl_hours * 60 * 60,
)
rag = RagService(supabase, embeddings, gigachat, openrouter, official_docs, dialogs, settings)
DEFAULT_OFFICIAL_DOC_DOMAINS = set(official_docs.list_allowed_domains())
OPENROUTER_FREE_AUTO_MODEL = "openrouter/free"
FREE_MODEL_ALIASES = {
    "free",
    "бесплатно",
    "бесплатная",
    "бесплатные",
    "авто",
    "auto",
    "openrouter/free",
    "openrouter/auto",
}
PERSISTED_USER_PREFERENCE_KEYS = (
    "answer_provider",
    "answer_quality",
    "openrouter_model",
    "openrouter_model_mode",
    "vision_provider",
    "openrouter_vision_model",
    "openrouter_vision_model_mode",
    "reranker_provider",
    "openrouter_reranker_model",
    "openrouter_reranker_model_mode",
    "verify_official_docs",
)


def _official_doc_domain_key(domain: str) -> str:
    slug = re.sub(r"[^a-zA-Z0-9_.:/-]+", "-", domain.strip().lower()).strip("-")
    return f"official_docs_domain::{slug}"


def _official_doc_domain_filename(domain: str) -> str:
    slug = re.sub(r"[^a-zA-Z0-9_.-]+", "_", domain.strip().lower()).strip("_")
    return f"official_docs_domain_{slug or 'domain'}"


def _custom_official_doc_domain_rows(status: str = "active") -> list[dict[str, Any]]:
    rows = (
        supabase.table("documents")
        .select("id,filename,metadata,document_key,status,uploaded_at")
        .eq("workspace_id", settings.default_workspace_id)
        .eq("status", status)
        .limit(1000)
        .execute()
        .data
        or []
    )
    return [row for row in rows if (row.get("metadata") or {}).get("source_type") == "official_docs_domain"]


def _load_custom_official_doc_domains() -> None:
    try:
        rows = _custom_official_doc_domain_rows()
    except Exception:
        logger.exception("Failed to load custom official docs domains")
        return
    loaded = 0
    for row in rows:
        domain = str((row.get("metadata") or {}).get("domain") or "").strip()
        if not domain:
            continue
        try:
            if official_docs.add_allowed_domain(domain):
                loaded += 1
        except Exception:
            logger.warning("Skipped invalid custom official docs domain: %s", domain)
    if loaded:
        logger.info("Loaded %s custom official docs domains", loaded)


_load_custom_official_doc_domains()

MAIN_KEYBOARD = ReplyKeyboardMarkup(
    [
        ["Новая тема", "Диалоги"],
        ["Загрузить материалы", "Материалы"],
        ["Статус", "Источники ответа"],
        ["Настройки", "Помощь"],
    ],
    resize_keyboard=True,
)

SETTINGS_KEYBOARD = ReplyKeyboardMarkup(
    [
        ["Бесплатно", "Качество GigaChat"],
        ["Зрение", "Модели"],
        ["Точность RAG", "Актуальность"],
        ["Debug RAG", "Назад"],
    ],
    resize_keyboard=True,
)

UPLOAD_KEYBOARD = ReplyKeyboardMarkup(
    [["Завершить загрузку", "Статус"], ["Материалы", "Помощь"]],
    resize_keyboard=True,
)

HELP_TEXT = """🤖 <b>AI kurator: как пользоваться</b>

Я отвечаю по вашей RAG-базе: сначала ищу материалы в Supabase, потом формирую ответ через выбранную модель.

На кнопках оставлены только частые действия. Остальные настройки доступны командами.

📚 <b>Загрузить материалы в базу</b>
Нажмите <b>Загрузить материалы</b> или отправьте <code>/upload</code>.
Потом отправляйте PDF, TXT, MD или JSON один за другим.
Если нужно сразу указать группу или курс, добавьте подпись к файлу: <code>n8n 3.0</code> или <code>курс: n8n 3.0</code>.
Когда закончите, нажмите <b>Завершить загрузку</b> или отправьте <code>/done</code>.

🧩 <b>Обновить материал без дублей</b>
<code>/materials</code> — показать активные материалы и ключи.
<code>/update aa06-filters</code> — обновить конкретный материал следующим файлом.
<code>/material aa06-filters</code> — задать ключ для следующих загрузок.
<code>/clear_material</code> — очистить ключ материала.

Если новый файл не изменился, дубль не создаётся. Если изменился, старая версия уходит в архив, новая становится активной.

🗂 <b>Группы материалов</b>
<code>/course Название</code> — привязать следующие загрузки к группе, проекту, теме или курсу.
<code>/course</code> — показать текущую группу.
<code>/clear_course</code> — очистить группу.

❓ <b>Задать вопрос</b>
Просто напишите сообщение. Бот сам найдёт подходящие чанки в базе.
Можно переслать несколько сообщений подряд — бот соберёт их в одну тему и ответит после короткой паузы.

🖼 <b>Картинки и PDF</b>
PDF перед загрузкой превращается в текстовый <code>.rag.txt</code>: текст извлекается, крупные изображения и скриншоты описываются vision-моделью.
<code>/vision gigachat</code> — GigaChat Vision.
<code>/vision openrouter</code> — бесплатные vision-модели OpenRouter.
<code>/vision_models</code> — список бесплатных vision-моделей.
<code>/vision_model 1</code> — выбрать модель из списка.
<code>/vision off</code> — не распознавать картинки.

💬 <b>Диалоги и темы</b>
<code>/new</code> — новая тема.
<code>/history</code> или <b>Диалоги</b> — последние темы.
<code>/use 1</code> — перейти в тему из списка.
<code>/current</code> — текущая тема.
<code>/summary</code> — краткое резюме текущей темы.

⚙️ <b>Модели ответа</b>
<code>/free</code> или кнопка <b>Бесплатно</b> — бесплатный OpenRouter-режим для ответа, vision и reranker.
<code>/quality lite</code>, <code>/quality pro</code>, <code>/quality max</code> — качество GigaChat для финального ответа.
<code>/models</code> — бесплатные текстовые модели OpenRouter.
<code>/model free</code> — бесплатный авторежим OpenRouter.
<code>/model 1</code> — закрепить конкретную модель из списка.
<code>/model gigachat</code> — вернуться на GigaChat.
<code>/reranker</code> — режим проверки найденных чанков.
<code>/reranker_models</code> — бесплатные модели OpenRouter для reranker.
<code>/reranker_model 1</code> — выбрать модель reranker.

🩺 <b>Проверка</b>
<code>/status</code> — текущий режим, курс, vision, модель ответа и Ollama.
<code>/verify_docs on</code> — чаще сверяться с official docs по сервисам, API, webhooks, оплатам и ошибкам.
<code>/verify_docs off</code> — ходить в official docs только по явной необходимости.
<code>/docs_domains</code> — список разрешённых доменов документации.
<code>/docs_add https://docs.example.com</code> — добавить новый домен, только для владельца/админа.
<code>/docs_remove https://docs.example.com</code> — удалить домен, добавленный через бота.
<code>/docs_fetch https://docs.example.com/page</code> — сразу сохранить конкретную страницу документации.
<code>/debug_last</code> — показать, какие запросы и чанки использовал последний ответ."""

COMPACT_HELP_TEXT = """<b>AI kurator: помощь</b>

<b>Главная логика</b>
Просто отправьте вопрос, скриншот, файл или пересланное сообщение. Бот сначала ищет ответ в RAG-базе, при необходимости сверяется с official docs и только потом формирует ответ.

<b>Частые действия</b>
<code>/upload</code> — загрузить материалы в базу.
<code>/done</code> — завершить режим загрузки.
<code>/new</code> — начать новую тему.
<code>/history</code> — показать последние темы.
<code>/summary</code> — краткая сводка текущей темы.
<code>/status</code> — текущие режимы и модели.
<code>/whoami</code> — показать ваш Telegram ID и роль.
<code>/settings</code> или <b>Настройки</b> — модели, зрение и RAG.
<code>/why</code> или <b>Источники ответа</b> — показать, на чём основан последний ответ.

<b>Доступ</b>
<code>/add_user 123456789</code> — добавить пользователя, только для владельца.
<code>/add_user 123456789 admin</code> — добавить администратора, который может загружать материалы.
<code>/remove_user 123456789</code> — отключить пользователя.
<code>/users</code> — список пользователей.

<b>Материалы</b>
<code>/materials</code> — список активных материалов.
<code>/update ключ</code> — обновить материал без дублей.
<code>/course название</code> — указать группу/курс для следующих загрузок.

<b>Качество и проверка</b>
<code>/quality lite</code> — быстрее.
<code>/quality pro</code> — лучше для сложных вопросов.
<code>/quality max</code> — для самых важных разборов.
<code>/verify_docs on</code> — чаще сверяться с official docs.
<code>/docs_domains</code> — разрешённые домены документации.
<code>/docs_add https://docs.example.com</code> — добавить домен документации, только для владельца/админа.
<code>/docs_remove https://docs.example.com</code> — удалить домен, добавленный через бота.
<code>/docs_fetch https://docs.example.com/page</code> — сохранить конкретную страницу в кэш.
<code>/debug_last</code> — посмотреть, какие чанки и документы использовал последний ответ.

<b>Картинки</b>
<code>/vision gigachat</code> — GigaChat Vision.
<code>/vision openrouter</code> — бесплатные OpenRouter vision-модели.
<code>/vision_models</code> — выбрать vision-модель.

Подробная инструкция есть в README проекта."""


def _short_dialog_id(dialog_id: str) -> str:
    return dialog_id.split("-")[0]


def _allowed(user_id: int | None) -> bool:
    return access.is_allowed(user_id)


def _is_owner(user_id: int | None) -> bool:
    return access.is_owner(user_id)


def _can_manage_materials(user_id: int | None) -> bool:
    return access.role_for(user_id) in {"owner", "admin"}


async def _deny_materials(update: Update) -> None:
    if update.effective_message:
        await update.effective_message.reply_text(
            "Загрузка и обновление материалов доступны только владельцу или администратору.\n\n"
            "Вопросы по общей базе можно задавать без режима загрузки."
        )


async def _deny(update: Update) -> None:
    if update.effective_message:
        user_id = update.effective_user.id if update.effective_user else "unknown"
        await update.effective_message.reply_text(
            "Доступ закрыт.\n\n"
            f"Ваш Telegram user_id: {user_id}\n\n"
            "Попросите владельца добавить вас командой /add_user."
        )


def _safe_name(original_name: str) -> str:
    name = Path(original_name).name.replace(" ", "_")
    return f"{uuid4().hex}_{name}"


def _is_forwarded(update: Update) -> bool:
    message = update.effective_message
    return bool(message and getattr(message, "forward_origin", None))


def _is_forwarded_or_copied(update: Update) -> bool:
    if _is_forwarded(update):
        return True
    message = update.effective_message
    if not message:
        return False
    text = (message.text or message.caption or "").strip()
    return bool(text and COPIED_FORWARD_RE.search(text))


def _text_expects_related_attachments(text: str) -> bool:
    lower = f" {text.lower()} "
    has_media_word = any(word in lower for word in RELATED_ATTACHMENT_WORDS)
    has_action_word = any(word in lower for word in RELATED_ATTACHMENT_ACTIONS)
    return has_media_word and has_action_word


def _should_batch_related_message(update: Update, context: ContextTypes.DEFAULT_TYPE, text: str = "") -> bool:
    if context.user_data.get("mode") == "upload":
        return False
    if context.user_data.get("forwarded_batch"):
        return True
    if _peek_pending_intake_note(context):
        return True
    if context.user_data.get("awaiting_topic_first_message"):
        return True
    if _is_forwarded_or_copied(update):
        return True
    return bool(text and _text_expects_related_attachments(text))


def _current_dialog_has_recent_messages(telegram_user_id: int) -> bool:
    try:
        dialog = dialogs.get_or_create_current(telegram_user_id)
        return bool(dialogs.get_recent_messages(dialog["dialog_id"]))
    except Exception as exc:
        logger.warning("Could not check recent dialog messages before text routing: %s", exc)
        return True


def _set_pending_intake_note(context: ContextTypes.DEFAULT_TYPE, text: str, note_type: str) -> None:
    context.user_data["pending_intake_note"] = {
        "text": " ".join(text.strip().split()),
        "type": note_type,
        "created_at": asyncio.get_running_loop().time(),
    }


def _pop_pending_intake_note(context: ContextTypes.DEFAULT_TYPE, max_age_seconds: int = 180) -> dict[str, str]:
    note = context.user_data.pop("pending_intake_note", None)
    if not note:
        return {}
    created_at = float(note.get("created_at") or 0)
    if created_at and asyncio.get_running_loop().time() - created_at > max_age_seconds:
        return {}
    text = str(note.get("text") or "").strip()
    if not text:
        return {}
    return {"text": text, "type": str(note.get("type") or "note")}


def _peek_pending_intake_note(context: ContextTypes.DEFAULT_TYPE, max_age_seconds: int = 180) -> dict[str, str]:
    note = context.user_data.get("pending_intake_note")
    if not note:
        return {}
    created_at = float(note.get("created_at") or 0)
    if created_at and asyncio.get_running_loop().time() - created_at > max_age_seconds:
        context.user_data.pop("pending_intake_note", None)
        return {}
    text = str(note.get("text") or "").strip()
    return {"text": text, "type": str(note.get("type") or "note")} if text else {}


def _format_intake_note_for_prompt(note: dict[str, str]) -> str:
    if not note:
        return ""
    labels = {
        "topic_hint": "тема/контекст",
        "answer_style": "пожелание к стилю ответа",
        "task_instruction": "задача для разбора",
        "source_instruction": "указание по источникам",
        "context_dependent_instruction": "контекстозависимая инструкция",
    }
    label = labels.get(note.get("type") or "", "заметка пользователя")
    return f"{label}: {note.get('text')}"


def _text_for_image_batch_part(caption: str, vision_text: str, has_vision_error: bool) -> str:
    caption = (caption or "").strip()
    vision_text = (vision_text or "").strip()
    if vision_text:
        base = caption or "Проанализируй изображение как часть вопроса."
        return f"{base}\n\nТекст и контекст с изображения:\n{vision_text}"
    if caption:
        return caption
    if has_vision_error:
        return ""
    return "Проанализируй изображение как часть вопроса."


def _attachment_context_for_prompt(attachments: list[dict[str, Any]]) -> str:
    if not attachments:
        return ""
    lines: list[str] = []
    for index, attachment in enumerate(attachments[:6], start=1):
        attachment_type = attachment.get("type") or "attachment"
        filename = attachment.get("original_filename") or attachment.get("filename") or ""
        title = f"Вложение {index}: {attachment_type}"
        if filename:
            title += f" ({filename})"
        vision_text = _sanitize_vision_text_for_prompt(str(attachment.get("vision_text") or ""))
        if vision_text:
            lines.append(f"{title}\nРаспознанный текст/контекст:\n{vision_text[:2500]}")
        elif attachment.get("vision_error"):
            lines.append(f"{title}\nРаспознавание не удалось: {str(attachment.get('vision_error'))[:500]}")
        else:
            lines.append(f"{title}\nФайл приложен, распознанного текста нет.")
    return "\n\n".join(lines)


def _sanitize_vision_text_for_prompt(text: str) -> str:
    cleaned = " ".join(text.replace("\r\n", "\n").replace("\r", "\n").splitlines())
    cleaned = re.sub(r"\s+", " ", cleaned).strip()
    if not cleaned:
        return ""

    cut_markers = (
        r"\bПрактическое действие\b",
        r"\bКак исправить\b",
        r"\bПроверка результата\b",
        r"\bРазбор ошибки\b",
        r"\bПример исправленн(?:ого|ой)\b",
        r"\*\*Как исправить:\*\*",
        r"\*\*Практическое действие:\*\*",
    )
    cut_positions = [
        match.start()
        for pattern in cut_markers
        for match in [re.search(pattern, cleaned, flags=re.IGNORECASE)]
        if match
    ]
    if cut_positions:
        cleaned = cleaned[: min(cut_positions)].strip(" -:\n")
    return cleaned


async def _maybe_report_vision_error(
    update: Update,
    message: Any,
    context: ContextTypes.DEFAULT_TYPE,
    text: str,
) -> None:
    if context.user_data.get("forwarded_batch"):
        return
    if context.user_data.get("awaiting_topic_first_message"):
        return
    if _is_forwarded_or_copied(update):
        return
    if _text_expects_related_attachments(message.caption or ""):
        return
    await message.reply_text(text)


def _is_free_auto_choice(value: str) -> bool:
    return " ".join((value or "").strip().lower().split()) in FREE_MODEL_ALIASES


def _is_free_auto_mode(context: ContextTypes.DEFAULT_TYPE, mode_key: str, model_key: str) -> bool:
    mode = str(context.user_data.get(mode_key) or "").lower()
    model = str(context.user_data.get(model_key) or "").lower()
    return mode == "free" or _is_free_auto_choice(model)


def _load_user_preferences(context: ContextTypes.DEFAULT_TYPE, user_id: int | None) -> None:
    if user_id is None:
        return
    if context.user_data.get("_preferences_loaded_for") == user_id:
        return
    preferences = user_preferences.get(user_id)
    for key in PERSISTED_USER_PREFERENCE_KEYS:
        if key in preferences and key not in context.user_data:
            context.user_data[key] = preferences[key]
    context.user_data["_preferences_loaded_for"] = user_id


def _load_user_preferences_for_update(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    _load_user_preferences(context, update.effective_user.id if update.effective_user else None)


def _save_user_preferences(context: ContextTypes.DEFAULT_TYPE, user_id: int | None) -> None:
    if user_id is None:
        return
    preferences = {key: context.user_data.get(key) for key in PERSISTED_USER_PREFERENCE_KEYS if key in context.user_data}
    user_preferences.set(user_id, preferences)


def _save_user_preferences_for_update(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    _save_user_preferences(context, update.effective_user.id if update.effective_user else None)


def _set_openrouter_free_answer(context: ContextTypes.DEFAULT_TYPE) -> None:
    context.user_data["answer_provider"] = "openrouter"
    context.user_data["openrouter_model"] = OPENROUTER_FREE_AUTO_MODEL
    context.user_data["openrouter_model_mode"] = "free"


def _set_openrouter_free_vision(context: ContextTypes.DEFAULT_TYPE) -> None:
    context.user_data["vision_provider"] = "openrouter"
    context.user_data["openrouter_vision_model"] = OPENROUTER_FREE_AUTO_MODEL
    context.user_data["openrouter_vision_model_mode"] = "free"


def _set_openrouter_free_reranker(context: ContextTypes.DEFAULT_TYPE) -> None:
    context.user_data["reranker_provider"] = "auto"
    context.user_data["openrouter_reranker_model"] = OPENROUTER_FREE_AUTO_MODEL
    context.user_data["openrouter_reranker_model_mode"] = "free"


def _vision_provider(context: ContextTypes.DEFAULT_TYPE) -> str:
    provider = context.user_data.get("vision_provider") or settings.image_vision_provider or "gigachat"
    provider = str(provider).lower()
    return provider if provider in {"gigachat", "openrouter", "ollama", "off"} else "gigachat"


def _vision_model(context: ContextTypes.DEFAULT_TYPE) -> str:
    if _vision_provider(context) == "openrouter":
        if _is_free_auto_mode(context, "openrouter_vision_model_mode", "openrouter_vision_model"):
            return OPENROUTER_FREE_AUTO_MODEL
        return str(context.user_data.get("openrouter_vision_model") or settings.openrouter_default_vision_model)
    if _vision_provider(context) == "ollama":
        return settings.ollama_vision_model
    if _vision_provider(context) == "gigachat":
        return settings.gigachat_vision_model
    return "off"


def _quality(context: ContextTypes.DEFAULT_TYPE) -> str:
    value = str(context.user_data.get("answer_quality") or "lite").lower()
    return value if value in {"lite", "pro", "max"} else "lite"


def _quality_model(context: ContextTypes.DEFAULT_TYPE) -> str:
    return {
        "lite": settings.gigachat_lite_model,
        "pro": settings.gigachat_pro_model,
        "max": settings.gigachat_max_model,
    }[_quality(context)]


def _question_needs_pro_quality(question: str) -> bool:
    text = " ".join((question or "").lower().split())
    if len(text) >= 260 or question.count("?") >= 2:
        return True
    markers = (
        "чем отличается",
        "разница",
        "как проверить",
        "по лог",
        "execution",
        "executions",
        "ошибка",
        "падает",
        "почему",
        "причины",
        "исправить",
        "настроить",
        "официаль",
        "документац",
    )
    hits = sum(1 for marker in markers if marker in text)
    return hits >= 2


def _answer_provider(context: ContextTypes.DEFAULT_TYPE) -> str:
    provider = str(context.user_data.get("answer_provider") or "gigachat").lower()
    return provider if provider in {"gigachat", "openrouter"} else "gigachat"


def _answer_model(context: ContextTypes.DEFAULT_TYPE) -> str:
    if _answer_provider(context) == "openrouter":
        if _is_free_auto_mode(context, "openrouter_model_mode", "openrouter_model"):
            return OPENROUTER_FREE_AUTO_MODEL
        return str(context.user_data.get("openrouter_model") or settings.openrouter_default_model)
    return _quality_model(context)


def _reranker_provider(context: ContextTypes.DEFAULT_TYPE) -> str:
    provider = str(context.user_data.get("reranker_provider") or settings.rag_llm_rerank_provider or "auto").lower()
    return provider if provider in {"auto", "openrouter", "gigachat", "off"} else "auto"


def _reranker_model(context: ContextTypes.DEFAULT_TYPE) -> str:
    if _is_free_auto_mode(context, "openrouter_reranker_model_mode", "openrouter_reranker_model"):
        return OPENROUTER_FREE_AUTO_MODEL
    return str(context.user_data.get("openrouter_reranker_model") or settings.rag_llm_rerank_model or settings.openrouter_default_model)


async def _free_openrouter_text_model_ids() -> list[str]:
    models = await openrouter.list_models("text")
    return [model.id for model in models]


async def _free_openrouter_vision_model_ids() -> list[str]:
    models = await openrouter.list_models("text")
    return [model.id for model in models if openrouter.is_free_vision_model(model)]


async def _analyze_image_with_selected_vision(
    context: ContextTypes.DEFAULT_TYPE,
    path: Path,
    prompt: str,
) -> tuple[str, dict[str, Any]]:
    provider = _vision_provider(context)
    if provider == "off":
        raise ValueError("Vision выключен. Включите /vision gigachat или /vision openrouter.")

    if provider == "ollama":
        return await local_vision.analyze_image(path, prompt), {
            "vision_provider": "ollama",
            "vision_model": settings.ollama_vision_model,
        }

    async def analyze_with_openrouter(selected_model: str, allow_gigachat_fallback: bool = False) -> tuple[str, dict[str, Any]]:
        errors = []
        used_model = ""
        tried = set()
        for model in [selected_model, *await _free_openrouter_vision_model_ids()]:
            if model in tried:
                continue
            tried.add(model)
            try:
                text = await openrouter.analyze_image(path, prompt, model)
                used_model = model
                break
            except OpenRouterError as exc:
                errors.append({"model": model, "error": str(exc)})
        if used_model:
            metadata = {"vision_provider": "openrouter", "vision_model": used_model}
            if used_model != selected_model:
                metadata["vision_fallback"] = f"{selected_model} -> {used_model}"
            return text, metadata

        if not allow_gigachat_fallback:
            error_text = "; ".join(f"{item.get('model')}: {item.get('error')}" for item in errors[:3])
            raise OpenRouterError(f"OpenRouter vision failed for all tried models. {error_text}")

        text = await gigachat.analyze_image(path, prompt, settings.gigachat_vision_model)
        return text, {
            "vision_provider": "gigachat",
            "vision_model": settings.gigachat_vision_model,
            "vision_fallback": "openrouter_failed",
            "vision_errors": errors[:5],
        }

    if provider == "openrouter":
        return await analyze_with_openrouter(_vision_model(context), allow_gigachat_fallback=True)

    try:
        return await gigachat.analyze_image(path, prompt, settings.gigachat_vision_model), {
            "vision_provider": "gigachat",
            "vision_model": settings.gigachat_vision_model,
        }
    except GigaChatError as exc:
        if settings.openrouter_api_key:
            text, metadata = await analyze_with_openrouter(settings.openrouter_default_vision_model)
            metadata["vision_fallback"] = f"gigachat_failed -> {metadata.get('vision_model')}"
            metadata["gigachat_error"] = str(exc)
            return text, metadata
        raise


async def _fallback_to_openrouter_vision(
    context: ContextTypes.DEFAULT_TYPE,
    path: Path,
    prompt: str,
    attachment: dict[str, Any],
    reason: str,
) -> str:
    if not settings.openrouter_api_key:
        raise GigaChatError(reason)
    errors = []
    tried = set()
    for vision_model in [settings.openrouter_default_vision_model, *await _free_openrouter_vision_model_ids()]:
        if vision_model in tried:
            continue
        tried.add(vision_model)
        try:
            text = await openrouter.analyze_image(path, prompt, vision_model)
            attachment["vision_provider"] = "openrouter"
            attachment["vision_model"] = vision_model
            attachment["vision_fallback"] = "gigachat_failed"
            attachment["gigachat_error"] = reason
            return text
        except OpenRouterError as exc:
            errors.append({"model": vision_model, "error": str(exc)})
    attachment["vision_errors"] = errors[:5]
    raise GigaChatError(reason)


async def _fallback_to_gigachat_vision(
    path: Path,
    prompt: str,
    attachment: dict[str, Any],
    reason: str,
    errors: list[dict[str, Any]] | None = None,
) -> str:
    try:
        text = await gigachat.analyze_image(path, prompt, settings.gigachat_vision_model)
    except GigaChatError as exc:
        attachment["vision_errors"] = (errors or [])[:5]
        attachment["gigachat_error"] = str(exc)
        raise OpenRouterError(f"{reason}; GigaChat vision fallback failed: {exc}") from exc
    attachment["vision_provider"] = "gigachat"
    attachment["vision_model"] = settings.gigachat_vision_model
    attachment["vision_fallback"] = "openrouter_failed -> gigachat"
    attachment["vision_errors"] = (errors or [])[:5]
    return text


def _ensure_forward_topic(update: Update, context: ContextTypes.DEFAULT_TYPE, title: str) -> None:
    if not _is_forwarded_or_copied(update) or context.user_data.get("mode") == "upload":
        return
    if context.user_data.get("forward_thread_active"):
        return
    dialogs.create_dialog(update.effective_user.id, title)
    context.user_data["forward_thread_active"] = True


def _schedule_forwarded_batch_timer(context: ContextTypes.DEFAULT_TYPE) -> None:
    old_task = context.user_data.get("forwarded_batch_task")
    if old_task and not old_task.done():
        old_task.cancel()
    context.user_data["forwarded_batch_task"] = context.application.create_task(
        _flush_forwarded_batch_after_delay(context)
    )


async def _queue_forwarded_part(
    update: Update,
    context: ContextTypes.DEFAULT_TYPE,
    text: str,
    attachments: list[dict[str, Any]],
    title: str,
) -> None:
    message = update.effective_message
    user_id = update.effective_user.id
    chat_id = update.effective_chat.id

    batch = context.user_data.get("forwarded_batch")
    if not batch:
        intake_note = _pop_pending_intake_note(context)
        if context.user_data.get("forward_thread_active"):
            dialogs.get_or_create_current(user_id)
        else:
            dialogs.create_dialog(user_id, title[:80] or "Связанный вопрос")
            context.user_data["forward_thread_active"] = True
        batch = {
            "parts": [],
            "attachments": [],
            "chat_id": chat_id,
            "user_id": user_id,
            "intake_note": intake_note,
        }
        context.user_data["forwarded_batch"] = batch
        await message.reply_text(
            "Собираю связанные сообщения, файлы и скриншоты в один вопрос. "
            f"Ответ подготовлю через {settings.forwarded_batch_delay_seconds} сек. после последнего сообщения.",
            reply_markup=MAIN_KEYBOARD,
        )

    if text.strip():
        batch["parts"].append(text.strip())
    batch["attachments"].extend(attachments)
    batch["chat_id"] = chat_id
    batch["user_id"] = user_id

    _schedule_forwarded_batch_timer(context)


async def _flush_forwarded_batch_after_delay(context: ContextTypes.DEFAULT_TYPE) -> None:
    try:
        await asyncio.sleep(settings.forwarded_batch_delay_seconds)
        batch = context.user_data.pop("forwarded_batch", None)
        context.user_data.pop("forwarded_batch_task", None)
        context.user_data.pop("awaiting_topic_first_message", None)
        if not batch:
            return

        parts = batch.get("parts") or []
        attachments = batch.get("attachments") or []
        if not parts and not attachments:
            return

        question_sections = ["[INTAKE]\nТип: связанный пакет из пересланных сообщений, файлов или скриншотов."]
        intake_note = batch.get("intake_note") or {}
        intake_note_text = _format_intake_note_for_prompt(intake_note)
        if intake_note_text:
            question_sections.append(f"[USER_NOTE]\n{intake_note_text}")
        if parts:
            question_sections.append(
                "[FORWARDED_MESSAGES]\n"
                + "\n\n---\n\n".join(f"Сообщение {index}:\n{part}" for index, part in enumerate(parts, start=1))
            )
        attachment_context = _attachment_context_for_prompt(attachments)
        if attachment_context:
            question_sections.append(f"[IMAGE_CONTEXT]\n{attachment_context}")
        elif attachments:
            question_sections.append("[IMAGE_CONTEXT]\nВложения есть, но распознанного текста по ним нет.")
        question = "\n\n".join(question_sections)

        await _send_rag_answer(
            context=context,
            chat_id=batch["chat_id"],
            user_id=batch["user_id"],
            question=question,
            attachments=attachments,
        )
    except asyncio.CancelledError:
        raise
    except Exception:
        logger.exception("Forwarded batch processing failed")


async def _cancel_forwarded_batch(context: ContextTypes.DEFAULT_TYPE) -> None:
    task = context.user_data.pop("forwarded_batch_task", None)
    if task and not task.done():
        task.cancel()
        with contextlib.suppress(asyncio.CancelledError):
            await task
    context.user_data.pop("forwarded_batch", None)
    context.user_data.pop("pending_intake_note", None)


def _pause_forwarded_batch_timer(context: ContextTypes.DEFAULT_TYPE) -> None:
    task = context.user_data.pop("forwarded_batch_task", None)
    if task and not task.done():
        task.cancel()


async def _download_file(context: ContextTypes.DEFAULT_TYPE, file_id: str, filename: str) -> Path:
    tg_file = await context.bot.get_file(file_id)
    target = settings.upload_dir / _safe_name(filename)
    await tg_file.download_to_drive(custom_path=target)
    return target


def _path_is_inside(path: Path, root: Path) -> bool:
    try:
        path.resolve().relative_to(root.resolve())
    except ValueError:
        return False
    return True


def _delete_local_file(path: Path | str | None) -> bool:
    if not path:
        return False
    candidate = Path(path)
    if not candidate.exists() or not candidate.is_file():
        return False
    if not (_path_is_inside(candidate, settings.upload_dir) or _path_is_inside(candidate, settings.processed_dir)):
        logger.warning("Skip local cleanup outside managed dirs: %s", candidate)
        return False
    try:
        candidate.unlink()
        return True
    except OSError:
        logger.exception("Failed to delete local file: %s", candidate)
        return False


def _cleanup_ingest_files(source_path: Path, metadata: dict[str, Any] | None) -> list[str]:
    if settings.keep_local_ingest_files:
        return []
    deleted = []
    if _delete_local_file(source_path):
        deleted.append("исходный файл")
    processed_path = (metadata or {}).get("processed_text_path")
    if processed_path and Path(processed_path) != source_path and _delete_local_file(processed_path):
        deleted.append("текстовая версия")
    return deleted


def _cleanup_attachment_file(path: Path, attachment: dict[str, Any]) -> None:
    if settings.keep_local_ingest_files:
        return
    if _delete_local_file(path):
        attachment.pop("local_path", None)
        attachment["local_file_deleted"] = True


def _course_from_upload_caption(caption: str) -> str | None:
    lines = [line.strip() for line in (caption or "").splitlines() if line.strip()]
    if not lines:
        return None
    first_line = lines[0]
    label_match = re.match(r"^(?:курс|course|группа|проект|тема|раздел)\s*[:=\-]\s*(.+)$", first_line, flags=re.IGNORECASE)
    if label_match:
        value = label_match.group(1).strip()
        return value[:120] if value else None
    if len(lines) == 1 and len(first_line) <= 120:
        return first_line
    return None


async def start(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    if not _allowed(update.effective_user.id if update.effective_user else None):
        await _deny(update)
        return
    _load_user_preferences_for_update(update, context)
    await _reply_system(
        update.message,
        _system_text(
            "AI kurator",
            [
                ("Как начать", ["Отправьте вопрос, скриншот, файл или пересланное сообщение из другого чата."]),
                ("Материалы", ["Для загрузки в RAG-базу нажмите <b>Загрузить материалы</b>."]),
                ("Навигация", ["<b>Настройки</b> — модели и качество. <b>Источники ответа</b> — показать, на каких материалах был основан последний ответ."]),
            ],
        ),
        MAIN_KEYBOARD,
    )


async def enable_free_models(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    if not _allowed(update.effective_user.id if update.effective_user else None):
        await _deny(update)
        return
    _load_user_preferences_for_update(update, context)
    if not settings.openrouter_api_key:
        await update.message.reply_text(
            "OPENROUTER_API_KEY не заполнен в .env. Добавьте ключ, перезапустите бота и снова нажмите «Бесплатно».",
            reply_markup=MAIN_KEYBOARD,
        )
        return
    _set_openrouter_free_answer(context)
    _set_openrouter_free_vision(context)
    _set_openrouter_free_reranker(context)
    _save_user_preferences_for_update(update, context)
    await _reply_system(
        update.message,
        _system_text(
            "Бесплатный режим",
            [
                ("Готово", ["Включил бесплатный OpenRouter-режим и сохранил выбор."]),
                (
                    "Что теперь используется",
                    [
                        f"Ответ: openrouter · {_code(_answer_model(context))}",
                        f"Зрение: openrouter · {_code(_vision_model(context))}",
                        f"RAG-reranker: {_h(_reranker_provider(context))} · {_code(_reranker_model(context))}",
                    ],
                ),
                ("Как это работает", ["Бот обновляет список бесплатных моделей OpenRouter и пробует доступные. Если потом выберете конкретную модель или GigaChat, новый выбор тоже сохранится."]),
            ],
        ),
        MAIN_KEYBOARD,
    )


async def upload_command(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    if not _allowed(update.effective_user.id if update.effective_user else None):
        await _deny(update)
        return
    if not _can_manage_materials(update.effective_user.id):
        await _deny_materials(update)
        return
    await _cancel_forwarded_batch(context)
    context.user_data["mode"] = "upload"
    course = context.user_data.get("course")
    course_text = (
        f"\nТекущая группа материалов: {course}"
        if course
        else "\nГруппа не выбрана. Можно задать командой /course Название или подписью к файлу, например: курс: n8n 3.0"
    )
    await _reply_system(
        update.message,
        _system_text(
            "Загрузка материалов",
            [
                ("Что отправлять", ["PDF, TXT, MD, JSON или изображения. Можно несколько файлов подряд."]),
                ("Группа материала", [_h(course_text.strip())]),
                (
                    "Как подписать файл",
                    [
                        f"В подписи можно написать: {_code('курс: n8n 3.0')}",
                        "Если подпись одна короткая строка, бот тоже примет её как группу/курс материала.",
                    ],
                ),
                ("Обновление без дублей", ["Если файл уже был загружен и изменился, старая версия архивируется, новая становится активной."]),
                ("Когда закончите", [f"Нажмите <b>Завершить загрузку</b> или отправьте {_code('/done')}."]),
            ],
        ),
        UPLOAD_KEYBOARD,
    )


async def done_upload(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    if not _allowed(update.effective_user.id if update.effective_user else None):
        await _deny(update)
        return
    context.user_data.pop("mode", None)
    await _reply_system(
        update.message,
        _system_text("Загрузка материалов", [("Готово", ["Загрузка завершена. Теперь можно задавать вопросы по базе."])]),
        MAIN_KEYBOARD,
    )


async def set_course(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    if not _allowed(update.effective_user.id if update.effective_user else None):
        await _deny(update)
        return
    if not _can_manage_materials(update.effective_user.id):
        await _deny_materials(update)
        return
    course = " ".join(context.args or []).strip()
    if not course:
        current_course = context.user_data.get("course") or "не выбран"
        await update.message.reply_text(
            f"Текущий курс: {current_course}\n\n"
            "Чтобы задать курс для следующих загрузок, напишите:\n"
            "/course Название курса\n\n"
            "Чтобы очистить курс:\n"
            "/clear_course"
        )
        return
    context.user_data["course"] = course
    await update.message.reply_text(
        f"Курс для следующих загрузок установлен:\n{course}\n\n"
        "Теперь отправьте /upload и загружайте файлы.",
        reply_markup=MAIN_KEYBOARD,
    )


async def clear_course(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    if not _allowed(update.effective_user.id if update.effective_user else None):
        await _deny(update)
        return
    if not _can_manage_materials(update.effective_user.id):
        await _deny_materials(update)
        return
    context.user_data.pop("course", None)
    await update.message.reply_text("Курс очищен. Следующие файлы будут загружаться без привязки к курсу.")


async def set_material(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    if not _allowed(update.effective_user.id if update.effective_user else None):
        await _deny(update)
        return
    if not _can_manage_materials(update.effective_user.id):
        await _deny_materials(update)
        return
    key = " ".join(context.args or []).strip()
    if not key:
        current = context.user_data.get("material_key")
        await update.message.reply_text(
            f"Текущий ключ материала: {current or 'не задан'}\n\n"
            "Если ключ не задан, бот использует автоматический ключ: курс + имя файла.\n\n"
            "Задать ключ для следующих загрузок:\n"
            "/material lesson-06-filters\n\n"
            "Очистить ключ:\n"
            "/clear_material",
            reply_markup=MAIN_KEYBOARD,
        )
        return
    context.user_data["material_key"] = key
    context.user_data.pop("material_key_once", None)
    await update.message.reply_text(
        f"Ключ материала установлен:\n{key}\n\n"
        "Следующие загрузки с этим ключом будут обновлять этот материал, а старые версии уйдут в архив.",
        reply_markup=MAIN_KEYBOARD,
    )


async def update_material(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    if not _allowed(update.effective_user.id if update.effective_user else None):
        await _deny(update)
        return
    if not _can_manage_materials(update.effective_user.id):
        await _deny_materials(update)
        return
    key = " ".join(context.args or []).strip()
    if not key:
        await update.message.reply_text(
            "Укажите ключ материала, который нужно обновить:\n"
            "/update lesson-06-filters\n\n"
            "Посмотреть активные материалы можно командой /materials.",
            reply_markup=MAIN_KEYBOARD,
        )
        return
    await _cancel_forwarded_batch(context)
    context.user_data["mode"] = "upload"
    context.user_data["material_key"] = key
    context.user_data["material_key_once"] = True
    await update.message.reply_text(
        f"Режим обновления включен для материала:\n{key}\n\n"
        "Отправьте новый файл. Если текст совпадает с текущей версией, бот не будет создавать дубль. "
        "Если файл изменился, старая версия будет заархивирована, а новая станет активной.",
        reply_markup=UPLOAD_KEYBOARD,
    )


async def clear_material(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    if not _allowed(update.effective_user.id if update.effective_user else None):
        await _deny(update)
        return
    if not _can_manage_materials(update.effective_user.id):
        await _deny_materials(update)
        return
    context.user_data.pop("material_key", None)
    context.user_data.pop("material_key_once", None)
    await update.message.reply_text(
        "Ключ материала очищен. Для новых загрузок бот снова будет использовать автоматический ключ: курс + имя файла.",
        reply_markup=MAIN_KEYBOARD,
    )


async def list_materials(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    if not _allowed(update.effective_user.id if update.effective_user else None):
        await _deny(update)
        return
    reply_keyboard = UPLOAD_KEYBOARD if context.user_data.get("mode") == "upload" else MAIN_KEYBOARD
    rows = rag.list_materials(update.effective_user.id, limit=20)
    official_docs_rows = rag.list_official_docs_cache(update.effective_user.id, limit=100)
    official_docs_note = (
        f"Кэш official docs: {len(official_docs_rows)} страниц. Это справочная документация, она не смешивается со списком ваших материалов."
        if official_docs_rows
        else "Кэш official docs пуст."
    )
    if not rows:
        await _reply_system(
            update.message,
            _system_text(
                "Материалы",
                [("Статус", ["Активных пользовательских материалов пока нет."]), ("Official docs", [official_docs_note])],
                f"Загрузить файлы можно кнопкой <b>Загрузить материалы</b> или командой {_code('/upload')}.",
            ),
            reply_keyboard,
        )
        return
    lines = []
    for index, item in enumerate(rows, start=1):
        key = item.get("document_key") or "без ключа"
        version = item.get("version") or 1
        filename = item.get("filename") or "unknown"
        uploaded = (item.get("uploaded_at") or "")[:10]
        lines.append(f"{index}. {_code(_short(key, 52))}")
        lines.append(f"   {_h(_short(filename, 72))} · v{_h(version)} · {_h(uploaded)}")
    if len(rows) >= 20:
        lines.append("Показаны первые 20 активных материалов. Для уточнения используйте ключ материала в вопросе или команде /update.")
    await _reply_system(
        update.message,
        _system_text(
            "Материалы",
            [
                ("Активные", lines),
                ("Official docs", [official_docs_note]),
                ("Что дальше", [f"Обновить материал: {_code('/update ключ-материала')}"]),
            ],
        ),
        reply_keyboard,
    )


async def set_vision(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    if not _allowed(update.effective_user.id if update.effective_user else None):
        await _deny(update)
        return
    _load_user_preferences_for_update(update, context)
    value = " ".join(context.args or []).strip().lower()
    if not value:
        provider = _vision_provider(context)
        await _reply_system(
            update.message,
            _system_text(
                "Зрение для картинок",
                [
                    ("Сейчас", [f"{_h(provider)} · {_code(_vision_model(context))}"]),
                    (
                        "Переключение",
                        [
                            f"{_code('/vision gigachat')} — GigaChat Vision",
                            f"{_code('/vision openrouter')} — бесплатные OpenRouter vision-модели",
                            f"{_code('/vision off')} — не распознавать картинки",
                        ],
                    ),
                    ("Выбор модели OpenRouter", [f"{_code('/vision_model free')}", f"{_code('/vision_models')}", f"{_code('/vision_model 1')}"]),
                ],
            ),
            MAIN_KEYBOARD,
        )
        return
    if value not in {"gigachat", "openrouter", "ollama", "off"}:
        await _reply_system(
            update.message,
            _system_text(
                "Зрение для картинок",
                [("Нужно выбрать режим", [f"{_code('/vision gigachat')}", f"{_code('/vision openrouter')}", f"{_code('/vision off')}"])],
            ),
            MAIN_KEYBOARD,
        )
        return
    if value == "openrouter" and not settings.openrouter_api_key:
        await update.message.reply_text(
            "OPENROUTER_API_KEY не заполнен в .env. Добавьте ключ, перезапустите бота и повторите /vision openrouter.",
            reply_markup=MAIN_KEYBOARD,
        )
        return
    context.user_data["vision_provider"] = value
    if value == "openrouter" and "openrouter_vision_model" not in context.user_data:
        context.user_data["openrouter_vision_model"] = OPENROUTER_FREE_AUTO_MODEL
        context.user_data["openrouter_vision_model_mode"] = "free"
    _save_user_preferences_for_update(update, context)
    label = {
        "gigachat": "GigaChat Vision в облаке",
        "openrouter": f"OpenRouter ({_vision_model(context)})",
        "ollama": f"локальная Ollama ({settings.ollama_vision_model})",
        "off": "распознавание картинок выключено",
    }[value]
    await _reply_system(
        update.message,
        _system_text("Зрение для картинок", [("Готово", [f"Новый режим: <b>{_h(label)}</b>"])]),
        MAIN_KEYBOARD,
    )


async def list_openrouter_vision_models(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    if not _allowed(update.effective_user.id if update.effective_user else None):
        await _deny(update)
        return
    _load_user_preferences_for_update(update, context)
    await update.message.chat.send_action(ChatAction.TYPING)
    try:
        models = [model for model in await openrouter.list_models("text") if openrouter.is_free_vision_model(model)]
    except OpenRouterError as exc:
        await update.message.reply_text(f"Не удалось получить vision-модели OpenRouter: {exc}", reply_markup=MAIN_KEYBOARD)
        return

    context.user_data["openrouter_vision_model_choices"] = models[:20]
    model_lines = []
    if not models:
        model_lines.append("Подходящих бесплатных vision-моделей сейчас не найдено.")
    for index, model in enumerate(models[:12], start=1):
        inputs = ",".join(model.input_modalities) or "?"
        model_lines.append(f"{index}. {_code(model.id)} · ctx {_h(model.context_length)} · in {_h(inputs)}")
    footer = None
    if not settings.openrouter_api_key:
        footer = "OPENROUTER_API_KEY не заполнен. Список виден, но читать картинки через OpenRouter бот не сможет."
    await _reply_system(
        update.message,
        _system_text(
            "Vision-модели",
            [
                ("Сейчас", [f"Режим: <b>{_h(_vision_provider(context))}</b>", f"Модель: {_code(_vision_model(context))}"]),
                ("Бесплатные OpenRouter vision-модели", model_lines),
                (
                    "Команды",
                    [
                        f"{_code('/vision_model free')} — авторежим по бесплатным vision-моделям",
                        f"{_code('/vision_model 1')} — закрепить конкретную модель",
                        f"{_code('/vision gigachat')} — вернуться на GigaChat Vision",
                    ],
                ),
            ],
            footer,
        ),
        MAIN_KEYBOARD,
    )


async def set_openrouter_vision_model(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    if not _allowed(update.effective_user.id if update.effective_user else None):
        await _deny(update)
        return
    _load_user_preferences_for_update(update, context)
    value = " ".join(context.args or []).strip()
    if not value:
        await list_openrouter_vision_models(update, context)
        return
    if _is_free_auto_choice(value):
        if not settings.openrouter_api_key:
            await update.message.reply_text(
                "OPENROUTER_API_KEY не заполнен в .env. Добавьте ключ, перезапустите бота и повторите /vision_model free.",
                reply_markup=MAIN_KEYBOARD,
            )
            return
        _set_openrouter_free_vision(context)
        _save_user_preferences_for_update(update, context)
        await _reply_system(
            update.message,
            _system_text(
                "Vision-модели",
                [
                    ("Готово", [f"Скриншоты читает бесплатный авторежим OpenRouter: {_code(OPENROUTER_FREE_AUTO_MODEL)}"]),
                    ("Как это работает", ["Бот обновляет список бесплатных vision-моделей и пробует доступные по очереди."]),
                ],
            ),
            MAIN_KEYBOARD,
        )
        return
    if value.isdigit():
        choices = context.user_data.get("openrouter_vision_model_choices") or []
        index = int(value) - 1
        if index < 0 or index >= len(choices):
            await _reply_system(
                update.message,
                _system_text("Vision-модели", [("Нужно выбрать из списка", [f"Сначала отправьте {_code('/vision_models')}, затем выберите номер."])]),
                MAIN_KEYBOARD,
            )
            return
        value = choices[index].id
    if not settings.openrouter_api_key:
        await update.message.reply_text(
            "OPENROUTER_API_KEY не заполнен в .env. Добавьте ключ, перезапустите бота и повторите выбор.",
            reply_markup=MAIN_KEYBOARD,
        )
        return
    context.user_data["openrouter_vision_model"] = value
    context.user_data["openrouter_vision_model_mode"] = "fixed"
    context.user_data["vision_provider"] = "openrouter"
    _save_user_preferences_for_update(update, context)
    await _reply_system(
        update.message,
        _system_text("Vision-модели", [("Готово", [f"Выбрана модель: {_code(value)}", "Скриншоты теперь читает OpenRouter."])]),
        MAIN_KEYBOARD,
    )


async def set_quality(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    if not _allowed(update.effective_user.id if update.effective_user else None):
        await _deny(update)
        return
    _load_user_preferences_for_update(update, context)
    value = " ".join(context.args or []).strip().lower()
    if not value:
        current = _quality(context)
        await _reply_system(
            update.message,
            _system_text(
                "Качество GigaChat",
                [
                    ("Сейчас", [f"{_h(current)} · {_code(_quality_model(context))}"]),
                    (
                        "Варианты",
                        [
                            f"{_code('/quality lite')} — быстрее, для обычных вопросов",
                            f"{_code('/quality pro')} — лучше для сложных разборов",
                            f"{_code('/quality max')} — для самых важных и сложных вопросов",
                        ],
                    ),
                    ("Важно", [f"Картинки анализируются отдельно: {_code(settings.gigachat_vision_model)}"]),
                ],
            ),
            reply_markup=MAIN_KEYBOARD,
        )
        return
    if value not in {"lite", "pro", "max"}:
        await _reply_system(
            update.message,
            _system_text("Качество GigaChat", [("Нужно выбрать", [f"{_code('/quality lite')}", f"{_code('/quality pro')}", f"{_code('/quality max')}"])]),
            MAIN_KEYBOARD,
        )
        return
    context.user_data["answer_quality"] = value
    context.user_data["answer_provider"] = "gigachat"
    _save_user_preferences_for_update(update, context)
    await _reply_system(
        update.message,
        _system_text("Качество GigaChat", [("Готово", [f"Новый режим: <b>{_h(value)}</b> · {_code(_quality_model(context))}"])]),
        MAIN_KEYBOARD,
    )


async def list_openrouter_models(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    if not _allowed(update.effective_user.id if update.effective_user else None):
        await _deny(update)
        return
    _load_user_preferences_for_update(update, context)
    await update.message.chat.send_action(ChatAction.TYPING)
    try:
        models = await openrouter.list_models("text")
    except OpenRouterError as exc:
        await update.message.reply_text(f"Не удалось получить модели OpenRouter: {exc}", reply_markup=MAIN_KEYBOARD)
        return

    context.user_data["openrouter_model_choices"] = models[:20]
    current_provider = _answer_provider(context)
    current_model = _answer_model(context)
    model_lines = []
    for index, model in enumerate(models[:12], start=1):
        inputs = ",".join(model.input_modalities) or "?"
        model_lines.append(f"{index}. {_code(model.id)} · ctx {_h(model.context_length)} · in {_h(inputs)}")
    footer = None
    if not settings.openrouter_api_key:
        footer = "OPENROUTER_API_KEY не заполнен. Список виден, но отвечать через OpenRouter бот не сможет."
    await _reply_system(
        update.message,
        _system_text(
            "Модели ответа",
            [
                ("Сейчас", [f"Провайдер: <b>{_h(current_provider)}</b>", f"Модель: {_code(current_model)}"]),
                ("Бесплатные OpenRouter-модели", model_lines or ["Подходящих моделей сейчас не найдено."]),
                (
                    "Команды",
                    [
                        f"{_code('/model free')} — авторежим по бесплатным моделям",
                        f"{_code('/model 1')} — закрепить конкретную модель из списка",
                        f"{_code('/model gigachat')} — вернуться на GigaChat",
                    ],
                ),
            ],
            footer,
        ),
        MAIN_KEYBOARD,
    )


async def list_openrouter_embedding_models(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    if not _allowed(update.effective_user.id if update.effective_user else None):
        await _deny(update)
        return
    await update.message.chat.send_action(ChatAction.TYPING)
    try:
        models = await openrouter.list_models("embeddings")
    except OpenRouterError as exc:
        await update.message.reply_text(f"Не удалось получить embedding-модели OpenRouter: {exc}", reply_markup=MAIN_KEYBOARD)
        return

    model_lines = []
    if not models:
        model_lines.append("Бесплатных embedding-моделей сейчас не найдено.")
    for index, model in enumerate(models[:12], start=1):
        inputs = ",".join(model.input_modalities) or "?"
        model_lines.append(f"{index}. {_code(model.id)} · ctx {_h(model.context_length)} · in {_h(inputs)}")
    await _reply_system(
        update.message,
        _system_text(
            "Embedding-модели",
            [
                ("OpenRouter", model_lines),
                (
                    "Важно",
                    [
                        "Текущая база индексирована Ollama nomic-embed-text с размерностью 768.",
                        "Embedding-модель нельзя просто переключить для старых материалов: нужна переиндексация.",
                        "Сейчас этот список справочный, без переключения.",
                    ],
                ),
            ],
        ),
        MAIN_KEYBOARD,
    )


async def set_answer_model(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    if not _allowed(update.effective_user.id if update.effective_user else None):
        await _deny(update)
        return
    _load_user_preferences_for_update(update, context)
    value = " ".join(context.args or []).strip()
    if not value:
        await list_openrouter_models(update, context)
        return
    if value.lower() in {"gigachat", "giga", "гигачат"}:
        context.user_data["answer_provider"] = "gigachat"
        _save_user_preferences_for_update(update, context)
        await _reply_system(
            update.message,
            _system_text("Модели ответа", [("Готово", [f"Ответы снова идут через GigaChat: {_h(_quality(context))} · {_code(_quality_model(context))}"])]),
            MAIN_KEYBOARD,
        )
        return
    if _is_free_auto_choice(value):
        if not settings.openrouter_api_key:
            await update.message.reply_text(
                "OPENROUTER_API_KEY не заполнен в .env. Добавьте ключ, перезапустите бота и повторите /model free.",
                reply_markup=MAIN_KEYBOARD,
            )
            return
        _set_openrouter_free_answer(context)
        _save_user_preferences_for_update(update, context)
        await _reply_system(
            update.message,
            _system_text(
                "Модели ответа",
                [
                    ("Готово", [f"Ответы переключены на бесплатный авторежим: {_code(OPENROUTER_FREE_AUTO_MODEL)}"]),
                    ("Как это работает", ["Бот обновляет список бесплатных OpenRouter-моделей и пробует доступные по очереди."]),
                ],
            ),
            MAIN_KEYBOARD,
        )
        return
    if value.isdigit():
        choices = context.user_data.get("openrouter_model_choices") or []
        index = int(value) - 1
        if index < 0 or index >= len(choices):
            await update.message.reply_text("Сначала нажмите «Модели» или отправьте /models, затем выберите номер из списка.")
            return
        value = choices[index].id

    if not settings.openrouter_api_key:
        await update.message.reply_text(
            "OPENROUTER_API_KEY не заполнен в .env. Добавьте ключ, перезапустите бота и повторите выбор.",
            reply_markup=MAIN_KEYBOARD,
        )
        return

    context.user_data["answer_provider"] = "openrouter"
    context.user_data["openrouter_model"] = value
    context.user_data["openrouter_model_mode"] = "fixed"
    _save_user_preferences_for_update(update, context)
    await _reply_system(
        update.message,
        _system_text(
            "Модели ответа",
            [
                ("Готово", [f"Ответы переключены на OpenRouter: {_code(value)}"]),
                ("Важно", ["Embeddings и RAG-поиск остаются локально через Ollama."]),
            ],
        ),
        MAIN_KEYBOARD,
    )


async def set_reranker(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    if not _allowed(update.effective_user.id if update.effective_user else None):
        await _deny(update)
        return
    _load_user_preferences_for_update(update, context)
    value = " ".join(context.args or []).strip().lower()
    if not value:
        provider = _reranker_provider(context)
        model = _reranker_model(context)
        await _reply_system(
            update.message,
            _system_text(
                "Точность RAG",
                [
                    ("Сейчас", [f"Режим: <b>{_h(provider)}</b>", f"Модель первой попытки: {_code(model)}"]),
                    (
                        "Команды",
                        [
                            f"{_code('/reranker auto')} — OpenRouter, затем GigaChat",
                            f"{_code('/reranker gigachat')} — сразу GigaChat",
                            f"{_code('/reranker off')} — выключить LLM-reranker",
                            f"{_code('/reranker_model free')} — бесплатный авторежим",
                            f"{_code('/reranker_models')} — выбрать OpenRouter-модель",
                        ],
                    ),
                ],
            ),
            MAIN_KEYBOARD,
        )
        return

    aliases = {"or": "openrouter", "open": "openrouter", "giga": "gigachat", "гигачат": "gigachat", "выкл": "off"}
    value = aliases.get(value, value)
    if value not in {"auto", "openrouter", "gigachat", "off"}:
        await _reply_system(
            update.message,
            _system_text("Точность RAG", [("Нужно выбрать режим", [f"{_code('/reranker auto')}", f"{_code('/reranker gigachat')}", f"{_code('/reranker off')}"])]),
            MAIN_KEYBOARD,
        )
        return
    context.user_data["reranker_provider"] = value
    _save_user_preferences_for_update(update, context)
    await _reply_system(update.message, _system_text("Точность RAG", [("Готово", [f"RAG-reranker: <b>{_h(value)}</b>"])]), MAIN_KEYBOARD)


async def list_openrouter_reranker_models(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    if not _allowed(update.effective_user.id if update.effective_user else None):
        await _deny(update)
        return
    _load_user_preferences_for_update(update, context)
    await update.message.chat.send_action(ChatAction.TYPING)
    try:
        models = await openrouter.list_models("text")
    except OpenRouterError as exc:
        await update.message.reply_text(f"Не удалось получить модели OpenRouter: {exc}", reply_markup=MAIN_KEYBOARD)
        return

    context.user_data["openrouter_reranker_model_choices"] = models[:20]
    model_lines = []
    if not models:
        model_lines.append("Подходящих бесплатных моделей сейчас не найдено.")
    for index, model in enumerate(models[:12], start=1):
        inputs = ",".join(model.input_modalities) or "?"
        model_lines.append(f"{index}. {_code(model.id)} · ctx {_h(model.context_length)} · in {_h(inputs)}")
    await _reply_system(
        update.message,
        _system_text(
            "Точность RAG",
            [
                ("Сейчас", [f"Режим: <b>{_h(_reranker_provider(context))}</b>", f"Модель: {_code(_reranker_model(context))}"]),
                ("Бесплатные OpenRouter-модели", model_lines),
                (
                    "Команды",
                    [
                        f"{_code('/reranker_model free')} — авторежим по бесплатным моделям",
                        f"{_code('/reranker_model 1')} — закрепить конкретную модель",
                        f"{_code('/reranker auto')} — OpenRouter, затем GigaChat",
                        f"{_code('/reranker off')} — выключить",
                    ],
                ),
            ],
        ),
        MAIN_KEYBOARD,
    )


async def set_reranker_model(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    if not _allowed(update.effective_user.id if update.effective_user else None):
        await _deny(update)
        return
    _load_user_preferences_for_update(update, context)
    value = " ".join(context.args or []).strip()
    if not value:
        await list_openrouter_reranker_models(update, context)
        return
    lower = value.lower()
    if _is_free_auto_choice(value):
        _set_openrouter_free_reranker(context)
        _save_user_preferences_for_update(update, context)
        await _reply_system(
            update.message,
            _system_text(
                "Точность RAG",
                [
                    ("Готово", [f"RAG-reranker использует бесплатный авторежим: {_code(OPENROUTER_FREE_AUTO_MODEL)}"]),
                    ("Как это работает", ["Бот обновляет список бесплатных OpenRouter-моделей и пробует доступные по очереди, затем при необходимости падает обратно на GigaChat."]),
                ],
            ),
            MAIN_KEYBOARD,
        )
        return
    if lower in {"auto", "openrouter", "gigachat", "off"}:
        context.user_data["reranker_provider"] = lower
        _save_user_preferences_for_update(update, context)
        await _reply_system(update.message, _system_text("Точность RAG", [("Готово", [f"RAG-reranker: <b>{_h(lower)}</b>"])]), MAIN_KEYBOARD)
        return
    if value.isdigit():
        choices = context.user_data.get("openrouter_reranker_model_choices") or []
        index = int(value) - 1
        if index < 0 or index >= len(choices):
            await _reply_system(
                update.message,
                _system_text("Точность RAG", [("Нужно выбрать из списка", [f"Сначала отправьте {_code('/reranker_models')}, затем выберите номер."])]),
                MAIN_KEYBOARD,
            )
            return
        value = choices[index].id

    context.user_data["openrouter_reranker_model"] = value
    context.user_data["openrouter_reranker_model_mode"] = "fixed"
    context.user_data["reranker_provider"] = "auto"
    _save_user_preferences_for_update(update, context)
    items = [
        f"OpenRouter-модель первой попытки: {_code(value)}",
        "Если модель не ответит, бот попробует другие бесплатные модели, затем GigaChat.",
    ]
    if not settings.openrouter_api_key:
        items.append("OPENROUTER_API_KEY сейчас пустой, поэтому до добавления ключа reranker будет уходить сразу в GigaChat.")
    await _reply_system(update.message, _system_text("Точность RAG", [("Готово", items)]), MAIN_KEYBOARD)


async def debug_last(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    if not _allowed(update.effective_user.id if update.effective_user else None):
        await _deny(update)
        return
    metadata = context.user_data.get("last_generation_metadata") or {}
    debug = metadata.get("rag_debug") or {}
    if not debug:
        await _reply_system(
            update.message,
            _system_text(
                "Debug RAG",
                [("Пока пусто", ["Сначала задайте вопрос боту, потом нажмите <b>Debug RAG</b> или отправьте /debug_last."])],
            ),
            MAIN_KEYBOARD,
        )
        return

    lines = [
        "<b>Debug RAG</b>",
        "",
        "<b>Итог</b>",
        f"Ответ: {_h(metadata.get('answer_provider', '?'))} · {_code(metadata.get('answer_model', '?'))}",
        f"Reranker: {_h(metadata.get('reranker_provider', '?'))} · {_code(metadata.get('reranker_model', '?'))}",
        f"Уверенность RAG: <b>{_h(metadata.get('rag_confidence_level', '?'))}</b> ({_h(metadata.get('rag_confidence', '?'))})",
    ]
    if metadata.get("answer_verification"):
        lines.append(f"Проверка ответа: {_code(metadata['answer_verification'])}")
    elif metadata.get("answer_verification_skipped_reason"):
        lines.append(f"Проверка ответа: пропущена ({_code(metadata['answer_verification_skipped_reason'])})")
    if metadata.get("official_docs_required"):
        lines.append("Official docs: обязательная сверка")
    if metadata.get("reranker_fallback"):
        lines.append(f"Fallback reranker: {_code(metadata['reranker_fallback'])}")
    if metadata.get("reranker_skipped_reason"):
        lines.append(f"Reranker: LLM пропущен ({_code(metadata['reranker_skipped_reason'])})")
    if metadata.get("retrieval_pipeline"):
        lines.append(f"Retrieval pipeline: {_code(metadata['retrieval_pipeline'])}")
    if metadata.get("input_completeness_status"):
        lines.append(f"Input completeness: <b>{_h(metadata.get('input_completeness_status'))}</b>")
        if metadata.get("input_completeness_reason"):
            lines.append(f"Input reason: {_code(metadata.get('input_completeness_reason'))}")
        missing_data = metadata.get("missing_data") or []
        if missing_data:
            lines.append("Missing data: " + _h(", ".join(str(item) for item in missing_data[:4])))
    if metadata.get("generation_skipped_reason"):
        lines.append(f"Generation skipped: {_code(metadata['generation_skipped_reason'])}")
    exact_terms = debug.get("exact_terms") or metadata.get("source_relevance", {}).get("exact_terms") or []
    if exact_terms:
        lines.append(f"Exact terms: {_h(', '.join(str(term) for term in exact_terms[:12]))}")
    if metadata.get("answer_fallback"):
        lines.append(f"Fallback ответа: {_code(metadata['answer_fallback'])}")
    if metadata.get("auto_quality_upgrade"):
        lines.append(f"Автокачество: {_code(metadata['auto_quality_upgrade'])}")
    if metadata.get("answer_quality_gate"):
        lines.append(f"Quality gate: {_code(metadata['answer_quality_gate'])}")
    if metadata.get("official_docs_used"):
        lines.append("Official docs: использовались")
    if metadata.get("official_docs_cache_hit"):
        lines.append("Official docs cache: hit")
    if metadata.get("official_docs_filtered"):
        lines.append(f"Official docs filtered: {_h(metadata['official_docs_filtered'])}")
    timings = metadata.get("stage_timings_ms") or {}
    if timings:
        lines.extend(["", "<b>Время этапов</b>"])
        for key, label in (
            ("embedding", "Embedding"),
            ("rag", "RAG"),
            ("rerank", "Rerank"),
            ("docs", "Official docs"),
            ("generation", "Generation"),
            ("verifier", "Verifier"),
            ("total", "Total"),
        ):
            if key in timings:
                lines.append(f"{label}: {_h(_duration_ms(timings.get(key)))}")
    intake_sections = metadata.get("intake_sections") or {}
    search_question = metadata.get("search_question")
    if intake_sections or search_question:
        lines.extend(["", "<b>Intake</b>"])
        if search_question:
            lines.append(f"Search question: {_h(str(search_question)[:700])}")
        for key, label in (
            ("USER_NOTE", "User note"),
            ("FORWARDED_MESSAGES", "Forwarded"),
            ("IMAGE_CONTEXT", "Images"),
        ):
            value = intake_sections.get(key)
            if value:
                lines.append(f"{label}: {_h(str(value)[:500])}")
    source_relevance = metadata.get("source_relevance") or {}
    if metadata.get("rag_context_discarded"):
        lines.append(
            "RAG context: отброшен как нерелевантный "
            f"(score={_h(source_relevance.get('score', '?'))}, hits={_h(', '.join(source_relevance.get('hits') or []) or 'нет')})"
        )
    relevance_items = source_relevance.get("items") or []
    if relevance_items:
        lines.extend(["", "<b>Основание по пунктам</b>"])
        for item in relevance_items[:8]:
            status = "по базе" if item.get("relevant") else "вне базы"
            hits = ", ".join(item.get("hits") or []) or "нет"
            reasons = ", ".join(item.get("reasons") or []) or "нет"
            evidence_level = item.get("evidence_level") or "?"
            lines.append(f"{_h(item.get('index'))}. {_h(status)} · {_h(str(item.get('label') or '')[:170])}")
            lines.append(f"   evidence={_h(evidence_level)} · score={_h(item.get('score'))} · hits={_h(hits)}")
            covered_exact = ", ".join(item.get("covered_exact_terms") or []) or "нет"
            missing_exact = ", ".join(item.get("missing_exact_terms") or []) or "нет"
            lines.append(f"   exact ok={_h(covered_exact[:180])} · missing={_h(missing_exact[:180])}")
            lines.append(f"   reasons={_h(reasons[:220])}")
    discarded_preview = source_relevance.get("discarded_preview") or []
    if discarded_preview:
        lines.extend(["", "<b>Отброшенные кандидаты (не использовались в ответе)</b>"])
        for index, item in enumerate(discarded_preview[:5], start=1):
            source = f"{item.get('filename')} / чанк {item.get('chunk_index')}"
            query = item.get("query") or ""
            lines.append(
                f"{index}. {_h(source)} · score={_h(item.get('score'))} · "
                f"vector={_h(item.get('vector'))} · keywords={_h(item.get('keywords'))} · "
                f"phrase={_h(item.get('phrase'))} · action={_h(item.get('action'))} · "
                f"source={_h(item.get('source'))} · q={_h(item.get('query_index'))}"
            )
            if query:
                lines.append(f"   query={_h(str(query)[:220])}")
            preview = item.get("preview") or ""
            if preview:
                lines.append(f"   {_h(preview[:220])}")
    official_docs_query = metadata.get("official_docs_query")
    if official_docs_query:
        lines.extend(["", "<b>Запрос к official docs</b>", _h(str(official_docs_query)[:500])])
    routed_domains = metadata.get("official_docs_routed_domains") or []
    if routed_domains:
        lines.append(f"Routed domains: {_h(', '.join(routed_domains))}")
    per_question_docs = metadata.get("per_question_official_docs") or []
    if per_question_docs:
        lines.extend(["", "<b>Official docs per question</b>"])
        for item in per_question_docs[:8]:
            domains = ", ".join(item.get("routed_domains") or []) or "none"
            urls = ", ".join(item.get("urls") or []) or "none"
            lines.append(
                f"{_h(item.get('index'))}. required={_h(item.get('required'))} · "
                f"used={_h(item.get('used'))} · domains={_h(domains[:160])}"
            )
            lines.append(f"   urls={_h(urls[:260])}")
    evidence_cards = metadata.get("evidence_cards") or []
    if evidence_cards:
        lines.extend(["", "<b>Evidence-card</b>"])
        for card in evidence_cards[:8]:
            question_label = str(card.get("question") or "")[:180]
            lines.append(f"{_h(card.get('index'))}. {_h(question_label)}")
            lines.append(
                f"   mode={_h(card.get('answer_mode'))} · evidence={_h(card.get('evidence_level'))} · "
                f"source={_h(card.get('evidence_source') or 'materials')} · strict_admin={_h(card.get('strict_admin'))}"
            )
            hits = ", ".join(card.get("material_hits") or []) or "нет"
            official_urls = ", ".join(str(source.get("url") or "") for source in (card.get("official_sources") or [])) or "none"
            reasons = ", ".join(card.get("reasons") or []) or "нет"
            lines.append(f"   hits={_h(hits[:220])}")
            lines.append(f"   reasons={_h(reasons[:220])}")
            lines.append(f"   official_sources={_h(official_urls[:260])}")
    per_question = metadata.get("per_question_retrieval") or []
    if per_question:
        lines.extend(["", "<b>Per-question retrieval</b>"])
        for item in per_question[:8]:
            lines.append(
                f"{_h(item.get('index'))}. evidence={_h(item.get('evidence_level'))} · "
                f"raw={_h(item.get('raw_matches'))} · kept={_h(item.get('kept_matches'))}"
            )
            query_preview = "; ".join(str(query)[:90] for query in (item.get("queries") or [])[:3])
            if query_preview:
                lines.append(f"   queries={_h(query_preview)}")
            reasons = ", ".join(item.get("reasons") or []) or "нет"
            lines.append(f"   reasons={_h(reasons[:220])}")
    requirement_coverage = metadata.get("requirement_coverage") or []
    if requirement_coverage:
        lines.extend(["", "<b>Покрытие вопроса</b>"])
        for index, item in enumerate(requirement_coverage[:8], start=1):
            status_text = "ok" if item.get("covered") else "нужно больше контекста"
            lines.append(f"{index}. {_h(status_text)} · {_h(item.get('label'))}")
    answer_patterns = metadata.get("answer_patterns") or []
    if answer_patterns:
        lines.extend(["", "<b>Answer patterns</b>", ", ".join(_h(str(item)) for item in answer_patterns)])
    lines.append("")
    lines.append("<b>Поисковые запросы</b>")
    for index, query in enumerate(debug.get("search_queries") or [], start=1):
        lines.append(f"{index}. {_h(str(query)[:220])}")
    retrieval_debug = debug.get("retrieval_debug") or {}
    if retrieval_debug:
        lines.extend(["", "<b>Этапы retrieval</b>"])
        for stage, title in (
            ("raw_before_rerank", "До rerank"),
            ("after_local_rerank", "После local rerank"),
            ("after_llm_rerank", "После LLM rerank"),
            ("final_context_matches", "Финальный контекст"),
        ):
            items = retrieval_debug.get(stage) or []
            if not items:
                continue
            lines.append(f"{title}: {len(items)}")
            for item in items[:5]:
                source = f"{item.get('filename')} / чанк {item.get('chunk_index')}"
                lines.append(
                    f"   {_h(source)} · score={_h(item.get('score'))} · "
                    f"vector={_h(item.get('vector'))} · kw={_h(item.get('keywords'))} · "
                    f"exact={_h(item.get('exact'))} · q={_h(item.get('query_index'))}"
                )
                literal_term = item.get("literal_term") or ""
                if literal_term:
                    lines.append(f"      literal={_h(str(literal_term)[:120])} · col={_h(item.get('literal_column'))}")
    lines.append("")
    lines.append("<b>Топ чанков</b>")
    for index, item in enumerate(debug.get("top_matches") or [], start=1):
        source = f"{item.get('filename')} / чанк {item.get('chunk_index')}"
        score = item.get("score")
        vector = item.get("vector")
        keywords = item.get("keywords")
        phrase = item.get("phrase")
        exact = item.get("exact")
        action = item.get("action")
        llm = item.get("llm")
        source_kind = item.get("source")
        query_index = item.get("query_index")
        lines.append(f"{index}. {_h(source)}")
        lines.append(
            f"   score={_h(score)} · vector={_h(vector)} · keywords={_h(keywords)} · "
            f"phrase={_h(phrase)} · exact={_h(exact)} · action={_h(action)} · llm={_h(llm)} · "
            f"source={_h(source_kind)} · q={_h(query_index)}"
        )
        supporting_quote = item.get("supporting_quote") or ""
        if supporting_quote:
            lines.append(f"   quote={_h(str(supporting_quote)[:220])}")
        query = item.get("query") or ""
        if query:
            lines.append(f"   query={_h(str(query)[:220])}")
        preview = item.get("preview") or ""
        if preview:
            lines.append(f"   {_h(preview[:220])}")

    official_docs = debug.get("official_docs") or []
    if official_docs:
        lines.append("")
        lines.append("<b>Официальная документация</b>")
        for index, item in enumerate(official_docs, start=1):
            title = item.get("title") or item.get("url")
            lines.append(f"{index}. {_h(title)}")
            lines.append(f"   {_h(item.get('url'))}")

    if metadata.get("reranker_errors"):
        lines.append("")
        lines.append("<b>Ошибки reranker</b>")
        for error in metadata["reranker_errors"][:4]:
            lines.append(f"- {_h(str(error)[:260])}")
    await _reply_system(update.message, "\n".join(lines), MAIN_KEYBOARD)


async def settings_menu(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    if not _allowed(update.effective_user.id if update.effective_user else None):
        await _deny(update)
        return
    _load_user_preferences_for_update(update, context)
    await _reply_system(
        update.message,
        _system_text(
            "Настройки",
            [
                (
                    "Что можно настроить",
                    [
                        "<b>Бесплатно</b> — включить OpenRouter free-auto для ответа, vision и reranker.",
                        "<b>Качество GigaChat</b> — lite, pro или max для финального ответа.",
                        "<b>Зрение</b> — чем читать скриншоты и картинки.",
                        "<b>Модели</b> — GigaChat или бесплатные OpenRouter-модели.",
                        "<b>Точность RAG</b> — как перепроверять найденные чанки.",
                        "<b>Актуальность</b> — чаще сверяться с official docs.",
                        "<b>Debug RAG</b> — техническая диагностика последнего ответа.",
                    ],
                ),
                ("Обычная работа", ["Для вопросов и загрузок возвращайтесь кнопкой <b>Назад</b>."]),
            ],
        ),
        SETTINGS_KEYBOARD,
    )


async def explain_last_answer(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    if not _allowed(update.effective_user.id if update.effective_user else None):
        await _deny(update)
        return
    metadata = context.user_data.get("last_generation_metadata") or {}
    debug = metadata.get("rag_debug") or {}
    if not debug:
        await _reply_system(
            update.message,
            _system_text(
                "Источники ответа",
                [("Пока нечего показать", ["Сначала задайте вопрос боту, потом нажмите <b>Источники ответа</b>."])],
            ),
            MAIN_KEYBOARD,
        )
        return

    top_matches = debug.get("top_matches") or []
    useful_sources = []
    seen_sources = set()
    has_live_official_docs = bool(debug.get("official_docs") or [])
    for item in top_matches:
        filename = item.get("filename") or "unknown"
        if item.get("source_type") == "official_docs" or (has_live_official_docs and str(filename).startswith("official_docs_")):
            continue
        key = (filename, item.get("chunk_index"))
        if key in seen_sources:
            continue
        seen_sources.add(key)
        useful_sources.append(f"{_h(filename)} · чанк {_h(item.get('chunk_index'))}")
        if len(useful_sources) >= 4:
            break

    official_docs = debug.get("official_docs") or []
    docs_lines = []
    for item in official_docs[:4]:
        title = item.get("title") or item.get("url") or "official docs"
        url = item.get("url") or ""
        docs_lines.append(f"{_h(title)}\n{_h(url)}")

    confidence = metadata.get("rag_confidence_level") or "?"
    confidence_note = {
        "high": "высокая: найденные фрагменты хорошо совпали с вопросом",
        "medium": "средняя: контекст частично подходит, поэтому ответ должен быть осторожнее",
        "low": "низкая: данных мало, бот должен просить уточнения или не делать уверенных выводов",
    }.get(str(confidence), str(confidence))

    checks = []
    if metadata.get("official_docs_required"):
        checks.append("Для этого вопроса была обязательная сверка с official docs.")
    elif metadata.get("official_docs_used"):
        checks.append("Бот дополнительно использовал official docs.")
    elif metadata.get("rag_context_discarded"):
        checks.append("Найденные RAG-фрагменты были отброшены как нерелевантные вопросу.")
    else:
        checks.append("Бот отвечал по RAG-материалам без дополнительной документации.")
    if metadata.get("answer_verification"):
        checks.append(f"Ответ дополнительно проверялся: {_code(metadata.get('answer_verification'))}.")
    elif metadata.get("answer_verification_skipped_reason"):
        checks.append("Финальная проверка ответа была пропущена: вопрос не попал в рискованные категории.")
    if metadata.get("official_docs_cache_hit"):
        checks.append("Official docs взяты из кэша.")
    if metadata.get("reranker_skipped_reason"):
        checks.append(f"LLM-reranker был пропущен: {_code(metadata.get('reranker_skipped_reason'))}.")
    source_relevance = metadata.get("source_relevance") or {}
    relevance_items = source_relevance.get("items") or []
    if relevance_items:
        outside_count = sum(1 for item in relevance_items if not item.get("relevant"))
        base_count = len(relevance_items) - outside_count
        checks.append(f"Пункты по источникам: <b>{base_count}</b> по базе, <b>{outside_count}</b> вне базы.")
    if metadata.get("auto_quality_upgrade"):
        checks.append(f"Для сложного вопроса качество временно повышалось: {_code(metadata.get('auto_quality_upgrade'))}.")
    coverage = metadata.get("requirement_coverage") or []
    if coverage:
        covered_count = sum(1 for item in coverage if item.get("covered"))
        checks.append(f"Покрытие частей вопроса: <b>{covered_count}/{len(coverage)}</b>.")
    timings = metadata.get("stage_timings_ms") or {}
    if timings:
        timing_parts = []
        for key, label in (
            ("embedding", "embedding"),
            ("rag", "RAG"),
            ("rerank", "rerank"),
            ("docs", "docs"),
            ("generation", "ответ"),
            ("verifier", "verifier"),
        ):
            if key in timings:
                timing_parts.append(f"{label} {_h(_duration_ms(timings.get(key)))}")
        checks.append(
            "Время: "
            f"всего {_h(_duration_ms(timings.get('total')))}"
            + (", " + ", ".join(timing_parts) if timing_parts else "")
            + "."
        )

    sections = [
        ("Уверенность", [f"<b>{_h(confidence)}</b> — {_h(confidence_note)}"]),
        ("Проверки", checks),
    ]
    if useful_sources:
        sections.append(("Материалы", useful_sources))
    if docs_lines:
        sections.append(("Official docs", docs_lines))
    sections.append(("Для полной диагностики", [f"Откройте {_code('/debug_last')} или кнопку <b>Debug RAG</b> в настройках."]))
    await _reply_system(update.message, _system_text("Источники ответа", sections), MAIN_KEYBOARD)


async def status(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    if not _allowed(update.effective_user.id if update.effective_user else None):
        await _deny(update)
        return
    _load_user_preferences_for_update(update, context)
    mode = context.user_data.get("mode")
    course = context.user_data.get("course") or "не выбран"
    provider = _vision_provider(context)
    quality = _quality(context)
    quality_model = _quality_model(context)
    answer_provider = _answer_provider(context)
    answer_model = _answer_model(context)
    reranker_provider = _reranker_provider(context)
    reranker_model = _reranker_model(context)
    verify_docs = "включена" if context.user_data.get("verify_official_docs") else "выключена"
    dialog = dialogs.get_or_create_current(update.effective_user.id)
    mode_text = "загрузка материалов" if mode == "upload" else "ответы на вопросы"
    await _reply_system(
        update.message,
        _system_text(
            "Статус",
            [
                (
                    "Работа",
                    [
                        f"Режим: <b>{_h(mode_text)}</b>",
                        f"Материал/курс для загрузок: {_h(course)}",
                        f"Текущая тема: {_h(dialog['title'])}",
                    ],
                ),
                (
                    "Модели",
                    [
                        f"Ответ: {_h(answer_provider)} · {_code(answer_model)}",
                        f"Качество GigaChat: {_h(quality)} · {_code(quality_model)}",
                        f"Зрение: {_h(provider)} · {_code(_vision_model(context))}",
                        f"RAG-reranker: {_h(reranker_provider)} · {_code(reranker_model)}",
                    ],
                ),
                ("Проверки", [f"Official docs: <b>{_h(verify_docs)}</b>"]),
            ],
            f"Можно просто отправить вопрос или переслать сообщение. Для выбора другой темы нажмите <b>Диалоги</b>, для краткой выжимки отправьте {_code('/summary')}.",
        ),
        reply_markup=UPLOAD_KEYBOARD if mode == "upload" else MAIN_KEYBOARD,
    )


async def set_verify_docs(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    if not _allowed(update.effective_user.id if update.effective_user else None):
        await _deny(update)
        return
    _load_user_preferences_for_update(update, context)
    args = [arg.strip().lower() for arg in (context.args or [])]
    if not args and update.message and update.message.text == "Актуальность":
        current = bool(context.user_data.get("verify_official_docs"))
        context.user_data["verify_official_docs"] = not current
    elif args and args[0] in {"on", "вкл", "yes", "true", "1"}:
        context.user_data["verify_official_docs"] = True
    elif args and args[0] in {"off", "выкл", "no", "false", "0"}:
        context.user_data["verify_official_docs"] = False
    elif args and args[0] in {"status", "статус"}:
        pass
    else:
        await _reply_system(
            update.message,
            _system_text(
                "Проверка актуальности",
                [
                    (
                        "Команды",
                        [
                            f"{_code('/verify_docs on')} — чаще сверяться с official docs по сервисам и API",
                            f"{_code('/verify_docs off')} — ходить в docs только по явной необходимости",
                        ],
                    )
                ],
            ),
            MAIN_KEYBOARD,
        )
        return

    enabled = bool(context.user_data.get("verify_official_docs"))
    _save_user_preferences_for_update(update, context)
    await _reply_system(
        update.message,
        _system_text(
            "Проверка актуальности",
            [
                (
                    "Готово",
                    [
                        "Включена. Бот будет чаще сверять ответы с official docs по сервисам, API, webhooks, оплатам, токенам и ошибкам."
                        if enabled
                        else "Выключена. Бот будет обращаться к official docs только по явной необходимости."
                    ],
                )
            ],
        ),
        MAIN_KEYBOARD,
    )


async def docs_domains_command(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    if not _allowed(update.effective_user.id if update.effective_user else None):
        await _deny(update)
        return
    custom_rows = _custom_official_doc_domain_rows()
    custom_domains = {
        str((row.get("metadata") or {}).get("domain") or "").strip()
        for row in custom_rows
        if (row.get("metadata") or {}).get("domain")
    }
    lines = []
    for index, domain in enumerate(official_docs.list_allowed_domains(), start=1):
        label = "добавлен в боте" if domain in custom_domains else "из .env"
        lines.append(f"{index}. {_code(domain)} · {_h(label)}")
    if not lines:
        lines.append("Разрешённых доменов пока нет.")
    await _reply_system(
        update.message,
        _system_text(
            "Документация",
            [
                ("Разрешённые домены", lines),
                (
                    "Как добавить",
                    [
                        f"{_code('/docs_add https://docs.example.com')} — разрешить домен или раздел документации",
                        f"{_code('/docs_fetch https://docs.example.com/page')} — сразу сохранить конкретную страницу в кэш",
                    ],
                ),
            ],
            "Если вопрос требует новую документацию, сначала добавьте домен, затем при необходимости кэшируйте точную страницу.",
        ),
        MAIN_KEYBOARD,
    )


async def docs_add_command(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    if not _allowed(update.effective_user.id if update.effective_user else None):
        await _deny(update)
        return
    if not _can_manage_materials(update.effective_user.id):
        await _deny_materials(update)
        return
    raw = " ".join(context.args or []).strip()
    if not raw:
        await _reply_system(
            update.message,
            _system_text(
                "Добавить документацию",
                [
                    (
                        "Пример",
                        [
                            _code("/docs_add https://docs.example.com"),
                            _code("/docs_add https://example.com/developers"),
                        ],
                    ),
                    ("Важно", ["Если указываете путь, бот будет ходить только внутри этого раздела."]),
                ],
            ),
            MAIN_KEYBOARD,
        )
        return
    domain = official_docs.normalize_allowed_domain(raw)
    if not domain:
        await update.message.reply_text(
            "Не понял домен документации. Пришлите домен или URL, например:\n/docs_add https://docs.example.com",
            reply_markup=MAIN_KEYBOARD,
        )
        return

    document_key = _official_doc_domain_key(domain)
    existing = (
        supabase.table("documents")
        .select("id,metadata,document_key,status")
        .eq("workspace_id", settings.default_workspace_id)
        .eq("document_key", document_key)
        .eq("status", "active")
        .limit(1)
        .execute()
        .data
        or []
    )
    added_now = official_docs.add_allowed_domain(domain)
    if not existing and domain not in DEFAULT_OFFICIAL_DOC_DOMAINS:
        supabase.table("documents").insert(
            {
                "filename": _official_doc_domain_filename(domain),
                "file_type": "config",
                "workspace_id": settings.default_workspace_id,
                "telegram_user_id": update.effective_user.id,
                "document_key": document_key,
                "status": "active",
                "metadata": {
                    "source_type": "official_docs_domain",
                    "domain": domain,
                    "added_by": update.effective_user.id,
                },
            }
        ).execute()

    status_line = "Домен добавлен." if added_now else "Домен уже был разрешён."
    await _reply_system(
        update.message,
        _system_text(
            "Документация",
            [
                ("Готово", [status_line, f"Домен: {_code(domain)}"]),
                (
                    "Следующий шаг",
                    [
                        "Можно сразу задавать вопрос со словами «по документации ...».",
                        f"Если знаете точную страницу, сохраните её командой {_code('/docs_fetch https://...')}.",
                    ],
                ),
            ],
        ),
        MAIN_KEYBOARD,
    )


async def docs_remove_command(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    if not _allowed(update.effective_user.id if update.effective_user else None):
        await _deny(update)
        return
    if not _can_manage_materials(update.effective_user.id):
        await _deny_materials(update)
        return
    raw = " ".join(context.args or []).strip()
    if not raw:
        await update.message.reply_text(
            "Укажите домен, добавленный через бота:\n/docs_remove https://docs.example.com",
            reply_markup=MAIN_KEYBOARD,
        )
        return
    domain = official_docs.normalize_allowed_domain(raw)
    if not domain:
        await update.message.reply_text("Не понял домен. Проверьте URL и попробуйте ещё раз.", reply_markup=MAIN_KEYBOARD)
        return
    if domain in DEFAULT_OFFICIAL_DOC_DOMAINS:
        await update.message.reply_text(
            "Этот домен задан в .env. Через бота можно удалять только домены, добавленные командой /docs_add.",
            reply_markup=MAIN_KEYBOARD,
        )
        return
    document_key = _official_doc_domain_key(domain)
    rows = (
        supabase.table("documents")
        .select("id,metadata")
        .eq("workspace_id", settings.default_workspace_id)
        .eq("document_key", document_key)
        .eq("status", "active")
        .limit(1)
        .execute()
        .data
        or []
    )
    if not rows:
        await update.message.reply_text(
            "Такого домена среди добавленных через бота не нашёл. Посмотрите список: /docs_domains",
            reply_markup=MAIN_KEYBOARD,
        )
        return
    supabase.table("documents").update({"status": "archived"}).eq("id", rows[0]["id"]).execute()
    official_docs.remove_allowed_domain(domain)
    await _reply_system(
        update.message,
        _system_text("Документация", [("Готово", [f"Домен удалён из списка: {_code(domain)}"])]),
        MAIN_KEYBOARD,
    )


async def docs_fetch_command(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    if not _allowed(update.effective_user.id if update.effective_user else None):
        await _deny(update)
        return
    if not _can_manage_materials(update.effective_user.id):
        await _deny_materials(update)
        return
    raw = " ".join(context.args or []).strip()
    if not raw:
        await _reply_system(
            update.message,
            _system_text(
                "Сохранить страницу документации",
                [
                    ("Пример", [_code("/docs_fetch https://docs.example.com/page")]),
                    ("Если домен новый", [f"Сначала добавьте его: {_code('/docs_add https://docs.example.com')}"]),
                ],
            ),
            MAIN_KEYBOARD,
        )
        return
    if not re.match(r"^https?://", raw, flags=re.IGNORECASE):
        await update.message.reply_text(
            "Для /docs_fetch нужна полная ссылка с https://, например:\n/docs_fetch https://docs.example.com/page",
            reply_markup=MAIN_KEYBOARD,
        )
        return
    status_message = await update.message.reply_text("Загружаю страницу документации и сохраняю в RAG-кэш...")
    try:
        page = await rag.cache_official_doc_url(update.effective_user.id, raw)
    except Exception as exc:
        await status_message.edit_text(
            "Не удалось сохранить страницу.\n\n"
            f"Причина: {str(exc)[:600]}\n\n"
            "Проверьте, что домен добавлен через /docs_add и страница открывается без авторизации."
        )
        return
    await status_message.edit_text(
        _system_text(
            "Документация сохранена",
            [
                ("Страница", [f"{_h(page.title or page.url)}", _h(page.url)]),
                ("Что дальше", ["Теперь можно задавать вопрос по этой документации. Бот сможет найти страницу через RAG."]),
            ],
        ),
        parse_mode="HTML",
    )


async def _scheduled_official_docs_refresh() -> None:
    await asyncio.sleep(20)
    interval_seconds = max(settings.official_docs_refresh_interval_days, 1) * 24 * 60 * 60
    while True:
        try:
            refresh_ids = settings.owner_ids or settings.admin_ids
            if not refresh_ids:
                logger.info("Official docs refresh skipped: OWNER_IDS and ADMIN_IDS are empty")
            else:
                user_id = sorted(refresh_ids)[0]
                result = await rag.refresh_stale_official_docs(user_id)
                logger.info("Official docs scheduled refresh result: %s", result)
        except asyncio.CancelledError:
            raise
        except Exception:
            logger.exception("Official docs scheduled refresh failed")
        await asyncio.sleep(interval_seconds)


async def _post_init(application: Application) -> None:
    try:
        access.ensure_owner_rows()
    except Exception:
        logger.exception("Failed to ensure owner users")
    if settings.official_docs_enabled and settings.official_docs_refresh_interval_days > 0:
        asyncio.create_task(_scheduled_official_docs_refresh())


async def help_command(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    if not _allowed(update.effective_user.id if update.effective_user else None):
        await _deny(update)
        return
    await update.message.reply_text(
        COMPACT_HELP_TEXT,
        parse_mode="HTML",
        reply_markup=MAIN_KEYBOARD,
    )
    return
    await update.message.reply_text(
        "Как пользоваться:\n\n"
        "1. Чтобы загрузить материалы, нажмите «Загрузить материалы» и отправьте файлы pdf, txt, md или json.\n"
        "2. Если материалы относятся к конкретному курсу, сначала нажмите «Курс» или напишите /course Название курса.\n"
        "3. Чтобы задать вопрос, просто отправьте текст или перешлите сообщение из другого чата.\n"
        "4. Первая пересылка вне режима загрузки автоматически создаёт новую тему. Следующие пересланные сообщения продолжают эту же тему.\n"
        "5. Картинки по умолчанию анализируются через GigaChat Vision.\n"
        "6. Переключить зрение можно командами /vision gigachat, /vision openrouter, /vision ollama или /vision off.\n"
        "7. Бесплатные vision-модели OpenRouter: /vision_models, выбрать: /vision_model 1.\n"
        "8. Качество финального ответа: /quality lite, /quality pro или /quality max. Картинки это не меняет.\n"
        "9. Бесплатные модели OpenRouter: /models, выбрать: /model 1 или /model <id>, назад: /model gigachat.\n"
        "10. Бесплатные embedding-модели OpenRouter справочно: /embedding_models.\n"
        "11. Для выбора старой темы нажмите «Диалоги», затем отправьте номер: /use 1.\n"
        "12. Для краткой выжимки текущей темы нажмите «Сводка».",
        reply_markup=MAIN_KEYBOARD,
    )


async def whoami(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    if not _allowed(update.effective_user.id if update.effective_user else None):
        await _deny(update)
        return
    user_id = update.effective_user.id
    role = access.role_for(user_id)
    await _reply_system(
        update.message,
        _system_text(
            "Доступ",
            [
                ("Ваш профиль", [f"Telegram ID: {_code(user_id)}", f"Роль: <b>{_h(role)}</b>"]),
                ("База материалов", [f"Общая workspace: {_code(settings.default_workspace_id)}"]),
            ],
        ),
        MAIN_KEYBOARD,
    )


async def users_command(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    if not _allowed(update.effective_user.id if update.effective_user else None):
        await _deny(update)
        return
    if not _is_owner(update.effective_user.id):
        await _reply_system(update.message, _system_text("Пользователи", [("Доступ закрыт", ["Список пользователей видит только владелец."])]), MAIN_KEYBOARD)
        return
    users = access.list_users()
    if not users:
        await _reply_system(update.message, _system_text("Пользователи", [("Пока пусто", ["Таблица пользователей ещё не заполнена."])]), MAIN_KEYBOARD)
        return
    lines = []
    for item in users:
        status = "active" if item.get("is_active") else "inactive"
        lines.append(f"{_code(item.get('telegram_user_id'))} · {_h(item.get('role'))} · {_h(status)}")
    await _reply_system(
        update.message,
        _system_text(
            "Пользователи",
            [("Список", lines), ("Команды", [f"{_code('/add_user 123456789')}", f"{_code('/add_user 123456789 admin')}", f"{_code('/remove_user 123456789')}"])],
        ),
        MAIN_KEYBOARD,
    )


async def add_user_command(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    if not _allowed(update.effective_user.id if update.effective_user else None):
        await _deny(update)
        return
    if not _is_owner(update.effective_user.id):
        await _reply_system(update.message, _system_text("Пользователи", [("Доступ закрыт", ["Добавлять пользователей может только владелец."])]), MAIN_KEYBOARD)
        return
    if not context.args or not context.args[0].isdigit():
        await _reply_system(update.message, _system_text("Пользователи", [("Нужен Telegram ID", [f"Пример: {_code('/add_user 123456789')}", f"Админ: {_code('/add_user 123456789 admin')}"])]), MAIN_KEYBOARD)
        return
    telegram_user_id = int(context.args[0])
    role = (context.args[1].strip().lower() if len(context.args) > 1 else "user")
    if role not in {"user", "admin"}:
        await _reply_system(update.message, _system_text("Пользователи", [("Роль не подходит", ["Можно указать только user или admin. Роль owner задаётся только через OWNER_IDS в .env."])]), MAIN_KEYBOARD)
        return
    try:
        user = access.add_user(telegram_user_id, role=role, added_by=update.effective_user.id)
    except Exception as exc:
        logger.exception("Add user failed")
        await _reply_system(update.message, _system_text("Пользователи", [("Не удалось добавить", [_h(exc)])]), MAIN_KEYBOARD)
        return
    await _reply_system(
        update.message,
        _system_text("Пользователи", [("Готово", [f"{_code(user.get('telegram_user_id'))} добавлен с ролью <b>{_h(user.get('role'))}</b>."])]),
        MAIN_KEYBOARD,
    )


async def remove_user_command(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    if not _allowed(update.effective_user.id if update.effective_user else None):
        await _deny(update)
        return
    if not _is_owner(update.effective_user.id):
        await _reply_system(update.message, _system_text("Пользователи", [("Доступ закрыт", ["Удалять пользователей может только владелец."])]), MAIN_KEYBOARD)
        return
    if not context.args or not context.args[0].isdigit():
        await _reply_system(update.message, _system_text("Пользователи", [("Нужен Telegram ID", [f"Пример: {_code('/remove_user 123456789')}"])]), MAIN_KEYBOARD)
        return
    telegram_user_id = int(context.args[0])
    if _is_owner(telegram_user_id):
        await _reply_system(update.message, _system_text("Пользователи", [("Нельзя отключить owner", ["Владельцы задаются через OWNER_IDS в .env."])]), MAIN_KEYBOARD)
        return
    try:
        user = access.deactivate_user(telegram_user_id)
    except Exception as exc:
        logger.exception("Remove user failed")
        await _reply_system(update.message, _system_text("Пользователи", [("Не удалось отключить", [_h(exc)])]), MAIN_KEYBOARD)
        return
    if not user:
        await _reply_system(update.message, _system_text("Пользователи", [("Не найден", [f"{_code(telegram_user_id)} не найден в списке пользователей."])]), MAIN_KEYBOARD)
        return
    await _reply_system(update.message, _system_text("Пользователи", [("Готово", [f"{_code(telegram_user_id)} отключён."])]), MAIN_KEYBOARD)


async def new_dialog(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    if not _allowed(update.effective_user.id if update.effective_user else None):
        await _deny(update)
        return
    await _cancel_forwarded_batch(context)
    dialog = dialogs.create_dialog(update.effective_user.id)
    context.user_data["forward_thread_active"] = True
    context.user_data["awaiting_topic_first_message"] = True
    await _reply_system(
        update.message,
        _system_text(
            "Новая тема",
            [
                ("Готово", [f"Тема создана: {_h(dialog['title'])}", f"ID: {_code(_short_dialog_id(dialog['dialog_id']))}"]),
                ("Что дальше", ["Отправьте вопрос, скриншот или пересланное сообщение. Всё попадёт в эту тему."]),
            ],
        ),
        MAIN_KEYBOARD,
    )


async def history(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    if not _allowed(update.effective_user.id if update.effective_user else None):
        await _deny(update)
        return
    rows = dialogs.list_dialogs(update.effective_user.id)
    if not rows:
        await _reply_system(
            update.message,
            _system_text("Диалоги", [("Пока пусто", ["Тем ещё нет. Нажмите <b>Новая тема</b> или просто отправьте вопрос."])]),
            MAIN_KEYBOARD,
        )
        return
    context.user_data["dialog_choices"] = rows
    lines = []
    for index, row in enumerate(rows, start=1):
        active = "текущая" if row.get("is_active") else _short_dialog_id(row["dialog_id"])
        summary = (row.get("summary") or "").strip()
        summary_line = f"\n   {summary[:120]}" if summary else ""
        lines.append(f"{index}. <b>{_h(row['title'])}</b> [{_h(active)}]{_h(summary_line)}")
    await _reply_system(
        update.message,
        _system_text(
            "Диалоги",
            [("Последние темы", lines)],
            f"Открыть тему: {_code('/use 2')}",
        ),
        MAIN_KEYBOARD,
    )


async def use_dialog_by_number(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    if not _allowed(update.effective_user.id if update.effective_user else None):
        await _deny(update)
        return
    if not context.args or not context.args[0].isdigit():
        await _reply_system(update.message, _system_text("Диалоги", [("Нужно выбрать номер", [f"Пример: {_code('/use 1')}"])]), MAIN_KEYBOARD)
        return
    choices = context.user_data.get("dialog_choices") or dialogs.list_dialogs(update.effective_user.id)
    index = int(context.args[0]) - 1
    if index < 0 or index >= len(choices):
        await _reply_system(update.message, _system_text("Диалоги", [("Не нашёл такой номер", ["Нажмите <b>Диалоги</b> и выберите номер из списка."])]), MAIN_KEYBOARD)
        return
    dialog = dialogs.set_current(update.effective_user.id, choices[index]["dialog_id"])
    if not dialog:
        await _reply_system(update.message, _system_text("Диалоги", [("Не найдено", ["Эта тема уже недоступна или была удалена."])]), MAIN_KEYBOARD)
        return
    await _cancel_forwarded_batch(context)
    context.user_data["forward_thread_active"] = True
    summary = (dialog.get("summary") or "").strip()
    sections = [("Активная тема", [f"<b>{_h(dialog['title'])}</b>", f"ID: {_code(_short_dialog_id(dialog['dialog_id']))}"])]
    if summary:
        sections.append(("Сводка", [_h(summary)]))
    await _reply_system(update.message, _system_text("Диалоги", sections, "Теперь следующие вопросы попадут в эту тему."), MAIN_KEYBOARD)


async def use_dialog(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    if not _allowed(update.effective_user.id if update.effective_user else None):
        await _deny(update)
        return
    if not context.args:
        await _reply_system(update.message, _system_text("Диалоги", [("Нужен dialog_id", [f"Пример: {_code('/use_dialog <uuid>')}"])]), MAIN_KEYBOARD)
        return
    dialog = dialogs.set_current(update.effective_user.id, context.args[0])
    if not dialog:
        await _reply_system(update.message, _system_text("Диалоги", [("Не найдено", ["Проверьте dialog_id или откройте список через /history."])]), MAIN_KEYBOARD)
        return
    await _cancel_forwarded_batch(context)
    context.user_data["forward_thread_active"] = True
    await _reply_system(
        update.message,
        _system_text("Диалоги", [("Активная тема", [f"<b>{_h(dialog['title'])}</b>", f"ID: {_code(dialog['dialog_id'])}"])]),
        MAIN_KEYBOARD,
    )


async def current(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    if not _allowed(update.effective_user.id if update.effective_user else None):
        await _deny(update)
        return
    dialog = dialogs.get_or_create_current(update.effective_user.id)
    summary = (dialog.get("summary") or "").strip()
    sections = [("Текущая тема", [f"<b>{_h(dialog['title'])}</b>", f"ID: {_code(_short_dialog_id(dialog['dialog_id']))}"])]
    if summary:
        sections.append(("Сводка", [_h(summary)]))
    await _reply_system(update.message, _system_text("Текущая тема", sections), MAIN_KEYBOARD)


async def summarize_current_dialog(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    if not _allowed(update.effective_user.id if update.effective_user else None):
        await _deny(update)
        return
    await _cancel_forwarded_batch(context)
    dialog = dialogs.get_or_create_current(update.effective_user.id)
    messages = dialogs.get_messages(dialog["dialog_id"], limit=30)
    if not messages:
        await _reply_system(update.message, _system_text("Сводка", [("Пока нечего делать", ["В текущей теме ещё нет сообщений."])]), MAIN_KEYBOARD)
        return

    compact_lines = []
    for message in messages:
        role = "Пользователь" if message.get("role") == "user" else "AI kurator"
        content = (message.get("content") or "").strip()
        if content:
            compact_lines.append(f"{role}: {content[:1200]}")
        attachments = message.get("attachments") or []
        for attachment in attachments[:3]:
            vision_text = (attachment.get("vision_text") or "").strip()
            if vision_text:
                compact_lines.append(f"Текст со скриншота: {vision_text[:800]}")

    prompt = (
        "Сделай короткую сводку текущего диалога для AI kurator на русском языке.\n"
        "Нужно 3-6 строк: о чем тема, какая проблема у студента, что уже советовали, "
        "что осталось проверить или сделать дальше. Без длинных вступлений.\n\n"
        + "\n\n".join(compact_lines)
    )
    await update.message.chat.send_action(ChatAction.TYPING)
    try:
        summary = await gigachat.answer(
            "Ты делаешь краткие рабочие сводки диалогов для AI kurator.",
            prompt[: settings.max_context_chars],
        )
    except Exception as exc:
        logger.exception("Dialog summary failed")
        await _reply_system(update.message, _system_text("Сводка", [("Не получилось", [f"{_h(exc)}"])]), MAIN_KEYBOARD)
        return
    dialogs.update_summary(dialog["dialog_id"], summary)
    await _reply_system(
        update.message,
        _system_text("Сводка", [("Текущая тема", [_h(summary)])]),
        MAIN_KEYBOARD,
    )


async def handle_document(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    if not _allowed(update.effective_user.id if update.effective_user else None):
        await _deny(update)
        return
    _load_user_preferences_for_update(update, context)

    message = update.message
    document = message.document
    if not document:
        return
    if context.user_data.get("mode") == "upload" and not _can_manage_materials(update.effective_user.id):
        await _deny_materials(update)
        return
    if _should_batch_related_message(update, context, message.caption or ""):
        _pause_forwarded_batch_timer(context)

    max_bytes = settings.max_file_size_mb * 1024 * 1024
    if document.file_size and document.file_size > max_bytes:
        await message.reply_text(f"Файл слишком большой. Лимит: {settings.max_file_size_mb} МБ.")
        return

    await message.chat.send_action(ChatAction.TYPING)
    path = await _download_file(context, document.file_id, document.file_name or "file")
    file_type = detect_file_type(document.file_name or path.name)
    mode = context.user_data.get("mode")
    current_course = context.user_data.get("course")
    caption_course = _course_from_upload_caption(message.caption or "") if mode == "upload" else None
    if caption_course:
        current_course = caption_course
        context.user_data["course"] = caption_course

    if mode == "upload":
        await message.reply_text(
            "Файл принят. Сначала готовлю текстовую версию для RAG: извлекаю текст, а для PDF/картинок описываю визуальные части.\n\n"
            f"Группа/курс: {current_course or 'не указано'}\n"
            f"Vision для подготовки: {_vision_provider(context)} ({_vision_model(context)})"
        )
        try:
            text, metadata = await prepare_document_text(
                path,
                document.file_name or path.name,
                settings,
                lambda image_path, prompt: _analyze_image_with_selected_vision(context, image_path, prompt),
            )
        except ValueError as exc:
            _cleanup_ingest_files(path, None)
            await message.reply_text(str(exc))
            return
        except Exception as exc:
            logger.exception("Document textification failed")
            _cleanup_ingest_files(path, None)
            await message.reply_text(f"Не удалось подготовить текстовую версию файла: {exc}")
            return

        processed_text_path = metadata.get("processed_text_path")
        metadata.update({"telegram_file_id": document.file_id})
        if settings.keep_local_ingest_files:
            metadata["local_path"] = str(path)
        else:
            metadata.pop("processed_text_path", None)
            metadata["local_files_cleanup"] = "deleted_after_ingest"
        if current_course:
            metadata["course"] = current_course
        material_key = context.user_data.get("material_key")
        if material_key:
            metadata["material_key"] = material_key
        await message.reply_text("Текстовая версия готова. Делаю чанки и embeddings...")
        try:
            result = await rag.ingest_document(
                telegram_user_id=update.effective_user.id,
                filename=document.file_name or path.name,
                file_type=file_type,
                text=text,
                metadata=metadata,
                document_key=material_key,
            )
        except OllamaEmbeddingError as exc:
            logger.warning("Ollama embeddings failed while ingesting document: %s", exc)
            _cleanup_ingest_files(path, {"processed_text_path": processed_text_path})
            await message.reply_text(
                "Не удалось сделать embeddings: Ollama сейчас не отвечает.\n\n"
                "Запустите Ollama и модель, затем отправьте файл ещё раз:\n"
                "ollama serve\n"
                "ollama list\n\n"
                f"Нужная модель: {settings.ollama_embedding_model}\n\n"
                f"Техническая причина: {exc}"
            )
            return
        except Exception as exc:
            logger.exception("Document ingest failed")
            _cleanup_ingest_files(path, {"processed_text_path": processed_text_path})
            await message.reply_text(f"Не удалось загрузить файл в базу: {exc}")
            return
        deleted_files = _cleanup_ingest_files(path, {"processed_text_path": processed_text_path})
        if context.user_data.get("material_key_once"):
            context.user_data.pop("material_key", None)
            context.user_data.pop("material_key_once", None)
        if result.get("skipped"):
            await message.reply_text(
                f"Дубль не создан: материал уже есть в базе без изменений.\n"
                f"Ключ: {result.get('document_key')}\n"
                f"Версия: v{result.get('version')}\n"
                f"Локальные файлы: {'удалены' if deleted_files else 'не сохранялись'}",
                reply_markup=UPLOAD_KEYBOARD,
            )
            return
        vision_errors_count = len(metadata.get("pdf_vision_errors") or [])
        vision_note = ""
        if metadata.get("pdf_inline_images_described") is not None:
            vision_note = f"\nОписано изображений: {metadata.get('pdf_inline_images_described')}"
        if vision_errors_count:
            vision_note += f"\nНе удалось описать изображений: {vision_errors_count}"
        await message.reply_text(
            f"Готово: {document.file_name or path.name}\n"
            f"Сохранено чанков: {result['chunks_count']}\n"
            f"Материал: {result.get('document_key')}\n"
            f"Версия: v{result.get('version')}\n"
            f"Режим: {'обновление' if result.get('updated') else 'новый материал'}\n"
            f"Локальные файлы: {'удалены после загрузки' if deleted_files else 'не сохранялись'}"
            f"{vision_note}\n\n"
            f"Группа/курс: {current_course or 'не указано'}\n\n"
            "Можно отправить следующий файл или нажать «Завершить загрузку».",
            reply_markup=UPLOAD_KEYBOARD,
        )
        return

    if is_image(document.file_name or path.name):
        await process_image_question(
            update=update,
            context=context,
            path=path,
            telegram_file_id=document.file_id,
            filename=document.file_name or path.name,
            caption=message.caption or "",
            forwarded_title="Пересланный вопрос со скриншотом",
        )
        return

    try:
        text, metadata = load_file_text(path, document.file_name or path.name)
    except ValueError as exc:
        _delete_local_file(path)
        await message.reply_text(str(exc))
        if context.user_data.get("forwarded_batch"):
            _schedule_forwarded_batch_timer(context)
        return

    metadata.update({"telegram_file_id": document.file_id})
    if settings.keep_local_ingest_files:
        metadata["local_path"] = str(path)
    if current_course:
        metadata["course"] = current_course
    if mode == "upload":
        await message.reply_text("Файл принят. Делаю чанки и эмбеддинги...")
        try:
            result = await rag.ingest_document(
                telegram_user_id=update.effective_user.id,
                filename=document.file_name or path.name,
                file_type=file_type,
                text=text,
                metadata=metadata,
            )
        except OllamaEmbeddingError as exc:
            logger.warning("Ollama embeddings failed while ingesting document: %s", exc)
            _delete_local_file(path)
            await message.reply_text(
                "Не удалось сделать эмбеддинги: Ollama сейчас не отвечает.\n\n"
                "Запустите Ollama и модель, затем отправьте файл ещё раз:\n"
                "ollama serve\n"
                "ollama list\n\n"
                f"Нужная модель: {settings.ollama_embedding_model}\n\n"
                f"Техническая причина: {exc}"
            )
            return
        except Exception as exc:
            logger.exception("Document ingest failed")
            _delete_local_file(path)
            await message.reply_text(f"Не удалось загрузить файл в базу: {exc}")
            return
        deleted_files = _cleanup_ingest_files(path, metadata)
        await message.reply_text(
            f"Готово: {document.file_name or path.name}\n"
            f"Сохранено чанков: {result['chunks_count']}\n\n"
            f"Курс: {current_course or 'не указан'}\n\n"
            f"Локальные файлы: {'удалены после загрузки' if deleted_files else 'не сохранялись'}\n\n"
            "Можно отправить следующий файл или нажать «Завершить загрузку».",
            reply_markup=UPLOAD_KEYBOARD,
        )
        return

    question = message.caption or "Проанализируй файл как часть вопроса."
    if file_type in {"json", "txt", "md"}:
        question = f"{question}\n\nСодержимое файла:\n{text[:6000]}"
    attachment = {"type": "document", **metadata}
    _cleanup_attachment_file(path, attachment)
    if _should_batch_related_message(update, context, message.caption or ""):
        await _queue_forwarded_part(update, context, question, [attachment], "Пересланный файл")
        return
    await answer_user_question(update, context, question, [attachment])


async def process_image_question(
    update: Update,
    context: ContextTypes.DEFAULT_TYPE,
    path: Path,
    telegram_file_id: str,
    filename: str,
    caption: str,
    forwarded_title: str,
) -> None:
    message = update.message
    attachment = {
        "type": "image",
        "local_path": str(path),
        "telegram_file_id": telegram_file_id,
        "original_filename": filename,
    }
    vision_text = ""
    provider = _vision_provider(context)
    if provider != "off":
        await message.chat.send_action(ChatAction.TYPING)
        vision_prompt = (
            "Посмотри на изображение как AI kurator. "
            "Если на изображении есть текст, ошибка, интерфейс, код, workflow или настройки, "
            "извлеки текст дословно насколько возможно и кратко опиши только видимые элементы: "
            "названия сервисов, нод, кнопок, полей, статусы, подсвеченные ошибки и связи между блоками. "
            "Не предлагай исправления и не делай технический вывод, если он не написан на изображении. "
            "Ответь на русском. Не придумывай то, чего не видно."
        )
        if caption:
            vision_prompt += f"\nПодпись пользователя: {caption}"
        try:
            if provider == "ollama":
                vision_text = await local_vision.analyze_image(path, caption)
                attachment["vision_provider"] = "ollama"
                attachment["vision_model"] = settings.ollama_vision_model
            elif provider == "openrouter":
                selected_vision_model = _vision_model(context)
                vision_errors = []
                used_vision_model = ""
                tried = set()
                for vision_model in [selected_vision_model, *await _free_openrouter_vision_model_ids()]:
                    if vision_model in tried:
                        continue
                    tried.add(vision_model)
                    try:
                        vision_text = await openrouter.analyze_image(path, vision_prompt, vision_model)
                        used_vision_model = vision_model
                        break
                    except OpenRouterError as exc:
                        vision_errors.append({"model": vision_model, "error": str(exc)})
                if used_vision_model:
                    attachment["vision_provider"] = "openrouter"
                    attachment["vision_model"] = used_vision_model
                    if used_vision_model != selected_vision_model:
                        attachment["vision_fallback"] = f"{selected_vision_model} -> {used_vision_model}"
                else:
                    attachment["vision_errors"] = vision_errors[:5]
                    error_text = "; ".join(f"{item.get('model')}: {item.get('error')}" for item in vision_errors[:3])
                    vision_text = await _fallback_to_gigachat_vision(
                        path,
                        vision_prompt,
                        attachment,
                        f"OpenRouter vision failed for all tried models. {error_text}",
                        vision_errors,
                    )
            else:
                vision_text = await gigachat.analyze_image(path, vision_prompt, settings.gigachat_vision_model)
                attachment["vision_provider"] = "gigachat"
                attachment["vision_model"] = settings.gigachat_vision_model
            attachment["vision_text"] = vision_text
        except (GigaChatAuthError, GigaChatRateLimitError, OllamaVisionError, OpenRouterError) as exc:
            attachment["vision_error"] = str(exc)
            await _maybe_report_vision_error(
                update,
                message,
                context,
                "Картинку сохранил, но не смог распознать её автоматически. "
                "Если на скриншоте важный текст, продублируйте его сообщением.",
            )
        except GigaChatError as exc:
            try:
                vision_text = await _fallback_to_openrouter_vision(context, path, vision_prompt, attachment, str(exc))
                attachment["vision_text"] = vision_text
            except GigaChatError:
                attachment["vision_error"] = str(exc)
                await _maybe_report_vision_error(
                    update,
                    message,
                    context,
                    "Картинку сохранил, но не смог распознать её автоматически. "
                    "Если на скриншоте важный текст, продублируйте его сообщением.",
                )
        except Exception as exc:
            logger.exception("Image document vision failed")
            attachment["vision_error"] = str(exc)
            await _maybe_report_vision_error(
                update,
                message,
                context,
                "Картинку сохранил, но не смог распознать её автоматически. "
                "Если на скриншоте важный текст, продублируйте его сообщением.",
            )

    vision_text = _sanitize_vision_text_for_prompt(vision_text)
    if vision_text:
        attachment["vision_text"] = vision_text

    question = _text_for_image_batch_part(caption, vision_text, bool(attachment.get("vision_error")))
    _cleanup_attachment_file(path, attachment)
    if _should_batch_related_message(update, context, caption):
        await _queue_forwarded_part(update, context, question, [attachment], forwarded_title)
        return
    if not question and attachment.get("vision_error"):
        question = (
            "Скриншот приложен, но автоматическое распознавание изображения не сработало. "
            "Если в тексте вопроса уже есть ошибка или описание проблемы, отвечай по ним. "
            "Если без текста со скриншота нельзя понять проблему, попроси прислать текст ошибки или настройки."
        )
    await answer_user_question(update, context, question, [attachment])


async def handle_photo(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    if not _allowed(update.effective_user.id if update.effective_user else None):
        await _deny(update)
        return
    _load_user_preferences_for_update(update, context)
    message = update.message
    photo = message.photo[-1]
    if _should_batch_related_message(update, context, message.caption or ""):
        _pause_forwarded_batch_timer(context)
    filename = f"photo_{photo.file_unique_id}.jpg"
    path = await _download_file(context, photo.file_id, filename)
    attachment = {"type": "image", "local_path": str(path), "telegram_file_id": photo.file_id}
    caption = message.caption or ""
    vision_text = ""
    provider = _vision_provider(context)
    if provider != "off":
        await message.chat.send_action(ChatAction.TYPING)
        vision_prompt = (
            "Посмотри на изображение как AI kurator. "
            "Если на изображении есть текст, ошибка, интерфейс, код, workflow или настройки, "
            "извлеки текст дословно насколько возможно и кратко опиши только видимые элементы: "
            "названия сервисов, нод, кнопок, полей, статусы, подсвеченные ошибки и связи между блоками. "
            "Не предлагай исправления и не делай технический вывод, если он не написан на изображении. "
            "Ответь на русском. Не придумывай то, чего не видно."
        )
        if caption:
            vision_prompt += f"\nПодпись пользователя: {caption}"
        try:
            if provider == "ollama":
                vision_text = await local_vision.analyze_image(path, caption)
                attachment["vision_provider"] = "ollama"
                attachment["vision_model"] = settings.ollama_vision_model
            elif provider == "openrouter":
                selected_vision_model = _vision_model(context)
                vision_errors = []
                used_vision_model = ""
                for vision_model in [selected_vision_model, *await _free_openrouter_vision_model_ids()]:
                    if vision_model in {error.get("model") for error in vision_errors if isinstance(error, dict)}:
                        continue
                    try:
                        vision_text = await openrouter.analyze_image(path, vision_prompt, vision_model)
                        used_vision_model = vision_model
                        break
                    except OpenRouterError as exc:
                        vision_errors.append({"model": vision_model, "error": str(exc)})
                if not used_vision_model:
                    attachment["vision_errors"] = vision_errors[:5]
                    error_text = "; ".join(f"{item.get('model')}: {item.get('error')}" for item in vision_errors[:3])
                    vision_text = await _fallback_to_gigachat_vision(
                        path,
                        vision_prompt,
                        attachment,
                        f"OpenRouter vision failed for all tried models. {error_text}",
                        vision_errors,
                    )
                else:
                    attachment["vision_provider"] = "openrouter"
                    attachment["vision_model"] = used_vision_model
                    if used_vision_model != selected_vision_model:
                        attachment["vision_fallback"] = f"{selected_vision_model} -> {used_vision_model}"
            else:
                vision_text = await gigachat.analyze_image(path, vision_prompt, settings.gigachat_vision_model)
                attachment["vision_provider"] = "gigachat"
                attachment["vision_model"] = settings.gigachat_vision_model
            attachment["vision_text"] = vision_text
        except GigaChatAuthError as exc:
            attachment["vision_error"] = str(exc)
            await _maybe_report_vision_error(update, message, context, f"Картинку сохранил, но GigaChat Vision не прошёл авторизацию: {exc}")
        except GigaChatRateLimitError as exc:
            attachment["vision_error"] = str(exc)
            await _maybe_report_vision_error(update, message, context, f"Картинку сохранил, но сработал лимит GigaChat Vision: {exc}")
        except GigaChatError as exc:
            try:
                vision_text = await _fallback_to_openrouter_vision(context, path, vision_prompt, attachment, str(exc))
                attachment["vision_text"] = vision_text
            except GigaChatError:
                attachment["vision_error"] = str(exc)
                await _maybe_report_vision_error(update, message, context, f"Картинку сохранил, но GigaChat Vision не смог её прочитать: {exc}")
        except OllamaVisionError as exc:
            attachment["vision_error"] = str(exc)
            await _maybe_report_vision_error(
                update,
                message,
                context,
                "Картинку сохранил, но локальная Ollama vision не ответила.\n\n"
                f"Проверьте Ollama и модель: ollama pull {settings.ollama_vision_model}\n"
                "Можно переключиться обратно в облако: /vision gigachat",
            )
        except OpenRouterAuthError as exc:
            attachment["vision_error"] = str(exc)
            await _maybe_report_vision_error(update, message, context, f"Картинку сохранил, но OpenRouter Vision не прошёл авторизацию: {exc}")
        except OpenRouterRateLimitError as exc:
            attachment["vision_error"] = str(exc)
            await _maybe_report_vision_error(update, message, context, f"Картинку сохранил, но сработал лимит OpenRouter Vision: {exc}")
        except OpenRouterError as exc:
            attachment["vision_error"] = str(exc)
            await _maybe_report_vision_error(
                update,
                message,
                context,
                f"Картинку сохранил, но OpenRouter Vision не смог её прочитать: {exc}\n\n"
                "Попробуйте /vision_models и выберите другую модель или вернитесь на /vision gigachat.",
            )
        except Exception as exc:
            logger.exception("Image vision failed")
            attachment["vision_error"] = str(exc)
            await _maybe_report_vision_error(
                update,
                message,
                context,
                "Картинку сохранил, но не смог распознать её.\n\n"
                "Бот продолжит отвечать по подписи и истории. Если на скриншоте важный текст, продублируйте его сообщением.",
            )
    vision_text = _sanitize_vision_text_for_prompt(vision_text)
    if vision_text:
        attachment["vision_text"] = vision_text

    question = _text_for_image_batch_part(caption, vision_text, bool(attachment.get("vision_error")))
    _cleanup_attachment_file(path, attachment)
    if _should_batch_related_message(update, context, caption):
        await _queue_forwarded_part(update, context, question, [attachment], "Пересланный вопрос со скриншотами")
        return
    if not question and attachment.get("vision_error"):
        question = (
            "Скриншот приложен, но автоматическое распознавание изображения не сработало. "
            "Если в тексте вопроса уже есть ошибка или описание проблемы, отвечай по ним. "
            "Если без текста со скриншота нельзя понять проблему, попроси прислать текст ошибки или настройки."
        )
    await answer_user_question(update, context, question, [attachment])


async def handle_text(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    if not _allowed(update.effective_user.id if update.effective_user else None):
        await _deny(update)
        return
    _load_user_preferences_for_update(update, context)
    text = update.message.text.strip()
    logger.info(
        "Incoming text from user=%s chat=%s len=%s preview=%r",
        update.effective_user.id if update.effective_user else None,
        update.effective_chat.id if update.effective_chat else None,
        len(text),
        text[:120],
    )
    if text in {"Загрузить материалы", "Загрузить файл"}:
        await upload_command(update, context)
        return
    if text == "Завершить загрузку":
        await done_upload(update, context)
        return
    if text in {"Новая тема", "Новый вопрос"}:
        context.user_data.pop("mode", None)
        context.user_data["forward_thread_active"] = True
        await new_dialog(update, context)
        return
    if text == "Курс":
        await set_course(update, context)
        return
    if text == "Статус":
        await status(update, context)
        return
    if text == "Материалы":
        await list_materials(update, context)
        return
    if text == "Настройки":
        await settings_menu(update, context)
        return
    if text == "Бесплатно":
        await enable_free_models(update, context)
        return
    if text == "Назад":
        await status(update, context)
        return
    if text in {"Источники ответа", "Почему ответ?"}:
        await explain_last_answer(update, context)
        return
    if text in {"История", "Диалоги"}:
        await history(update, context)
        return
    if text == "Сводка":
        await summarize_current_dialog(update, context)
        return
    if text == "Помощь":
        await help_command(update, context)
        return
    if text == "Зрение":
        await list_openrouter_vision_models(update, context)
        return
    if text in {"Качество", "Качество GigaChat"}:
        await set_quality(update, context)
        return
    if text == "Модели":
        await list_openrouter_models(update, context)
        return
    if text == "Точность RAG":
        await set_reranker(update, context)
        return
    if text == "Debug RAG":
        await debug_last(update, context)
        return
    if text == "Актуальность":
        await set_verify_docs(update, context)
        return
    if context.user_data.get("forwarded_batch"):
        await _queue_forwarded_part(update, context, text, [], text[:80] or "Продолжение вопроса")
        return
    if _is_forwarded_or_copied(update):
        await _queue_forwarded_part(update, context, text, [], text[:80] or "Пересланный вопрос")
        return
    intake_note_type = classify_intake_note_text(text)
    has_recent_messages = (
        _current_dialog_has_recent_messages(update.effective_user.id)
        if intake_note_type == "context_dependent_instruction" and update.effective_user
        else False
    )
    if should_store_intake_note(intake_note_type, has_recent_messages):
        _set_pending_intake_note(context, text, intake_note_type)
        return
    if _text_expects_related_attachments(text):
        await _queue_forwarded_part(update, context, text, [], text[:80] or "Вопрос со скриншотами")
        return
    intake_note = _pop_pending_intake_note(context)
    intake_note_text = _format_intake_note_for_prompt(intake_note)
    if intake_note_text:
        text = (
            "[INTAKE]\n"
            "Тип: обычный вопрос с предварительным уточнением пользователя.\n\n"
            "[USER_NOTE]\n"
            f"{intake_note_text}\n\n"
            "[FORWARDED_MESSAGES]\n"
            f"Сообщение 1:\n{text}"
        )
    await answer_user_question(update, context, text, [])


async def answer_user_question(
    update: Update,
    context: ContextTypes.DEFAULT_TYPE,
    question: str,
    attachments: list[dict[str, Any]],
) -> None:
    message = update.message
    context.user_data.pop("awaiting_topic_first_message", None)
    await message.chat.send_action(ChatAction.TYPING)
    await _send_rag_answer(
        context=context,
        chat_id=message.chat_id,
        user_id=update.effective_user.id,
        question=question,
        attachments=attachments,
    )


async def _send_rag_answer(
    context: ContextTypes.DEFAULT_TYPE,
    chat_id: int,
    user_id: int,
    question: str,
    attachments: list[dict[str, Any]],
) -> None:
    _load_user_preferences(context, user_id)
    await context.bot.send_chat_action(chat_id=chat_id, action=ChatAction.TYPING)
    pending_message = await context.bot.send_message(
        chat_id=chat_id,
        text="Ответ готовится...",
        reply_markup=MAIN_KEYBOARD,
    )
    try:
        logger.info("RAG answer started user=%s chat=%s len=%s", user_id, chat_id, len(question))
        if rag.is_inventory_question(question):
            answer = rag.answer_inventory_question(user_id, question)
            await _send_formatted_answer(context, chat_id, answer, message_id=pending_message.message_id)
            return

        generation_metadata: dict[str, Any] = {}
        openrouter_fallback_models = []
        if settings.openrouter_api_key:
            try:
                openrouter_fallback_models = await _free_openrouter_text_model_ids()
            except OpenRouterError as exc:
                logger.warning("Could not refresh OpenRouter free text models: %s", exc)
        reranker_fallback_models = []
        if _reranker_provider(context) in {"auto", "openrouter"}:
            try:
                reranker_fallback_models = await _free_openrouter_text_model_ids()
            except OpenRouterError as exc:
                logger.warning("Could not refresh OpenRouter reranker models: %s", exc)
        answer_quality = _quality(context)
        answer_model = _answer_model(context)
        if (
            _answer_provider(context) == "gigachat"
            and answer_quality == "lite"
            and _question_needs_pro_quality(question)
        ):
            answer_quality = "pro"
            answer_model = settings.gigachat_pro_model
            generation_metadata["auto_quality_upgrade"] = "lite -> pro"
        answer = await rag.answer_question(
            user_id,
            question,
            attachments,
            course=context.user_data.get("course"),
            model=answer_model,
            answer_provider=_answer_provider(context),
            openrouter_fallback_models=openrouter_fallback_models,
            reranker_provider=_reranker_provider(context),
            reranker_model=_reranker_model(context),
            reranker_fallback_models=reranker_fallback_models,
            generation_metadata=generation_metadata,
            verify_official_docs=bool(context.user_data.get("verify_official_docs")),
            answer_quality=answer_quality,
        )
        context.user_data["last_generation_metadata"] = generation_metadata
        logger.info(
            "RAG answer ready user=%s chat=%s provider=%s model=%s official_docs=%s",
            user_id,
            chat_id,
            generation_metadata.get("answer_provider"),
            generation_metadata.get("answer_model"),
            generation_metadata.get("official_docs_used"),
        )
    except GigaChatAuthError as exc:
        await _send_or_edit_text(context, chat_id, f"Ошибка авторизации GigaChat: {exc}", pending_message.message_id)
        return
    except GigaChatRateLimitError as exc:
        await _send_or_edit_text(context, chat_id, f"Лимит GigaChat: {exc}", pending_message.message_id)
        return
    except OpenRouterAuthError as exc:
        await _send_or_edit_text(context, chat_id, f"Ошибка авторизации OpenRouter: {exc}", pending_message.message_id)
        return
    except OpenRouterRateLimitError as exc:
        await _send_or_edit_text(context, chat_id, f"Лимит OpenRouter: {exc}", pending_message.message_id)
        return
    except OpenRouterError as exc:
        await _send_or_edit_text(
            context,
            chat_id,
            (
                f"Ошибка OpenRouter: {exc}\n\n"
                "Эта бесплатная модель может не поддерживать обычный чат или сейчас недоступна. "
                "Нажмите «Модели» или отправьте /models и выберите другую. "
                "Вернуться на GigaChat можно командой /model gigachat."
            ),
            pending_message.message_id,
        )
        return
    except OllamaEmbeddingError as exc:
        logger.warning("Ollama embeddings failed while answering question: %s", exc)
        reason = str(exc)
        if "input length exceeds the context length" in reason.lower():
            user_text = (
                "Не удалось сделать embedding вопроса: текст слишком длинный для локальной модели Ollama.\n\n"
                "Я уже добавил автоматическое сокращение запроса. Попробуйте отправить вопрос ещё раз."
            )
        else:
            user_text = (
                "Не удалось сделать embedding вопроса: Ollama сейчас не отвечает.\n\n"
                "Запустите Ollama и попробуйте ещё раз:\n"
                "ollama serve\n"
                "ollama list\n\n"
                f"Нужная модель: {settings.ollama_embedding_model}"
            )
        await _send_or_edit_text(context, chat_id, f"{user_text}\n\nТехническая причина: {exc}", pending_message.message_id)
        return
    except Exception as exc:
        logger.exception("Question answering failed")
        await _send_or_edit_text(context, chat_id, f"Не удалось ответить: {exc}", pending_message.message_id)
        return
    await _send_formatted_answer(context, chat_id, answer, message_id=pending_message.message_id)


async def _send_formatted_answer(
    context: ContextTypes.DEFAULT_TYPE,
    chat_id: int,
    answer: str,
    message_id: int | None = None,
) -> None:
    text = format_for_telegram(answer)
    if message_id is not None:
        try:
            await context.bot.edit_message_text(
                chat_id=chat_id,
                message_id=message_id,
                text=text,
                parse_mode="HTML",
            )
            return
        except TelegramError as exc:
            logger.warning("Could not edit pending answer message, sending new one: %s", exc)
            with contextlib.suppress(TelegramError):
                await context.bot.delete_message(chat_id=chat_id, message_id=message_id)
    await context.bot.send_message(chat_id=chat_id, text=text, parse_mode="HTML", reply_markup=MAIN_KEYBOARD)


async def _send_or_edit_text(
    context: ContextTypes.DEFAULT_TYPE,
    chat_id: int,
    text: str,
    message_id: int | None = None,
) -> None:
    if message_id is not None:
        try:
            await context.bot.edit_message_text(
                chat_id=chat_id,
                message_id=message_id,
                text=text,
            )
            return
        except TelegramError as exc:
            logger.warning("Could not edit pending system message, sending new one: %s", exc)
            with contextlib.suppress(TelegramError):
                await context.bot.delete_message(chat_id=chat_id, message_id=message_id)
    await context.bot.send_message(chat_id=chat_id, text=text, reply_markup=MAIN_KEYBOARD)


def main() -> None:
    request = HTTPXRequest(connect_timeout=20, read_timeout=30, write_timeout=30, pool_timeout=20, httpx_kwargs={"trust_env": False})
    get_updates_request = HTTPXRequest(
        connect_timeout=20,
        read_timeout=30,
        write_timeout=30,
        pool_timeout=20,
        httpx_kwargs={"trust_env": False},
    )
    app = (
        Application.builder()
        .token(settings.telegram_bot_token)
        .request(request)
        .get_updates_request(get_updates_request)
        .post_init(_post_init)
        .build()
    )
    app.add_handler(CommandHandler("start", start))
    app.add_handler(CommandHandler("upload", upload_command))
    app.add_handler(CommandHandler("done", done_upload))
    app.add_handler(CommandHandler("course", set_course))
    app.add_handler(CommandHandler("clear_course", clear_course))
    app.add_handler(CommandHandler("material", set_material))
    app.add_handler(CommandHandler("update", update_material))
    app.add_handler(CommandHandler("clear_material", clear_material))
    app.add_handler(CommandHandler("materials", list_materials))
    app.add_handler(CommandHandler("vision", set_vision))
    app.add_handler(CommandHandler("vision_models", list_openrouter_vision_models))
    app.add_handler(CommandHandler("vision_model", set_openrouter_vision_model))
    app.add_handler(CommandHandler("quality", set_quality))
    app.add_handler(CommandHandler("free", enable_free_models))
    app.add_handler(CommandHandler("models", list_openrouter_models))
    app.add_handler(CommandHandler("model", set_answer_model))
    app.add_handler(CommandHandler("reranker", set_reranker))
    app.add_handler(CommandHandler("reranker_models", list_openrouter_reranker_models))
    app.add_handler(CommandHandler("reranker_model", set_reranker_model))
    app.add_handler(CommandHandler("debug_last", debug_last))
    app.add_handler(CommandHandler("settings", settings_menu))
    app.add_handler(CommandHandler("why", explain_last_answer))
    app.add_handler(CommandHandler("verify_docs", set_verify_docs))
    app.add_handler(CommandHandler("docs_domains", docs_domains_command))
    app.add_handler(CommandHandler("docs_add", docs_add_command))
    app.add_handler(CommandHandler("docs_remove", docs_remove_command))
    app.add_handler(CommandHandler("docs_fetch", docs_fetch_command))
    app.add_handler(CommandHandler("embedding_models", list_openrouter_embedding_models))
    app.add_handler(CommandHandler("status", status))
    app.add_handler(CommandHandler("help", help_command))
    app.add_handler(CommandHandler("whoami", whoami))
    app.add_handler(CommandHandler("users", users_command))
    app.add_handler(CommandHandler("add_user", add_user_command))
    app.add_handler(CommandHandler("remove_user", remove_user_command))
    app.add_handler(CommandHandler("new", new_dialog))
    app.add_handler(CommandHandler("history", history))
    app.add_handler(CommandHandler("dialogs", history))
    app.add_handler(CommandHandler("use", use_dialog_by_number))
    app.add_handler(CommandHandler("summary", summarize_current_dialog))
    app.add_handler(CommandHandler("use_dialog", use_dialog))
    app.add_handler(CommandHandler("current", current))
    app.add_handler(MessageHandler(filters.Document.ALL, handle_document))
    app.add_handler(MessageHandler(filters.PHOTO, handle_photo))
    app.add_handler(MessageHandler(filters.TEXT & ~filters.COMMAND, handle_text))
    app.run_polling(allowed_updates=Update.ALL_TYPES, bootstrap_retries=-1)


if __name__ == "__main__":
    main()
