from __future__ import annotations


TOPIC_HINT_ALIASES = (
    "n8n",
    "н8н",
    "noco",
    "nocodb",
    "робокасса",
    "robokassa",
    "юкасса",
    "yookassa",
    "юмани",
    "yoomoney",
    "tilda",
    "тильда",
    "supabase",
    "супабейс",
    "claude code",
    "клод код",
    "gigachat",
    "гигачат",
    "openrouter",
)


def classify_intake_note_text(text: str) -> str:
    normalized = " ".join((text or "").strip().lower().split())
    if not normalized or normalized.startswith("/"):
        return ""
    if "\n" in (text or "") or any(mark in normalized for mark in ("http://", "https://")):
        return ""
    words = normalized.split()
    if len(words) > 10 or len(normalized) > 140:
        return ""

    if normalized in TOPIC_HINT_ALIASES:
        return "topic_hint"
    if any(alias in normalized for alias in TOPIC_HINT_ALIASES) and len(words) <= 5 and "?" not in normalized:
        return "topic_hint"

    style_terms = (
        "коротк",
        "кратк",
        "прост",
        "понятн",
        "подробн",
        "без спис",
        "списком",
        "делов",
        "дружелюб",
        "мягк",
        "человеч",
        "нович",
        "студент",
    )
    task_terms = (
        "ответ",
        "напиш",
        "сформулир",
        "объясн",
        "поясн",
        "разбер",
        "проверь",
        "провер",
        "найди",
        "скажи",
        "помоги",
        "исправ",
        "укажи",
        "оцени",
    )
    source_terms = (
        "по материал",
        "по урок",
        "по базе",
        "по документац",
        "официальн",
        "docs",
        "документац",
    )
    context_refs = (
        "этот",
        "эта",
        "это",
        "этом",
        "тут",
        "здесь",
        "скрин",
        "сообщени",
        "вопрос",
        "студент",
        "изображ",
        "картин",
        "фото",
        "нарис",
        "видно",
    )
    visual_refs = (
        "изображ",
        "картин",
        "фото",
        "скрин",
        "нарис",
        "видно",
    )

    if any(term in normalized for term in source_terms):
        return "source_instruction"
    if any(term in normalized for term in visual_refs) and (
        "?" in normalized or any(term in normalized for term in task_terms) or normalized.startswith(("что ", "где ", "почему "))
    ):
        return "task_instruction"
    if any(term in normalized for term in style_terms) and any(term in normalized for term in task_terms):
        return "answer_style"
    if any(term in normalized for term in style_terms) and len(words) <= 6:
        return "answer_style"
    if any(term in normalized for term in task_terms) and any(term in normalized for term in context_refs):
        return "task_instruction"
    if "?" in normalized and any(term in normalized for term in context_refs):
        return "context_dependent_instruction"
    if any(term in normalized for term in task_terms) and any(term in normalized for term in ("ответ", "вопрос", "скрин", "сообщени", "студент")):
        return "task_instruction"
    return ""


def should_store_intake_note(note_type: str, has_recent_dialog_messages: bool = False) -> bool:
    if not note_type:
        return False
    if note_type == "context_dependent_instruction" and has_recent_dialog_messages:
        return False
    return True
