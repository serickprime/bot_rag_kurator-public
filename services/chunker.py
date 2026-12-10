from __future__ import annotations

import re
from typing import Any


def clean_text(text: str) -> str:
    text = text.replace("\x00", "")
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def chunk_text(text: str, chunk_size: int = 1200, overlap: int = 180) -> list[str]:
    text = clean_text(text)
    if not text:
        return []

    paragraphs = [item.strip() for item in re.split(r"\n\s*\n", text) if item.strip()]
    chunks: list[str] = []
    current = ""

    for paragraph in paragraphs:
        if len(paragraph) > chunk_size:
            if current:
                chunks.append(current.strip())
                current = ""
            for start in range(0, len(paragraph), chunk_size - overlap):
                part = paragraph[start : start + chunk_size].strip()
                if part:
                    chunks.append(part)
            continue

        candidate = f"{current}\n\n{paragraph}".strip() if current else paragraph
        if len(candidate) <= chunk_size:
            current = candidate
        else:
            chunks.append(current.strip())
            prefix = current[-overlap:].strip() if overlap and current else ""
            current = f"{prefix}\n\n{paragraph}".strip() if prefix else paragraph

    if current:
        chunks.append(current.strip())

    return chunks


def chunk_text_with_metadata(text: str, chunk_size: int = 1200, overlap: int = 180) -> list[dict[str, Any]]:
    cleaned = clean_text(text)
    chunks = chunk_text(cleaned, chunk_size=chunk_size, overlap=overlap)
    if not chunks:
        return []

    records: list[dict[str, Any]] = []
    search_from = 0
    for index, chunk in enumerate(chunks):
        start = cleaned.find(chunk, search_from)
        if start < 0:
            start = cleaned.find(chunk)
        if start < 0:
            start = search_from
        end = min(start + len(chunk), len(cleaned))
        search_from = max(start + 1, end - overlap)
        metadata = _chunk_metadata(cleaned, chunk, start, end, index)
        records.append({"content": chunk, "metadata": metadata})
    return records


def _chunk_metadata(text: str, chunk: str, start: int, end: int, index: int) -> dict[str, Any]:
    heading = _nearest_heading(text[:end], chunk)
    page = _nearest_page_marker(text[:end])
    return {
        "chunk_index": index,
        "chunk_heading": heading,
        "chunk_section": heading,
        "page": page,
        "chunk_keywords": _chunk_keywords(chunk),
        "chunk_char_start": start,
        "chunk_char_end": end,
    }


def _nearest_heading(prefix: str, chunk: str) -> str:
    heading_patterns = (
        r"(?m)^\s{0,3}#{1,6}\s+(.{3,140})\s*$",
        r"(?m)^\s*(?:урок|модуль|раздел|глава|шаг)\s+\S.{3,140}\s*$",
    )
    for source in (chunk, prefix[-8000:]):
        candidates: list[str] = []
        for pattern in heading_patterns:
            for match in re.finditer(pattern, source, flags=re.IGNORECASE):
                value = match.group(1) if match.lastindex else match.group(0)
                normalized = " ".join(value.strip(" #\t\r\n:").split())
                if 3 <= len(normalized) <= 140:
                    candidates.append(normalized)
        if candidates:
            return candidates[-1][:140]
    return ""


def _nearest_page_marker(prefix: str) -> int | None:
    page_patterns = (
        r"(?im)^\s*(?:page|страница)\s+(\d{1,5})\s*$",
        r"(?im)^\s*\[(?:page|страница)\s+(\d{1,5})\]\s*$",
    )
    page: int | None = None
    for pattern in page_patterns:
        for match in re.finditer(pattern, prefix[-12000:]):
            try:
                page = int(match.group(1))
            except ValueError:
                continue
    return page


def _chunk_keywords(chunk: str, limit: int = 18) -> list[str]:
    stopwords = {
        "что",
        "как",
        "где",
        "для",
        "или",
        "это",
        "при",
        "the",
        "and",
        "for",
        "with",
        "from",
        "this",
        "that",
    }
    words: list[str] = []
    seen: set[str] = set()
    for match in re.finditer(r"[A-Za-zА-Яа-яЁё0-9_+#./-]{3,}", chunk):
        word = match.group(0).strip(".,;:()[]{}<>").lower()
        if not word or word in stopwords or word in seen:
            continue
        if len(word) > 48:
            continue
        seen.add(word)
        words.append(word)
        if len(words) >= limit:
            break
    return words
