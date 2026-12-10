from __future__ import annotations

import re
import tempfile
from pathlib import Path
from typing import Any, Awaitable, Callable

from config import Settings
from services.file_loader import is_image, load_file_text


VisionAnalyzer = Callable[[Path, str], Awaitable[tuple[str, dict[str, Any]]]]


def _safe_stem(filename: str) -> str:
    name = Path(filename).name
    lower_name = name.lower()
    known_suffix = next(
        (suffix for suffix in (".pdf", ".txt", ".md", ".json", ".png", ".jpg", ".jpeg", ".webp", ".gif", ".bmp") if lower_name.endswith(suffix)),
        "",
    )
    stem = name[: -len(known_suffix)] if known_suffix else name
    stem = stem or "document"
    stem = re.sub(r"[^\w.-]+", "_", stem, flags=re.UNICODE).strip("._")
    return stem[:120] or "document"


async def prepare_document_text(
    path: Path,
    filename: str,
    settings: Settings,
    vision_analyzer: VisionAnalyzer | None = None,
) -> tuple[str, dict[str, Any]]:
    suffix = Path(filename).suffix.lower()

    if is_image(filename):
        if vision_analyzer is None:
            raise ValueError("Для загрузки картинки в RAG нужно включить vision: /vision gigachat или /vision openrouter.")
        text, vision_metadata = await _describe_standalone_image(path, filename, vision_analyzer)
        metadata: dict[str, Any] = {
            "original_filename": filename,
            "textified": True,
            "textified_source": "image_vision",
            **vision_metadata,
        }
        processed_path = _save_processed_text(text, filename, settings)
        metadata["processed_text_path"] = str(processed_path)
        return text, metadata

    if suffix == ".pdf" and settings.rag_textify_pdf_with_vision:
        text, metadata = await _textify_pdf_layout(path, filename, settings, vision_analyzer)
    else:
        text, metadata = load_file_text(path, filename)
        metadata["textified"] = True
        metadata["textified_source"] = "plain_extract"

    processed_path = _save_processed_text(text, filename, settings)
    metadata["processed_text_path"] = str(processed_path)
    return text, metadata


async def _describe_standalone_image(
    path: Path,
    filename: str,
    vision_analyzer: VisionAnalyzer,
) -> tuple[str, dict[str, Any]]:
    prompt = (
        "Перепиши содержимое изображения в текст для RAG-базы знаний. "
        "Если виден текст, интерфейс, таблица, схема, workflow, ошибка или код, извлеки все важное максимально дословно. "
        "Опиши расположение блоков, связи, стрелки, подписи, состояния кнопок и смысл схемы. "
        "Не придумывай то, чего не видно. Пиши по-русски, структурированно, но без markdown-декора."
        f"\n\nИмя файла: {filename}"
    )
    return await vision_analyzer(path, prompt)


async def _textify_pdf_layout(
    path: Path,
    filename: str,
    settings: Settings,
    vision_analyzer: VisionAnalyzer | None,
) -> tuple[str, dict[str, Any]]:
    metadata: dict[str, Any] = {
        "original_filename": filename,
        "textified": True,
        "textified_source": "pdf_layout_text_plus_inline_vision",
        "pdf_layout_text": True,
        "pdf_vision_enabled": vision_analyzer is not None,
        "pdf_vision_errors": [],
        "pdf_inline_images_described": 0,
        "temporary_images_saved": False,
    }

    try:
        import fitz
    except ImportError:
        text, fallback_metadata = load_file_text(path, filename)
        fallback_metadata.update(
            {
                "textified": True,
                "textified_source": "pdf_plain_extract",
                "pdf_layout_text": False,
                "pdf_vision_enabled": False,
                "pdf_vision_error": "PyMuPDF is not installed",
            }
        )
        return text, fallback_metadata

    output: list[str] = [f"# {filename}"]
    with tempfile.TemporaryDirectory(prefix="rag_pdf_") as temp_dir:
        temp_path = Path(temp_dir)
        with fitz.open(path) as document:
            total_pages = len(document)
            pages_to_process = (
                total_pages
                if settings.rag_textify_pdf_max_pages <= 0
                else min(total_pages, settings.rag_textify_pdf_max_pages)
            )
            metadata["pages"] = total_pages
            metadata["pdf_vision_pages_processed"] = pages_to_process if vision_analyzer else 0
            metadata["pdf_vision_pages_skipped"] = max(total_pages - pages_to_process, 0) if vision_analyzer else total_pages

            for page_number, page in enumerate(document, start=1):
                output.append(f"\n\n[page {page_number}]")
                if page_number <= pages_to_process:
                    page_text = await _textify_pdf_page_layout(
                        page=page,
                        filename=filename,
                        page_number=page_number,
                        settings=settings,
                        vision_analyzer=vision_analyzer,
                        temp_dir=temp_path,
                        metadata=metadata,
                    )
                else:
                    page_text = page.get_text("text", sort=True).strip()
                output.append(page_text or "Текстовый слой на странице не найден.")

    if not metadata["pdf_vision_errors"]:
        metadata.pop("pdf_vision_errors", None)
    return "\n\n".join(output), metadata


async def _textify_pdf_page_layout(
    page: Any,
    filename: str,
    page_number: int,
    settings: Settings,
    vision_analyzer: VisionAnalyzer | None,
    temp_dir: Path,
    metadata: dict[str, Any],
) -> str:
    blocks = (page.get_text("dict", sort=True) or {}).get("blocks") or []
    parts: list[str] = []
    image_index = 0

    for block in sorted(blocks, key=_block_sort_key):
        block_type = block.get("type")
        bbox = block.get("bbox") or []
        if block_type == 0:
            text = _extract_text_block(block)
            if text:
                parts.append(text)
        elif block_type == 1 and vision_analyzer is not None and len(bbox) == 4:
            if not _is_significant_image_block(page, bbox, settings):
                continue
            image_index += 1
            description = await _describe_pdf_inline_image(
                page=page,
                bbox=bbox,
                filename=filename,
                page_number=page_number,
                image_index=image_index,
                settings=settings,
                vision_analyzer=vision_analyzer,
                temp_dir=temp_dir,
                metadata=metadata,
            )
            if description:
                parts.append(description)

    if not parts:
        return page.get_text("text", sort=True).strip()
    return "\n\n".join(parts)


def _block_sort_key(block: dict[str, Any]) -> tuple[float, float]:
    bbox = block.get("bbox") or [0, 0, 0, 0]
    return float(bbox[1] or 0), float(bbox[0] or 0)


def _extract_text_block(block: dict[str, Any]) -> str:
    lines: list[str] = []
    for line in block.get("lines") or []:
        spans = line.get("spans") or []
        line_text = "".join(span.get("text") or "" for span in spans).strip()
        if line_text:
            lines.append(line_text)
    return "\n".join(lines).strip()


def _is_significant_image_block(page: Any, bbox: list[float], settings: Settings) -> bool:
    rect = page.rect
    x0, y0, x1, y1 = [float(value) for value in bbox]
    width = max(x1 - x0, 0)
    height = max(y1 - y0, 0)
    if width < 80 or height < 50:
        return False
    page_area = max(float(rect.width * rect.height), 1.0)
    return (width * height / page_area) >= settings.rag_textify_min_image_area_ratio


async def _describe_pdf_inline_image(
    page: Any,
    bbox: list[float],
    filename: str,
    page_number: int,
    image_index: int,
    settings: Settings,
    vision_analyzer: VisionAnalyzer,
    temp_dir: Path,
    metadata: dict[str, Any],
) -> str:
    try:
        import fitz
    except ImportError:
        return ""

    rect = fitz.Rect(bbox)
    page_rect = page.rect
    padding = 8
    clip = fitz.Rect(
        max(page_rect.x0, rect.x0 - padding),
        max(page_rect.y0, rect.y0 - padding),
        min(page_rect.x1, rect.x1 + padding),
        min(page_rect.y1, rect.y1 + padding),
    )
    if clip.width < 10 or clip.height < 10:
        return ""

    matrix = fitz.Matrix(settings.rag_textify_pdf_render_scale, settings.rag_textify_pdf_render_scale)
    image_path = temp_dir / f"page_{page_number:04d}_image_{image_index:02d}.jpg"
    try:
        pixmap = page.get_pixmap(matrix=matrix, clip=clip, alpha=False)
        pixmap.save(image_path)
        prompt = (
            "Это изображение, схема или скриншот из PDF, вырезанный ровно из места, где он стоит в тексте. "
            "Для RAG-базы подробно опиши его содержание. Если внутри есть текст, перепиши его максимально дословно. "
            "Если это схема, опиши блоки, стрелки, связи, подписи и порядок действий. "
            "Если это интерфейс, опиши видимые поля, кнопки, ошибки, значения и состояние экрана. "
            "Не пересказывай соседний текст страницы и не придумывай невидимые детали."
            f"\n\nФайл: {filename}\nСтраница: {page_number}\nИзображение: {image_index}"
        )
        description, page_metadata = await vision_analyzer(image_path, prompt)
        if int(metadata.get("pdf_inline_images_described") or 0) == 0:
            metadata.update({f"pdf_{key}": value for key, value in page_metadata.items()})
        metadata["pdf_inline_images_described"] = int(metadata.get("pdf_inline_images_described") or 0) + 1
        return f"[image {image_index} on page {page_number}]\n{description.strip()}"
    except Exception as exc:
        metadata.setdefault("pdf_vision_errors", []).append(
            {"page": page_number, "image": image_index, "error": str(exc)}
        )
        return ""


def _save_processed_text(text: str, filename: str, settings: Settings) -> Path:
    settings.processed_dir.mkdir(parents=True, exist_ok=True)
    path = settings.processed_dir / f"{_safe_stem(filename)}.rag.txt"
    path.write_text(text, encoding="utf-8")
    return path
