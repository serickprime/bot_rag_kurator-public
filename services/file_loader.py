from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from pypdf import PdfReader


SUPPORTED_TEXT_EXTENSIONS = {".txt", ".md", ".json"}
SUPPORTED_EXTENSIONS = SUPPORTED_TEXT_EXTENSIONS | {".pdf"}


def detect_file_type(filename: str) -> str:
    suffix = Path(filename).suffix.lower().lstrip(".")
    return suffix or "unknown"


def load_file_text(path: Path, filename: str) -> tuple[str, dict[str, Any]]:
    suffix = Path(filename).suffix.lower()
    if suffix not in SUPPORTED_EXTENSIONS:
        raise ValueError(f"Unsupported file type: {suffix or 'unknown'}")

    metadata: dict[str, Any] = {"original_filename": filename}

    if suffix in {".txt", ".md"}:
        return path.read_text(encoding="utf-8", errors="ignore"), metadata

    if suffix == ".json":
        raw = path.read_text(encoding="utf-8", errors="ignore")
        try:
            parsed = json.loads(raw)
            metadata["json_valid"] = True
            if isinstance(parsed, dict) and "nodes" in parsed:
                metadata["looks_like_n8n_workflow"] = True
            return json.dumps(parsed, ensure_ascii=False, indent=2), metadata
        except json.JSONDecodeError as exc:
            metadata["json_valid"] = False
            metadata["json_error"] = str(exc)
            return raw, metadata

    if suffix == ".pdf":
        reader = PdfReader(str(path))
        pages = []
        for index, page in enumerate(reader.pages):
            text = page.extract_text() or ""
            if text.strip():
                pages.append(f"[page {index + 1}]\n{text}")
        metadata["pages"] = len(reader.pages)
        return "\n\n".join(pages), metadata

    raise ValueError(f"Unsupported file type: {suffix or 'unknown'}")


def is_image(filename: str) -> bool:
    return Path(filename).suffix.lower() in {".png", ".jpg", ".jpeg", ".webp", ".gif", ".bmp"}
