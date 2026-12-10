from __future__ import annotations

import html
import re


COMMAND_RE = re.compile(
    r"^(?:python|pip|ollama|npm|npx|node|git|docker|docker compose|cd|dir|ls|copy|set|"
    r"Invoke-|Get-|Start-|Stop-|Remove-|New-|curl|ssh|supabase)\b",
    re.IGNORECASE,
)


def format_for_telegram(text: str) -> str:
    blocks = _split_fenced_code(text)
    rendered: list[str] = []
    for kind, value in blocks:
        if kind == "code":
            rendered.append(f"<pre><code>{html.escape(value.strip())}</code></pre>")
        else:
            rendered.append(_format_plain_text(value))
    return "\n".join(part for part in rendered if part.strip()).strip()


def _split_fenced_code(text: str) -> list[tuple[str, str]]:
    parts: list[tuple[str, str]] = []
    pos = 0
    for match in re.finditer(r"```(?:[a-zA-Z0-9_+-]+)?\n(.*?)```", text, flags=re.DOTALL):
        if match.start() > pos:
            parts.append(("text", text[pos : match.start()]))
        parts.append(("code", match.group(1)))
        pos = match.end()
    if pos < len(text):
        parts.append(("text", text[pos:]))
    return parts


def _format_plain_text(text: str) -> str:
    lines = []
    for raw_line in text.splitlines():
        line = _humanize_line(_clean_markdown_line(raw_line.rstrip()))
        if _looks_like_command(line):
            lines.append(f"<code>{html.escape(line)}</code>")
        else:
            lines.append(html.escape(line))
    return "\n".join(lines).strip()


def _clean_markdown_line(line: str) -> str:
    line = re.sub(r"^\s{0,3}#{1,6}\s+", "", line)
    line = re.sub(r"^\s*[-*+]\s+", "- ", line)
    line = re.sub(r"\*\*(.*?)\*\*", r"\1", line)
    line = re.sub(r"__(.*?)__", r"\1", line)
    line = re.sub(r"(?<!\*)\*(?!\*)(.*?)(?<!\*)\*(?!\*)", r"\1", line)
    line = re.sub(r"(?<![\w])_(?!_)(.*?)(?<!_)_(?![\w])", r"\1", line)
    line = re.sub(r"`([^`]+)`", r"\1", line)
    return line


def _humanize_line(line: str) -> str:
    line = line.replace("\u00a0", " ").replace("\u202f", " ")
    line = line.translate(str.maketrans({"\u2010": "-", "\u2011": "-", "\u2012": "-", "\u2212": "-"}))
    line = re.sub(r"\bпо\s*-\s*умолчанию\b", "по умолчанию", line, flags=re.IGNORECASE)
    line = re.sub(r"\bсразу\s*-\s*сразу\b", "сразу", line, flags=re.IGNORECASE)
    line = re.sub(r"\bочень\s*-\s*очень\b", "очень", line, flags=re.IGNORECASE)
    line = re.sub(r"\bбыстро\s*-\s*быстро\b", "быстро", line, flags=re.IGNORECASE)
    line = re.sub(r"[ \t]{2,}", " ", line)
    return line.strip()


def _looks_like_command(line: str) -> bool:
    stripped = line.strip()
    if not stripped:
        return False
    if stripped.startswith(("$ ", "> ")):
        return True
    return bool(COMMAND_RE.match(stripped))
