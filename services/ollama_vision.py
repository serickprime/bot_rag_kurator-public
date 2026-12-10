from __future__ import annotations

import base64
from pathlib import Path

import httpx


class OllamaVisionError(RuntimeError):
    pass


class OllamaVision:
    def __init__(self, base_url: str, model: str) -> None:
        self.base_url = base_url.rstrip("/")
        self.model = model

    async def analyze_image(self, path: Path, hint: str = "") -> str:
        image_b64 = base64.b64encode(path.read_bytes()).decode("ascii")
        prompt = "What is in this image?"
        if hint and hint.isascii():
            prompt += f"\nQuestion: {hint}"

        payload = {
            "model": self.model,
            "prompt": prompt,
            "images": [image_b64],
            "stream": False,
        }
        try:
            async with httpx.AsyncClient(timeout=120, trust_env=False) as client:
                response = await client.post(f"{self.base_url}/api/generate", json=payload)
                response.raise_for_status()
        except httpx.HTTPStatusError as exc:
            detail = exc.response.text[:500] if exc.response is not None else str(exc)
            raise OllamaVisionError(f"Ollama vision request failed: {detail}") from exc
        except httpx.HTTPError as exc:
            raise OllamaVisionError(f"Ollama vision request failed: {exc}") from exc

        data = response.json()
        text = (data.get("response") or "").strip()
        if not text:
            raise OllamaVisionError(f"Ollama vision returned empty response: {data}")
        return text
