from __future__ import annotations

import httpx


class OllamaEmbeddingError(RuntimeError):
    pass


class OllamaEmbeddings:
    def __init__(self, base_url: str, model: str) -> None:
        self.base_url = base_url.rstrip("/")
        self.model = model
        self._cache: dict[str, list[float]] = {}
        self._cache_order: list[str] = []
        self._cache_max_size = 1024

    async def embed(self, text: str) -> list[float]:
        text = self._fit_text(text, 1800)
        cache_key = f"{self.model}:{text}"
        cached = self._cache.get(cache_key)
        if cached is not None:
            return list(cached)
        payload = {"model": self.model, "prompt": text}
        try:
            async with httpx.AsyncClient(timeout=60, trust_env=False) as client:
                response = await client.post(f"{self.base_url}/api/embeddings", json=payload)
                response.raise_for_status()
        except httpx.HTTPStatusError as exc:
            details = exc.response.text[:500] if exc.response is not None else str(exc)
            if "input length exceeds the context length" in details.lower() and len(text) > 600:
                return await self.embed(self._fit_text(text, 600))
            raise OllamaEmbeddingError(
                f"Ollama embedding request failed: HTTP {exc.response.status_code} {details}"
            ) from exc
        except httpx.HTTPError as exc:
            raise OllamaEmbeddingError(f"Ollama embedding request failed: {exc}") from exc

        data = response.json()
        embedding = data.get("embedding")
        if not isinstance(embedding, list):
            raise OllamaEmbeddingError(f"Ollama returned unexpected response: {data}")
        result = [float(value) for value in embedding]
        self._remember(cache_key, result)
        return list(result)

    async def embed_many(self, texts: list[str]) -> list[list[float]]:
        embeddings: list[list[float]] = []
        for text in texts:
            embeddings.append(await self.embed(text))
        return embeddings

    def _fit_text(self, text: str, max_chars: int) -> str:
        text = " ".join(text.strip().split())
        if len(text) <= max_chars:
            return text
        head = int(max_chars * 0.7)
        tail = max_chars - head - 7
        return f"{text[:head]} ... {text[-tail:]}"

    def _remember(self, key: str, embedding: list[float]) -> None:
        if key in self._cache:
            return
        self._cache[key] = list(embedding)
        self._cache_order.append(key)
        while len(self._cache_order) > self._cache_max_size:
            old_key = self._cache_order.pop(0)
            self._cache.pop(old_key, None)
