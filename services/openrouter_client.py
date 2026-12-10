from __future__ import annotations

import base64
import mimetypes
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import httpx


class OpenRouterError(RuntimeError):
    pass


class OpenRouterAuthError(OpenRouterError):
    pass


class OpenRouterRateLimitError(OpenRouterError):
    pass


@dataclass(frozen=True)
class OpenRouterModel:
    id: str
    name: str
    context_length: int
    input_modalities: list[str]
    output_modalities: list[str]


class OpenRouterClient:
    def __init__(
        self,
        api_key: str,
        base_url: str,
        site_url: str = "",
        app_name: str = "AI kurator",
    ) -> None:
        self.api_key = api_key.strip()
        self.base_url = base_url.rstrip("/")
        self.site_url = site_url.strip()
        self.app_name = app_name.strip() or "AI kurator"

    def _headers(self, require_auth: bool = False) -> dict[str, str]:
        if require_auth and not self.api_key:
            raise OpenRouterAuthError("OPENROUTER_API_KEY is empty. Add it to .env and restart the bot.")

        headers = {"Content-Type": "application/json"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"
        if self.site_url:
            headers["HTTP-Referer"] = self.site_url
        if self.app_name:
            headers["X-Title"] = self.app_name
        return headers

    async def list_models(self, output_modalities: str = "text") -> list[OpenRouterModel]:
        params = {"output_modalities": output_modalities, "sort": "pricing-low-to-high"}
        async with httpx.AsyncClient(timeout=30, trust_env=False) as client:
            response = await client.get(f"{self.base_url}/models", params=params, headers=self._headers())

        if response.is_error:
            raise OpenRouterError(f"OpenRouter models request failed: {response.status_code} {response.text[:300]}")

        models = []
        for item in (response.json().get("data") or []):
            pricing = item.get("pricing") or {}
            if not self._is_free(pricing):
                continue
            architecture = item.get("architecture") or {}
            input_modalities = list(architecture.get("input_modalities") or [])
            output_modalities_list = list(architecture.get("output_modalities") or [])
            if output_modalities == "text" and not self._is_text_chat_model(input_modalities, output_modalities_list):
                continue
            model_id = item.get("id") or ""
            model_name = item.get("name") or model_id
            if output_modalities == "text" and not self._is_suitable_assistant_model(model_id, model_name):
                continue
            models.append(
                OpenRouterModel(
                    id=model_id,
                    name=model_name,
                    context_length=int(item.get("context_length") or 0),
                    input_modalities=input_modalities,
                    output_modalities=output_modalities_list,
                )
            )
        return sorted([model for model in models if model.id], key=self._model_sort_key)

    async def answer(self, system_prompt: str, user_prompt: str, model: str) -> str:
        payload = {
            "model": model,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            "temperature": 0.2,
        }

        async with httpx.AsyncClient(timeout=120, trust_env=False) as client:
            response = await client.post(
                f"{self.base_url}/chat/completions",
                headers=self._headers(require_auth=True),
                json=payload,
            )

        if response.status_code in {401, 403}:
            raise OpenRouterAuthError("OpenRouter authorization failed. Check OPENROUTER_API_KEY.")
        if response.status_code == 429:
            raise OpenRouterRateLimitError("OpenRouter rate limit exceeded.")
        if response.is_error:
            raise OpenRouterError(f"OpenRouter request failed for model {model}: {response.status_code} {response.text[:500]}")

        data: dict[str, Any] = response.json()
        choices = data.get("choices") or []
        if not choices:
            raise OpenRouterError(f"OpenRouter returned no choices: {data}")
        answer = (choices[0].get("message") or {}).get("content", "").strip()
        if self.looks_like_bad_output(answer):
            raise OpenRouterError(f"OpenRouter model {model} returned a service response instead of an answer.")
        return answer

    async def analyze_image(self, path: Path, prompt: str, model: str) -> str:
        mime_type = mimetypes.guess_type(path.name)[0] or "image/jpeg"
        try:
            image_data = base64.b64encode(path.read_bytes()).decode("ascii")
        except OSError as exc:
            raise OpenRouterError(f"Cannot read image for OpenRouter: {path}") from exc

        payload = {
            "model": model,
            "messages": [
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": prompt},
                        {
                            "type": "image_url",
                            "image_url": {"url": f"data:{mime_type};base64,{image_data}"},
                        },
                    ],
                }
            ],
            "temperature": 0.1,
        }

        async with httpx.AsyncClient(timeout=120, trust_env=False) as client:
            response = await client.post(
                f"{self.base_url}/chat/completions",
                headers=self._headers(require_auth=True),
                json=payload,
            )

        if response.status_code in {401, 403}:
            raise OpenRouterAuthError("OpenRouter authorization failed. Check OPENROUTER_API_KEY.")
        if response.status_code == 429:
            raise OpenRouterRateLimitError("OpenRouter rate limit exceeded.")
        if response.is_error:
            raise OpenRouterError(f"OpenRouter vision request failed for model {model}: {response.status_code} {response.text[:500]}")

        data: dict[str, Any] = response.json()
        choices = data.get("choices") or []
        if not choices:
            raise OpenRouterError(f"OpenRouter vision returned no choices: {data}")
        answer = (choices[0].get("message") or {}).get("content", "").strip()
        if self.looks_like_bad_output(answer):
            raise OpenRouterError(f"OpenRouter vision model {model} returned a service response instead of image analysis.")
        return answer

    def looks_like_bad_output(self, answer: str) -> bool:
        normalized = " ".join(answer.strip().lower().split())
        if not normalized:
            return True
        bad_prefixes = (
            "user safety:",
            "safety:",
            "content safety:",
            "safe",
            "unsafe",
        )
        if any(normalized.startswith(prefix) for prefix in bad_prefixes) and len(normalized) < 300:
            return True
        if normalized in {"user safety: safe", "safe", "unsafe"}:
            return True
        return False

    def _is_free(self, pricing: dict[str, Any]) -> bool:
        keys = ("prompt", "completion", "request", "image", "web_search", "internal_reasoning")
        for key in keys:
            try:
                if float(pricing.get(key) or 0) != 0:
                    return False
            except (TypeError, ValueError):
                return False
        return True

    def _is_text_chat_model(self, input_modalities: list[str], output_modalities: list[str]) -> bool:
        if "text" not in input_modalities:
            return False
        if output_modalities != ["text"]:
            return False
        return True

    def _is_suitable_assistant_model(self, model_id: str, model_name: str) -> bool:
        text = f"{model_id} {model_name}".lower()
        blocked = {
            "safety",
            "guard",
            "moderation",
            "content-safety",
            "embed",
            "embedding",
            "lyria",
            "clip-preview",
        }
        return not any(word in text for word in blocked)

    def _model_sort_key(self, model: OpenRouterModel) -> tuple[int, int, str]:
        model_id = model.id.lower()
        preferred_order = (
            "qwen/",
            "openai/",
            "google/",
            "liquid/",
            "poolside/",
            "nvidia/",
            "mistralai/",
            "meta-llama/",
            "openrouter/",
        )
        for index, prefix in enumerate(preferred_order):
            if model_id.startswith(prefix):
                return (index, -model.context_length, model.id)
        return (len(preferred_order), -model.context_length, model.id)

    def is_free_vision_model(self, model: OpenRouterModel) -> bool:
        return "text" in model.input_modalities and "image" in model.input_modalities and model.output_modalities == ["text"]
