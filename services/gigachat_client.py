from __future__ import annotations

import time
import uuid
from dataclasses import dataclass
from pathlib import Path
import mimetypes

import httpx


class GigaChatError(RuntimeError):
    pass


class GigaChatAuthError(GigaChatError):
    pass


class GigaChatRateLimitError(GigaChatError):
    pass


@dataclass
class _Token:
    value: str
    expires_at: float


class GigaChatClient:
    def __init__(
        self,
        auth_key: str,
        scope: str,
        auth_url: str,
        api_url: str,
        model: str,
        verify_ssl: bool,
    ) -> None:
        self.auth_key = auth_key
        self.scope = scope
        self.auth_url = auth_url
        self.api_url = api_url.rstrip("/")
        self.model = model
        self.verify_ssl = verify_ssl
        self._token: _Token | None = None

    async def _get_token(self) -> str:
        if self._token and self._token.expires_at > time.time() + 60:
            return self._token.value

        headers = {
            "Authorization": f"Basic {self.auth_key}",
            "RqUID": str(uuid.uuid4()),
            "Content-Type": "application/x-www-form-urlencoded",
        }
        data = {"scope": self.scope}
        async with httpx.AsyncClient(verify=self.verify_ssl, timeout=30, trust_env=False) as client:
            response = await client.post(self.auth_url, headers=headers, data=data)

        if response.status_code in {401, 403}:
            raise GigaChatAuthError("GigaChat authorization failed. Check GIGACHAT_AUTH_KEY and scope.")
        if response.status_code == 429:
            raise GigaChatRateLimitError("GigaChat authorization rate limit exceeded.")
        if response.is_error:
            raise GigaChatError(f"GigaChat authorization failed: {response.status_code} {response.text[:300]}")

        payload = response.json()
        access_token = payload.get("access_token")
        if not access_token:
            raise GigaChatAuthError(f"GigaChat did not return access_token: {payload}")

        expires_at_ms = payload.get("expires_at")
        expires_at = float(expires_at_ms) / 1000 if expires_at_ms else time.time() + 25 * 60
        self._token = _Token(value=access_token, expires_at=expires_at)
        return access_token

    async def answer(self, system_prompt: str, user_prompt: str, model: str | None = None) -> str:
        token = await self._get_token()
        headers = {"Authorization": f"Bearer {token}", "Content-Type": "application/json"}
        selected_model = model or self.model
        payload = {
            "model": selected_model,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            "temperature": 0.2,
        }

        async with httpx.AsyncClient(verify=self.verify_ssl, timeout=90, trust_env=False) as client:
            response = await client.post(f"{self.api_url}/chat/completions", headers=headers, json=payload)

        if response.status_code in {401, 403}:
            self._token = None
            raise GigaChatAuthError("GigaChat request is unauthorized. Token was reset; try again.")
        if response.status_code == 429:
            raise GigaChatRateLimitError("GigaChat rate limit exceeded. Try again later.")
        if response.is_error:
            raise GigaChatError(
                f"GigaChat request failed for model {selected_model}: {response.status_code} {response.text[:300]}"
            )

        data = response.json()
        choices = data.get("choices") or []
        if not choices:
            raise GigaChatError(f"GigaChat returned no choices: {data}")
        return choices[0]["message"]["content"].strip()

    async def upload_file(self, path: Path, purpose: str = "general") -> str:
        token = await self._get_token()
        headers = {"Authorization": f"Bearer {token}"}
        mime_type = mimetypes.guess_type(path.name)[0] or "application/octet-stream"
        try:
            with path.open("rb") as file_obj:
                files = {"file": (path.name, file_obj, mime_type)}
                data = {"purpose": purpose}
                async with httpx.AsyncClient(verify=self.verify_ssl, timeout=120, trust_env=False) as client:
                    response = await client.post(f"{self.api_url}/files", headers=headers, data=data, files=files)
        except OSError as exc:
            raise GigaChatError(f"Cannot read file for GigaChat upload: {path}") from exc

        if response.status_code in {401, 403}:
            self._token = None
            raise GigaChatAuthError("GigaChat file upload is unauthorized. Check credentials.")
        if response.status_code == 429:
            raise GigaChatRateLimitError("GigaChat file upload rate limit exceeded.")
        if response.is_error:
            raise GigaChatError(f"GigaChat file upload failed: {response.status_code} {response.text[:500]}")

        payload = response.json()
        file_id = payload.get("id")
        if not file_id:
            raise GigaChatError(f"GigaChat file upload returned no id: {payload}")
        return file_id

    async def analyze_image(self, path: Path, prompt: str, model: str) -> str:
        file_id = await self.upload_file(path, purpose="general")
        token = await self._get_token()
        headers = {"Authorization": f"Bearer {token}", "Content-Type": "application/json"}
        payload = {
            "model": model,
            "messages": [
                {
                    "role": "user",
                    "content": prompt,
                    "attachments": [file_id],
                }
            ],
            "temperature": 0.1,
            "stream": False,
        }

        async with httpx.AsyncClient(verify=self.verify_ssl, timeout=120, trust_env=False) as client:
            response = await client.post(f"{self.api_url}/chat/completions", headers=headers, json=payload)

        if response.status_code in {401, 403}:
            self._token = None
            raise GigaChatAuthError("GigaChat vision request is unauthorized. Check credentials.")
        if response.status_code == 429:
            raise GigaChatRateLimitError("GigaChat vision rate limit exceeded.")
        if response.is_error:
            raise GigaChatError(f"GigaChat vision request failed: {response.status_code} {response.text[:500]}")

        data = response.json()
        choices = data.get("choices") or []
        if not choices:
            raise GigaChatError(f"GigaChat vision returned no choices: {data}")
        return choices[0]["message"]["content"].strip()
