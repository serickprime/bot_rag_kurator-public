from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
from typing import Any
from urllib.parse import quote

import httpx

from config import get_settings


@dataclass
class RestResult:
    data: Any


class SupabaseRestError(RuntimeError):
    pass


class SupabaseRestClient:
    def __init__(self, url: str, key: str) -> None:
        self.url = url.rstrip("/")
        self.headers = {
            "apikey": key,
            "Authorization": f"Bearer {key}",
            "Content-Type": "application/json",
        }

    def table(self, name: str) -> "TableQuery":
        return TableQuery(self, name)

    def rpc(self, name: str, params: dict[str, Any]) -> "RpcQuery":
        return RpcQuery(self, name, params)

    def request(self, method: str, path: str, **kwargs: Any) -> Any:
        headers = {**self.headers, **kwargs.pop("headers", {})}
        with httpx.Client(timeout=60, trust_env=False) as client:
            response = client.request(method, f"{self.url}{path}", headers=headers, **kwargs)
        if response.is_error:
            raise SupabaseRestError(f"Supabase REST error {response.status_code}: {response.text[:500]}")
        if not response.text:
            return None
        return response.json()


class TableQuery:
    def __init__(self, client: SupabaseRestClient, table: str) -> None:
        self.client = client
        self.table = table
        self._filters: list[tuple[str, str, Any]] = []
        self._select = "*"
        self._order: str | None = None
        self._limit: int | None = None
        self._operation = "select"
        self._payload: Any = None

    def select(self, columns: str) -> "TableQuery":
        self._operation = "select"
        self._select = columns
        return self

    def insert(self, payload: Any) -> "TableQuery":
        self._operation = "insert"
        self._payload = payload
        return self

    def update(self, payload: dict[str, Any]) -> "TableQuery":
        self._operation = "update"
        self._payload = payload
        return self

    def eq(self, column: str, value: Any) -> "TableQuery":
        self._filters.append((column, "eq", value))
        return self

    def order(self, column: str, desc: bool = False) -> "TableQuery":
        self._order = f"{column}.{'desc' if desc else 'asc'}"
        return self

    def limit(self, count: int) -> "TableQuery":
        self._limit = count
        return self

    def execute(self) -> RestResult:
        query = self._query_string()
        path = f"/rest/v1/{quote(self.table)}{query}"
        if self._operation == "insert":
            data = self.client.request(
                "POST",
                path,
                json=self._payload,
                headers={"Prefer": "return=representation"},
            )
        elif self._operation == "update":
            data = self.client.request(
                "PATCH",
                path,
                json=self._payload,
                headers={"Prefer": "return=representation"},
            )
        else:
            data = self.client.request("GET", path)
        return RestResult(data=data)

    def _query_string(self) -> str:
        params = [f"select={quote(self._select, safe='*,()')}"]
        for column, operator, value in self._filters:
            if isinstance(value, bool):
                value_text = "true" if value else "false"
            else:
                value_text = str(value)
            params.append(f"{quote(column)}={operator}.{quote(value_text)}")
        if self._order:
            params.append(f"order={quote(self._order)}")
        if self._limit is not None:
            params.append(f"limit={self._limit}")
        return "?" + "&".join(params)


class RpcQuery:
    def __init__(self, client: SupabaseRestClient, name: str, params: dict[str, Any]) -> None:
        self.client = client
        self.name = name
        self.params = params

    def execute(self) -> RestResult:
        data = self.client.request("POST", f"/rest/v1/rpc/{quote(self.name)}", json=self.params)
        return RestResult(data=data)


@lru_cache(maxsize=1)
def get_supabase() -> SupabaseRestClient:
    settings = get_settings()
    return SupabaseRestClient(settings.supabase_url, settings.supabase_service_role_key)
