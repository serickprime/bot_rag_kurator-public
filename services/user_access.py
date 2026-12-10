from __future__ import annotations

from datetime import datetime, timezone
from typing import Any

from services.supabase_client import SupabaseRestClient, SupabaseRestError


class UserAccessService:
    def __init__(self, supabase: SupabaseRestClient, owner_ids: set[int], fallback_admin_ids: set[int]) -> None:
        self.supabase = supabase
        self.owner_ids = set(owner_ids or set())
        self.fallback_admin_ids = set(fallback_admin_ids or set())

    def _open_access(self) -> bool:
        return not self.owner_ids and not self.fallback_admin_ids

    def is_owner(self, telegram_user_id: int | None) -> bool:
        return bool(telegram_user_id and telegram_user_id in self.owner_ids)

    def is_allowed(self, telegram_user_id: int | None) -> bool:
        if not telegram_user_id:
            return False
        if self.is_owner(telegram_user_id):
            return True
        try:
            user = self.get_user(telegram_user_id)
        except SupabaseRestError:
            return self._open_access() or telegram_user_id in self.fallback_admin_ids
        if user:
            return bool(user.get("is_active")) and str(user.get("role") or "user") in {"owner", "admin", "user"}
        return self._open_access() or telegram_user_id in self.fallback_admin_ids

    def role_for(self, telegram_user_id: int | None) -> str:
        if self.is_owner(telegram_user_id):
            return "owner"
        if not telegram_user_id:
            return "none"
        try:
            user = self.get_user(telegram_user_id)
        except SupabaseRestError:
            return "admin" if telegram_user_id in self.fallback_admin_ids else "none"
        if user and user.get("is_active"):
            return str(user.get("role") or "user")
        if self._open_access():
            return "admin"
        return "admin" if telegram_user_id in self.fallback_admin_ids else "none"

    def get_user(self, telegram_user_id: int) -> dict[str, Any] | None:
        rows = (
            self.supabase.table("bot_users")
            .select("id,telegram_user_id,role,is_active,added_by,created_at,updated_at,metadata")
            .eq("telegram_user_id", telegram_user_id)
            .limit(1)
            .execute()
            .data
            or []
        )
        return rows[0] if rows else None

    def list_users(self, limit: int = 100) -> list[dict[str, Any]]:
        return (
            self.supabase.table("bot_users")
            .select("id,telegram_user_id,role,is_active,added_by,created_at,updated_at,metadata")
            .order("created_at", desc=False)
            .limit(limit)
            .execute()
            .data
            or []
        )

    def ensure_owner_rows(self) -> None:
        for owner_id in self.owner_ids:
            self.add_user(owner_id, role="owner", added_by=owner_id)

    def add_user(self, telegram_user_id: int, role: str = "user", added_by: int | None = None) -> dict[str, Any]:
        role = role if role in {"owner", "admin", "user"} else "user"
        existing = self.get_user(telegram_user_id)
        payload = {
            "role": role,
            "is_active": True,
            "added_by": added_by,
            "updated_at": datetime.now(timezone.utc).isoformat(),
        }
        if existing:
            rows = (
                self.supabase.table("bot_users")
                .update(payload)
                .eq("telegram_user_id", telegram_user_id)
                .execute()
                .data
                or []
            )
            return rows[0] if rows else {**existing, **payload}
        rows = (
            self.supabase.table("bot_users")
            .insert(
                {
                    "telegram_user_id": telegram_user_id,
                    "role": role,
                    "is_active": True,
                    "added_by": added_by,
                    "metadata": {},
                }
            )
            .execute()
            .data
            or []
        )
        return rows[0]

    def deactivate_user(self, telegram_user_id: int) -> dict[str, Any] | None:
        rows = (
            self.supabase.table("bot_users")
            .update({"is_active": False, "updated_at": datetime.now(timezone.utc).isoformat()})
            .eq("telegram_user_id", telegram_user_id)
            .execute()
            .data
            or []
        )
        return rows[0] if rows else None
