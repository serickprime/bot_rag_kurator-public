from __future__ import annotations

from typing import Any
from uuid import UUID

from services.supabase_client import SupabaseRestClient


class DialogManager:
    def __init__(self, supabase: SupabaseRestClient, max_history_messages: int) -> None:
        self.supabase = supabase
        self.max_history_messages = max_history_messages

    def get_or_create_current(self, telegram_user_id: int, title: str = "Новый вопрос") -> dict[str, Any]:
        current = (
            self.supabase.table("conversations")
            .select("*")
            .eq("telegram_user_id", telegram_user_id)
            .eq("is_active", True)
            .order("updated_at", desc=True)
            .limit(1)
            .execute()
            .data
        )
        if current:
            return current[0]
        return self.create_dialog(telegram_user_id, title)

    def create_dialog(self, telegram_user_id: int, title: str = "Новый вопрос") -> dict[str, Any]:
        self.supabase.table("conversations").update({"is_active": False}).eq(
            "telegram_user_id", telegram_user_id
        ).execute()
        result = (
            self.supabase.table("conversations")
            .insert({"telegram_user_id": telegram_user_id, "title": title, "is_active": True})
            .execute()
        )
        return result.data[0]

    def set_current(self, telegram_user_id: int, dialog_id: str | UUID) -> dict[str, Any] | None:
        existing = (
            self.supabase.table("conversations")
            .select("*")
            .eq("telegram_user_id", telegram_user_id)
            .eq("dialog_id", str(dialog_id))
            .limit(1)
            .execute()
            .data
        )
        if not existing:
            return None
        self.supabase.table("conversations").update({"is_active": False}).eq(
            "telegram_user_id", telegram_user_id
        ).execute()
        result = (
            self.supabase.table("conversations")
            .update({"is_active": True})
            .eq("dialog_id", str(dialog_id))
            .execute()
        )
        return result.data[0] if result.data else existing[0]

    def list_dialogs(self, telegram_user_id: int, limit: int = 10) -> list[dict[str, Any]]:
        return (
            self.supabase.table("conversations")
            .select("dialog_id,title,summary,created_at,updated_at,is_active")
            .eq("telegram_user_id", telegram_user_id)
            .order("updated_at", desc=True)
            .limit(limit)
            .execute()
            .data
        )

    def add_message(
        self,
        dialog_id: str,
        telegram_user_id: int,
        role: str,
        content: str,
        attachments: list[dict[str, Any]] | None = None,
    ) -> None:
        self.supabase.table("messages").insert(
            {
                "dialog_id": dialog_id,
                "telegram_user_id": telegram_user_id,
                "role": role,
                "content": content,
                "attachments": attachments or [],
            }
        ).execute()

    def get_recent_messages(self, dialog_id: str) -> list[dict[str, Any]]:
        rows = (
            self.supabase.table("messages")
            .select("role,content,created_at,attachments")
            .eq("dialog_id", dialog_id)
            .order("created_at", desc=True)
            .limit(self.max_history_messages)
            .execute()
            .data
        )
        return list(reversed(rows))

    def get_messages(self, dialog_id: str, limit: int = 30) -> list[dict[str, Any]]:
        rows = (
            self.supabase.table("messages")
            .select("role,content,created_at,attachments")
            .eq("dialog_id", dialog_id)
            .order("created_at", desc=True)
            .limit(limit)
            .execute()
            .data
        )
        return list(reversed(rows))

    def update_summary(self, dialog_id: str, summary: str) -> None:
        self.supabase.table("conversations").update({"summary": summary}).eq("dialog_id", dialog_id).execute()

    def update_title_if_default(self, dialog_id: str, question: str) -> None:
        title = question.strip().replace("\n", " ")[:80] or "Новый вопрос"
        self.supabase.table("conversations").update({"title": title}).eq("dialog_id", dialog_id).eq(
            "title", "Новый вопрос"
        ).execute()
