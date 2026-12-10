from __future__ import annotations

import json
from pathlib import Path
from threading import RLock
from typing import Any


class UserPreferenceStore:
    def __init__(self, path: Path) -> None:
        self.path = path
        self._lock = RLock()

    def get(self, user_id: int) -> dict[str, Any]:
        with self._lock:
            data = self._read_all()
            value = data.get(str(user_id))
            return dict(value) if isinstance(value, dict) else {}

    def set(self, user_id: int, preferences: dict[str, Any]) -> None:
        clean_preferences = self._clean_preferences(preferences)
        with self._lock:
            data = self._read_all()
            if clean_preferences:
                data[str(user_id)] = clean_preferences
            else:
                data.pop(str(user_id), None)
            self._write_all(data)

    def _read_all(self) -> dict[str, Any]:
        if not self.path.exists():
            return {}
        try:
            data = json.loads(self.path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            return {}
        return data if isinstance(data, dict) else {}

    def _write_all(self, data: dict[str, Any]) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        tmp_path = self.path.with_suffix(self.path.suffix + ".tmp")
        tmp_path.write_text(
            json.dumps(data, ensure_ascii=False, indent=2, sort_keys=True),
            encoding="utf-8",
        )
        tmp_path.replace(self.path)

    def _clean_preferences(self, preferences: dict[str, Any]) -> dict[str, Any]:
        clean: dict[str, Any] = {}
        for key, value in preferences.items():
            if not isinstance(key, str):
                continue
            if isinstance(value, str):
                clean[key] = value[:300]
            elif isinstance(value, bool):
                clean[key] = value
            elif value is None:
                continue
        return clean
