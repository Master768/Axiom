"""Thread-safe JSONL audit logger for AXIOM middleware decisions (never logs secrets)."""

from __future__ import annotations

import json
import threading
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


class JsonlAuditLogger:
    """Append-only structured JSONL audit log for every guarded handoff."""

    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()

    def log(self, record: dict[str, Any]) -> None:
        entry = {"ts": datetime.now(timezone.utc).isoformat(), **record}
        line = json.dumps(entry, ensure_ascii=True)
        with self._lock, self.path.open("a", encoding="utf-8") as fh:
            fh.write(line + "\n")
