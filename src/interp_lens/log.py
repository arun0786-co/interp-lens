"""append-only jsonl log of every query a user makes.

the study needs a record of each intervention (what, when, which session). same
idea as the append-only run ledger in durable-faults, but no code is shared.
"""

from __future__ import annotations

import json
import threading
import time
from pathlib import Path


class InterventionLog:
    def __init__(self, path: str | Path | None):
        self.path = Path(path) if path else None
        self._lock = threading.Lock()
        if self.path:
            self.path.parent.mkdir(parents=True, exist_ok=True)

    def write(self, session: str, kind: str, request: dict, result: dict | None = None) -> None:
        if not self.path:
            return
        row = {"t": time.time(), "session": session, "kind": kind, "request": request}
        if result is not None:
            row["result"] = result
        with self._lock, self.path.open("a") as f:
            f.write(json.dumps(row) + "\n")

    def read(self) -> list[dict]:
        if not self.path or not self.path.exists():
            return []
        return [json.loads(line) for line in self.path.read_text().splitlines() if line.strip()]
