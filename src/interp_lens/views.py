"""view registry. macro and meso are built in; vlm views are a hook for lookmap.

lookmap (the "where did it look" repo for idea 6) is not a dependency. if it is
importable, the server exposes /api/vlm/evidence and passes requests through to
an object returned by lookmap.ui_backend(). the expected contract is
VlmEvidenceBackend below. nothing here is implemented on the lookmap side yet.
"""

from __future__ import annotations

import importlib
from typing import Protocol


class VlmEvidenceBackend(Protocol):
    def evidence(self, image_path: str, question: str, answer: str | None = None) -> dict:
        """return {"grid": [[float]], "rows": int, "cols": int, "answer": str, "method": str}."""

    def ablate(self, image_path: str, question: str, cells: list[tuple[int, int]]) -> dict:
        """delete the given grid cells (image tokens) and return {"answer": str, "metric": float}."""


def load_vlm_backend() -> tuple[VlmEvidenceBackend | None, str]:
    try:
        mod = importlib.import_module("lookmap")
    except ImportError:
        return None, "lookmap is not installed (pip install -e ../lookmap to enable vlm views)"
    factory = getattr(mod, "ui_backend", None)
    if factory is None:
        return None, "lookmap is installed but has no ui_backend() yet"
    return factory(), "ok"


def list_views(vlm_status: str) -> list[dict]:
    return [
        {"name": "macro", "available": True, "about": "layers x heads grid plus mlps, zero-ablation effect on the metric"},
        {"name": "meso", "available": True, "about": "one head: attention pattern, ablate or scale, live metric"},
        {"name": "vlm-evidence", "available": vlm_status == "ok", "about": f"image-token evidence via lookmap: {vlm_status}"},
    ]
