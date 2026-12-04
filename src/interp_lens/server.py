"""fastapi server: json api plus the single-page ui in static/.

run with: python -m interp_lens.server --models gpt2,interpbench-ioi
"""

from __future__ import annotations

import argparse
from pathlib import Path

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field

from .engine import EXAMPLES, Engine
from .log import InterventionLog
from .views import list_views, load_vlm_backend

STATIC = Path(__file__).parent / "static"


class Intervention(BaseModel):
    kind: str = Field(pattern="^(head|mlp)$")
    layer: int
    head: int | None = None
    scale: float = 0.0


class Query(BaseModel):
    model: str
    prompt: str
    answer: str
    foil: str | None = None
    interventions: list[Intervention] = []
    session: str = "anon"


class HeadQuery(Query):
    layer: int
    head: int
    scale: float = 0.0


class VlmQuery(BaseModel):
    image_path: str
    question: str
    answer: str | None = None


def create_app(engines: dict[str, Engine], log_path: str | Path | None = None) -> FastAPI:
    # local tool: no telemetry. this also avoids a crash in fastapi 0.165's
    # otel logs hook with opentelemetry-api 1.46 (get_logger signature change).
    app = FastAPI(title="interp-lens", telemetry={"tracing": False, "metrics": False, "logs": False})
    log = InterventionLog(log_path)
    vlm, vlm_status = load_vlm_backend()

    def get(name: str) -> Engine:
        if name not in engines:
            raise HTTPException(404, f"unknown model {name}; have {sorted(engines)}")
        return engines[name]

    def ivs(q: Query) -> list[dict]:
        return [iv.model_dump() for iv in q.interventions]

    def guard(fn):
        try:
            return fn()
        except ValueError as e:
            raise HTTPException(400, str(e)) from e

    @app.get("/")
    def index():
        return FileResponse(STATIC / "index.html")

    @app.get("/api/info")
    def info():
        return {
            "models": {
                n: {"cfg": e.cfg.to_dict(), "ground_truth_nodes": e.l.ground_truth.get("nodes", []),
                    "fixed_len": e.l.fixed_len}
                for n, e in engines.items()
            },
            "examples": EXAMPLES,
            "views": list_views(vlm_status),
        }

    @app.post("/api/run")
    def run(q: Query):
        r = guard(lambda: get(q.model).run(q.prompt, q.answer, q.foil, ivs(q)))
        log.write(q.session, "run", q.model_dump(), {"metric": r["metric"]})
        return r

    @app.post("/api/macro")
    def macro(q: Query):
        r = guard(lambda: get(q.model).macro(q.prompt, q.answer, q.foil, ivs(q)))
        log.write(q.session, "macro", q.model_dump(), {"base": r["base"]})
        return r

    @app.post("/api/head")
    def head(q: HeadQuery):
        e = get(q.model)
        if not (0 <= q.layer < e.cfg.n_layers and 0 <= q.head < e.cfg.n_heads):
            raise HTTPException(400, "layer or head out of range")
        r = guard(lambda: e.head(q.prompt, q.layer, q.head, q.scale, q.answer, q.foil, ivs(q)))
        log.write(q.session, "head", q.model_dump(), {"before": r["before"]["metric"], "after": r["after"]["metric"]})
        return r

    @app.post("/api/vlm/evidence")
    def vlm_evidence(q: VlmQuery):
        if vlm is None:
            raise HTTPException(501, vlm_status)
        return vlm.evidence(q.image_path, q.question, q.answer)

    return app


def build_engines(names: list[str]) -> dict[str, Engine]:
    from .loaders import load_gpt2, load_interpbench

    out = {}
    for n in names:
        if n == "gpt2":
            out["gpt2-small"] = Engine(load_gpt2())
        elif n.startswith("interpbench-"):
            loaded = load_interpbench(n.removeprefix("interpbench-"))
            out[loaded.name] = Engine(loaded)
        else:
            raise SystemExit(f"unknown model {n}")
    return out


def main() -> None:
    import uvicorn

    ap = argparse.ArgumentParser()
    ap.add_argument("--models", default="gpt2,interpbench-ioi")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8765)
    ap.add_argument("--log", default="logs/interventions.jsonl")
    a = ap.parse_args()
    app = create_app(build_engines(a.models.split(",")), a.log)
    uvicorn.run(app, host=a.host, port=a.port)


if __name__ == "__main__":
    main()
