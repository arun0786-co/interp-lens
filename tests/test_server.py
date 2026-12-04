import json

import pytest
from fastapi.testclient import TestClient

from interp_lens.server import create_app

Q = {"model": "tiny", "prompt": "when mary and john went to the store , john gave a drink to",
     "answer": "mary", "foil": "john", "session": "p01"}


@pytest.fixture()
def client(tiny_engine, tmp_path):
    log = tmp_path / "log.jsonl"
    return TestClient(create_app({"tiny": tiny_engine}, log)), log


def test_index_and_info(client):
    c, _ = client
    assert c.get("/").status_code == 200
    assert "interp-lens" in c.get("/").text
    info = c.get("/api/info").json()
    assert info["models"]["tiny"]["cfg"]["n_heads"] == 3
    names = {v["name"]: v["available"] for v in info["views"]}
    assert names["macro"] and names["meso"]
    assert "vlm-evidence" in names


def test_run_macro_head(client, tiny_engine):
    c, _ = client
    r = c.post("/api/run", json=Q).json()
    assert r["metric"] == pytest.approx(tiny_engine.run(Q["prompt"], "mary", "john")["metric"], abs=1e-5)
    m = c.post("/api/macro", json=Q).json()
    assert len(m["heads"]) == 2 and len(m["heads"][0]) == 3 and len(m["mlps"]) == 2
    h = c.post("/api/head", json={**Q, "layer": 1, "head": 0, "scale": 0}).json()
    assert m["heads"][1][0] == pytest.approx(h["after"]["metric"] - h["before"]["metric"], abs=1e-4)


def test_pinned_interventions_change_run(client):
    c, _ = client
    clean = c.post("/api/run", json=Q).json()["metric"]
    pinned = c.post("/api/run", json={**Q, "interventions": [{"kind": "mlp", "layer": 0, "scale": 0}]}).json()["metric"]
    assert clean != pytest.approx(pinned, abs=1e-6)


def test_errors(client):
    c, _ = client
    assert c.post("/api/run", json={**Q, "model": "nope"}).status_code == 404
    assert c.post("/api/head", json={**Q, "layer": 5, "head": 0}).status_code == 400
    assert c.post("/api/run", json={**Q, "interventions": [{"kind": "head", "layer": 0, "head": 9, "scale": 0}]}).status_code == 400
    assert c.post("/api/run", json={**Q, "interventions": [{"kind": "neuron", "layer": 0}]}).status_code == 422
    assert c.post("/api/vlm/evidence", json={"image_path": "x.png", "question": "q"}).status_code == 501


def test_log_records_each_query(client):
    c, log = client
    c.post("/api/run", json=Q)
    c.post("/api/head", json={**Q, "layer": 0, "head": 1, "scale": 0.5})
    rows = [json.loads(l) for l in log.read_text().splitlines()]
    assert [r["kind"] for r in rows] == ["run", "head"]
    assert rows[1]["session"] == "p01" and rows[1]["request"]["scale"] == 0.5
