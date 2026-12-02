import numpy as np
import pytest
from fastapi.testclient import TestClient


@pytest.fixture
def client(tmp_path, monkeypatch):
    monkeypatch.setenv("MVDB_DATA", str(tmp_path / "data"))
    from minivectordb.server import app

    with TestClient(app) as c:
        yield c


def test_end_to_end(client):
    r = client.post("/collections", json={"name": "docs", "dim": 4, "metric": "cosine"})
    assert r.status_code == 201
    assert client.post("/collections", json={"name": "docs", "dim": 4}).status_code == 409

    items = [{"id": i, "vector": np.eye(4)[i % 4].tolist(), "metadata": {"group": i % 2}}
             for i in range(20)]
    assert client.post("/collections/docs/upsert", json={"items": items}).json() == {"upserted": 20}

    r = client.post("/collections/docs/search", json={"vector": [1, 0, 0, 0], "k": 3})
    hits = r.json()["results"]
    assert len(hits) == 3 and all(h["id"] % 4 == 0 for h in hits)
    assert hits[0]["distance"] == pytest.approx(0, abs=1e-6)

    r = client.post("/collections/docs/search",
                    json={"vector": [0, 1, 0, 0], "k": 5, "filter": {"group": 0}})
    assert all(h["metadata"]["group"] == 0 for h in r.json()["results"])

    assert client.post("/collections/docs/delete", json={"ids": [0, 4, 999]}).json() == {"deleted": 2}
    assert client.get("/collections/docs/items/0").status_code == 404
    assert client.get("/collections/docs/items/8").json()["metadata"] == {"group": 0}

    assert client.post("/collections/docs/snapshot").json() == {"snapshot": 1}
    assert client.post("/collections/docs/compact").json()["slots_after"] == 18
    stats = client.get("/collections/docs").json()
    assert stats["count"] == 18 and stats["metric"] == "cosine"
    assert client.get("/collections").json() == {"docs": {"dim": 4, "count": 18}}
    assert client.delete("/collections/docs").status_code == 200
    assert client.get("/collections/docs").status_code == 404


def test_validation_errors(client):
    client.post("/collections", json={"name": "c", "dim": 3})
    bad_dim = {"items": [{"id": 1, "vector": [1, 2]}]}
    assert client.post("/collections/c/upsert", json=bad_dim).status_code == 422
    assert client.post("/collections/c/search", json={"vector": [1, 2]}).status_code == 422
    assert client.post("/collections/c/search",
                       json={"vector": [1, 2, 3], "filter": {"x": {"$gt": 1}}}).status_code == 422
    assert client.post("/collections", json={"name": "bad name!", "dim": 3}).status_code == 422
    assert client.post("/collections/nope/search", json={"vector": [1]}).status_code == 404
