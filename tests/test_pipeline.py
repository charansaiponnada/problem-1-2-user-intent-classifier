import joblib
import pytest
from fastapi.testclient import TestClient

import intent_router.serve as serve
from intent_router.evaluate import load_data, run
from intent_router.model import QueryClassifier
from intent_router.router import INDEXES, Router


@pytest.fixture(scope="module")
def router(tmp_path_factory):
    texts, labels, _, _ = load_data()
    path = tmp_path_factory.mktemp("art") / "model.joblib"
    joblib.dump(QueryClassifier().fit(texts, labels), path)
    return Router(path)


def test_routes_clear_queries(router):
    plans = router.route(["Summarize this video",
                          "Find the moment when the goalkeeper scores",
                          "What is written on the sign at 2:15?"])
    assert [p["type"] for p in plans] == ["video", "clip", "frame"]
    for p in plans:
        assert p["search"][0] == INDEXES[p["type"]] and 1 <= len(p["search"]) <= 2
        assert 0 < p["confidence"] <= 1


def test_missing_model_gives_clear_error(tmp_path):
    with pytest.raises(FileNotFoundError, match="train"):
        Router(tmp_path / "nope.joblib")


def test_http_api(router):
    serve._router = router
    client = TestClient(serve.app)
    assert client.get("/health").json() == {"status": "ok"}
    r = client.post("/route", json={"queries": ["what colour is the car"]})
    assert r.status_code == 200 and r.json()[0]["type"] in INDEXES
    assert client.post("/route", json={"queries": []}).status_code == 422


def test_full_run_writes_results_and_model(tmp_path):
    run(results_path=tmp_path / "results.md", model_path=tmp_path / "model.joblib", with_encoder=False)
    md = (tmp_path / "results.md").read_text(encoding="utf-8")
    assert "Keyword rules" in md and "Pass criteria" in md
    assert Router(tmp_path / "model.joblib").route(["what is this video about"])[0]["type"] == "video"
