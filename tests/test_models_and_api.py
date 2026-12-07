import pytest
from fastapi.testclient import TestClient


@pytest.fixture(scope="module")
def trained(tmp_env):
    """Train both models once (small data, few epochs) into the temp artifacts dir."""
    from supportiq.dl import train as dl
    from supportiq.ml import train as ml

    ml.MODEL_PATH = ml.config.ARTIFACTS_DIR / "classical_model.joblib"
    ml.METRICS_PATH = ml.config.ARTIFACTS_DIR / "classical_metrics.json"
    dl.MODEL_PATH = dl.config.ARTIFACTS_DIR / "textcnn.pt"
    dl.METRICS_PATH = dl.config.ARTIFACTS_DIR / "textcnn_metrics.json"
    m1 = ml.run()
    m2 = dl.run(epochs=6)
    return m1, m2


def test_classical_beats_baseline(trained):
    assert trained[0]["test_accuracy"] > 0.85  # chance level is ~0.17


def test_deep_beats_baseline(trained):
    assert trained[1]["test_accuracy"] > 0.85


@pytest.fixture(scope="module")
def client(trained):
    from supportiq.api.main import app

    with TestClient(app) as c:
        yield c


def test_health(client):
    body = client.get("/health").json()
    assert body["status"] == "ok" and {"classical", "deep", "rag"} <= set(body["models_loaded"])


@pytest.mark.parametrize("model", ["classical", "deep"])
def test_classify(client, model):
    r = client.post("/classify", json={"text": "I was charged twice on my credit card", "model": model})
    assert r.status_code == 200
    body = r.json()
    assert body["category"] == "billing"
    assert abs(sum(body["probabilities"].values()) - 1) < 0.01


def test_classify_validation(client):
    assert client.post("/classify", json={"text": "x"}).status_code == 422
    assert client.post("/classify", json={"text": "hello there", "model": "nope"}).status_code == 422


def test_chat_and_analytics(client):
    r = client.post("/chat", json={"question": "How long does express shipping take?"})
    assert r.status_code == 200 and r.json()["grounded"]
    stats = client.get("/analytics").json()
    assert any(row["endpoint"] == "/chat" for row in stats["usage"])
