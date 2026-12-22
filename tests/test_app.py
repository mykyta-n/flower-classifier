"""Test uploads without requiring the trained model or dataset."""

from io import BytesIO

import pytest
import tensorflow as tf
from fastapi.testclient import TestClient
from PIL import Image

from app import CLASSES, app


class ExampleModel:
    """Check that the server passes one normalized RGB image."""

    input_shape = (None, 180, 180, 3)

    def __call__(self, x, training):
        assert not training and x.shape == (1, 180, 180, 3)
        tf.debugging.assert_near(x[0, 0, 0], [1.0, -1.0, -1.0])
        return tf.constant([[0.05, 0.05, 0.05, 0.8, 0.05]])


@pytest.fixture
def client(monkeypatch):
    monkeypatch.setattr(app.state, "labels", CLASSES, raising=False)
    monkeypatch.setattr(app.state, "model", ExampleModel(), raising=False)
    return TestClient(app)


def test_upload(client):
    image = BytesIO()
    Image.new("RGB", (12, 12), "red").save(image, format="PNG")
    response = client.post(
        "/predict", files={"file": ("test.png", image.getvalue(), "image/png")}
    )
    assert response.status_code == 200
    assert response.json()["prediction"] == "sunflowers"
    assert response.json()["confidence"] == pytest.approx(0.8)


def test_invalid_uploads(client):
    assert client.post("/predict").status_code == 422
    assert client.post("/predict", files={"file": b"invalid"}).status_code == 400
    assert client.post("/predict", files={"file": bytes(10485761)}).status_code == 413


def test_pages(client):
    assert client.get("/health").json() == {"status": "ready"}
    assert client.get("/samples/-1").status_code == 404
    assert client.get("/").status_code == 200
