import json

from fastapi.testclient import TestClient

from transformation_service.main import create_app


class StubModel:
    def __init__(self, response):
        self.response = response
        self.calls = []
        self.closed = False

    async def generate(self, prompt, payload, *, json_output):
        self.calls.append((prompt, payload, json_output))
        return self.response

    async def close(self):
        self.closed = True


def test_transform_contract_preserves_markers_and_sends_no_metadata():
    model = StubModel(json.dumps({"text": "Contact <EMAIL_1>."}))
    with TestClient(create_app(model)) as client:
        response = client.post("/transform", json={"text": "Email <EMAIL_1>."})
    assert response.status_code == 200
    assert response.json() == {"text": "Contact <EMAIL_1>."}
    assert model.calls[0][1] == {"text": "Email <EMAIL_1>."}
    assert model.calls[0][2] is True
    assert model.closed


def test_transform_rejects_lost_or_duplicated_markers():
    for text in ("Contact someone.", "Contact <EMAIL_1> and <EMAIL_1>."):
        with TestClient(create_app(StubModel(json.dumps({"text": text})))) as client:
            response = client.post("/transform", json={"text": "Email <EMAIL_1>."})
        assert response.status_code == 502


def test_transform_rejects_metadata_and_batch_requests():
    with TestClient(create_app(StubModel("unused"))) as client:
        assert client.post("/transform", json={"text": "Hello", "metadata": {}}).status_code == 422
        assert client.post("/transform", json=[{"text": "Hello"}]).status_code == 422
