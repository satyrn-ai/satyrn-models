"""Independent executable contracts for generated FastAPI applications."""

import importlib.util
import os

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient


@pytest.fixture
def client():
    spec = importlib.util.spec_from_file_location(
        "candidate", os.environ.get("LIBRARY_SFT_SOLUTION", "/input/solution.py")
    )
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    assert isinstance(module.app, FastAPI)
    with TestClient(module.app) as test_client:
        yield test_client


def test_contract(client):
    task = os.environ["LIBRARY_SFT_TASK"]
    if task == "hello":
        assert client.get("/").json() == {"message": "Hello World"}
        assert client.get("/").status_code == 200
    elif task == "path-int":
        assert client.get("/items/23").json() == {"item_id": 23}
        assert client.get("/items/-2").json() == {"item_id": -2}
        assert client.get("/items/nope").status_code == 422
    elif task == "query-default":
        assert client.get("/items").json() == {"limit": 10}
        assert client.get("/items?limit=3").json() == {"limit": 3}
        assert client.get("/items?limit=nope").status_code == 422
    elif task == "query-required":
        assert client.get("/search?q=hello").json() == {"q": "hello"}
        assert client.get("/search?q=world").json() == {"q": "world"}
        assert client.get("/search").status_code == 422
    elif task == "query-validation":
        assert client.get("/search?q=hello").json() == {"q": "hello"}
        assert client.get("/search?q=abc").json() == {"q": "abc"}
        assert client.get("/search?q=ab").status_code == 422
        assert client.get("/search").status_code == 422
    elif task == "request-body":
        result = client.post("/items", json={"name": "pen", "price": 3.5})
        assert result.status_code == 200
        assert result.json() == {"name": "pen", "price": 3.5}
        assert client.post("/items", json={"name": "pen"}).status_code == 422
        assert client.post("/items", json={"name": "pen", "price": "bad"}).status_code == 422
    elif task == "status-code":
        result = client.post("/items")
        assert result.status_code == 201
        assert result.json() == {"created": True}
    elif task == "response-model":
        result = client.get("/user")
        assert result.status_code == 200
        assert result.json() == {"name": "Ada"}
        schema = client.get("/openapi.json").json()
        response_schema = schema["paths"]["/user"]["get"]["responses"]["200"]["content"]["application/json"]["schema"]
        assert "$ref" in response_schema
    elif task == "http-error":
        assert client.get("/items/1").json() == {"item_id": 1}
        result = client.get("/items/2")
        assert result.status_code == 404
        assert result.json() == {"detail": "Item not found"}
        assert client.get("/items/nope").status_code == 422
    elif task == "header":
        assert client.get("/agent", headers={"User-Agent": "Example/1"}).json() == {"user_agent": "Example/1"}
        assert client.get("/agent", headers={"User-Agent": "Other/2"}).json() == {"user_agent": "Other/2"}
        del client.headers["user-agent"]
        assert client.get("/agent").status_code == 422
    else:
        pytest.fail(f"Unknown contract: {task}")
