"""Проверка API на локальной базе и модели из проекта."""
import pytest
from fastapi.testclient import TestClient

from src.service.api import app
from src.service.workflow import BASE_MODEL, INITIAL, TRAIN, TEST, initialize, process

APARTMENT = {
    "district": "Раменки", "area_sqm": 50, "rooms": 2, "floor": 5,
    "floors_total": 12, "metro_time_min": 10, "repair_type": "euro",
}


@pytest.fixture(scope="module")
def prepared_db(tmp_path_factory):
    missing = [str(file) for file in (INITIAL, TRAIN, TEST, BASE_MODEL) if not file.exists()]
    if missing:
        pytest.skip("Сначала выполните split, prepare и train: " + ", ".join(missing))
    path = tmp_path_factory.mktemp("pr5") / "rent.sqlite"
    initialize(path)
    process(path, "data/incoming/batch_01.csv")
    return path


@pytest.fixture
def client(prepared_db, monkeypatch):
    monkeypatch.setenv("RENT_DB", str(prepared_db))
    with TestClient(app) as service:
        yield service


def test_health(client):
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json() == {"status": "ok", "model_version": "v1"}


def test_predict(client):
    response = client.post("/predict", json=APARTMENT)
    assert response.status_code == 200
    value = response.json()
    assert value["model_version"] == "v1"
    assert value["rate_rub_m2"] > 0
    assert value["rent_rub_month"] == pytest.approx(value["rate_rub_m2"] * 50, abs=0.25)
    assert len({factor["feature"] for factor in value["factors"]}) == 5


@pytest.mark.parametrize("changes", [
    {"area_sqm": "50"},
    {"area_sqm": 301},
    {"floor": 13},
    {"build_year": 1600},
    {"district": "Вымышленный район"},
    {"price_rub": 100000},
])
def test_bad_request(client, changes):
    assert client.post("/predict", json={**APARTMENT, **changes}).status_code == 422


def test_metrics(client):
    response = client.get("/metrics", params={"okrug": "ЗАО"})
    assert response.status_code == 200
    data = response.json()
    assert data["current"]["batch"] == "batch_01.csv"
    assert data["current"]["local"]["batch_n"] > 0
    assert data["current"]["rows_out"] == 2335
    assert {row["okrug"] for row in data["actions"]} == {"ЗАО"}
    assert client.get("/metrics", params={"run_id": 404}).status_code == 404


def test_missing_storage(tmp_path, monkeypatch):
    monkeypatch.setenv("RENT_DB", str(tmp_path / "not-created.sqlite"))
    with TestClient(app) as client:
        assert client.get("/health").status_code == 503
