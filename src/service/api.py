"""Локальный HTTP-сервис прогноза и витрины показателей."""
from datetime import date
from functools import lru_cache
import json
from pathlib import Path
import sqlite3
from typing import Annotated, Literal

from fastapi import FastAPI, HTTPException, Query
from fastapi.responses import FileResponse
import joblib
import numpy as np
import pandas as pd
from pydantic import BaseModel, ConfigDict, Field, model_validator

from src.data.reference import district_to_okrug
from src.features.build import PARAMS_PATH, apply_params, clean_base, load_params
from src.models.train import sha256
from src.service.store import active_model, connect, database_path
from src.validation.evaluate import MAPE_LIMIT, MAX_BATCH_INCREASE, explain

app = FastAPI(title="Модель аренды жилья", version="1.0")
STATIC = Path(__file__).with_name("dashboard")


class Apartment(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    district: str = Field(min_length=1, max_length=80)
    area_sqm: float = Field(ge=10, le=300)
    rooms: int | None = Field(default=None, ge=0, le=20)
    floor: int = Field(ge=1, le=100)
    floors_total: int = Field(ge=1, le=100)
    metro_time_min: float | None = Field(default=None, ge=0, le=240)
    kitchen_area_sqm: float | None = Field(default=None, ge=0, le=300)
    living_area_sqm: float | None = Field(default=None, ge=0, le=300)
    build_year: int | None = Field(default=None, ge=1800, le=date.today().year)
    repair_type: Literal["design", "euro", "cosmetic", "no"] | None = None
    house_material: str | None = Field(default=None, max_length=80)
    residential_complex: str | None = Field(default=None, min_length=1, max_length=120)
    combined_wcs_count: int | None = Field(default=None, ge=0, le=20)
    children_allowed: bool = False
    equipment_count: int | None = Field(default=None, ge=0, le=100)
    has_conditioner: bool | None = None
    has_dishwasher: bool | None = None
    meters_included: bool | None = None
    short_term: bool | None = None

    @model_validator(mode="after")
    def check_house(self):
        if pd.isna(district_to_okrug(self.district)):
            raise ValueError("район отсутствует в справочнике Москвы")
        if self.floor > self.floors_total:
            raise ValueError("этаж не может быть выше этажности дома")
        if (self.kitchen_area_sqm or 0) + (self.living_area_sqm or 0) > self.area_sqm:
            raise ValueError("суммарная площадь кухни и жилых комнат больше общей площади")
        return self


@lru_cache(maxsize=3)
def load_model(path, expected_hash):
    if sha256(path) != expected_hash:
        raise ValueError("Контрольная сумма модели отличается от реестра")
    return joblib.load(path)


def registry_row():
    try:
        with connect(database_path()) as conn:
            return dict(active_model(conn))
    except (FileNotFoundError, sqlite3.Error, ValueError) as exc:
        raise HTTPException(503, "Модель или хранилище недоступны") from exc


def model_and_registry():
    row = registry_row()
    try:
        return load_model(row["path"], row["sha256"]), row
    except (OSError, ValueError) as exc:
        raise HTTPException(503, "Файл действующей модели недоступен") from exc


def prepare_apartment(apartment):
    raw = apartment.model_dump()
    for name in ("rooms", "metro_time_min", "kitchen_area_sqm", "living_area_sqm", "build_year",
                 "combined_wcs_count", "equipment_count", "has_conditioner", "has_dishwasher",
                 "meters_included", "short_term"):
        raw[name] = float(raw[name]) if raw[name] is not None else np.nan
    if raw["residential_complex"] is None:
        raw["residential_complex"] = np.nan
    raw.update(offer_id=0, address="", description="", price_rub=np.nan, added="")
    frame = pd.DataFrame([raw])
    for name in ("address", "description", "house_material"):
        frame[name] = frame[name].astype("string")
    config = load_params()
    clean, _ = clean_base(frame, config["features"], date.fromisoformat(config["split"]["scrape_date"]),
                          require_price=False)
    transform = json.loads(PARAMS_PATH.read_text(encoding="utf-8"))
    return apply_params(clean, transform)[0]


@app.get("/health")
def health():
    _, row = model_and_registry()
    return {"status": "ok", "model_version": row["version"]}


@app.post("/predict")
def predict(apartment: Apartment):
    model, row = model_and_registry()
    frame = prepare_apartment(apartment)
    value = float(model.predict(frame)[0])
    effects = explain(model, frame).iloc[0].drop("base")
    top = effects.abs().nlargest(5).index
    return {
        "model_version": row["version"], "rate_rub_m2": round(value, 2),
        "rent_rub_month": round(value * apartment.area_sqm, 2),
        "factors": [{"feature": name, "shap_log": round(float(effects[name]), 5)} for name in top],
    }


def read_metrics(conn, run_id, okrug, district):
    all_runs = [dict(row) for row in conn.execute("""
        SELECT runs.filename AS batch, runs.elapsed_s, metrics.*, models.details AS passport FROM metrics
        JOIN runs ON runs.id=metrics.run_id JOIN models ON models.version=metrics.version ORDER BY run_id
    """)]
    for item in all_runs:
        baseline = json.loads(item.pop("passport"))["test_mape"]
        item["mape_limit"] = min(MAPE_LIMIT, baseline + MAX_BATCH_INCREASE)
        for field in ("psi", "alerts"):
            item[field] = json.loads(item[field])
    run_ids = {row["run_id"] for row in all_runs}
    if run_id is not None and run_id not in run_ids:
        raise HTTPException(404, "Порция не найдена")
    options = [{"id": row["run_id"], "name": row["batch"]} for row in all_runs]
    active = active_model(conn)["version"]
    if not all_runs:
        return {"active": active, "batches": options, "history": [], "current": None}
    target = run_id if run_id is not None else all_runs[-1]["run_id"]
    history = [row for row in all_runs if row["run_id"] <= target]
    region_options = [
        dict(row) for row in conn.execute(
            "SELECT DISTINCT okrug, district FROM offers WHERE run_id <= ? OR run_id IS NULL ORDER BY okrug, district",
            (target,),
        )
    ]
    if okrug and not any(region["okrug"] == okrug for region in region_options):
        raise HTTPException(422, "Неизвестный округ")
    if district and not any(region["district"] == district and (not okrug or region["okrug"] == okrug)
                            for region in region_options):
        raise HTTPException(422, "Район не найден в выбранном округе")

    clause = "o.run_id <= ?"
    params = [target]
    if okrug:
        clause += " AND o.okrug=?"
        params.append(okrug)
    if district:
        clause += " AND o.district=?"
        params.append(district)
    if okrug or district:
        level, location = ("district", district) if district else ("okrug", okrug)
        for row in history:
            row["local"] = {"median": None, "change": None, "over_pct": None,
                            "batch_n": 0, "mape": None, "mae": None, "hit10": None}
        local_by_id = {row["run_id"]: row["local"] for row in history}
        for row in conn.execute("SELECT * FROM market WHERE run_id<=? AND level=? AND location=?",
                                (target, level, location)):
            local_by_id[row["run_id"]].update(dict(row))
        for row in conn.execute(f"""
            SELECT o.run_id, avg(abs(f.prediction-o.ppm)/o.ppm)*100 AS mape,
            avg(abs(f.prediction-o.ppm)) AS mae,
            avg(CASE WHEN abs(f.prediction-o.ppm)/o.ppm <= 0.1 THEN 100.0 ELSE 0.0 END) AS hit10
            FROM offers o JOIN forecasts f USING(offer_id) WHERE {clause} GROUP BY o.run_id
        """, params):
            local_by_id[row["run_id"]].update(dict(row))

    actions = [dict(row) for row in conn.execute(f"""
        SELECT o.offer_id, o.district, o.okrug, o.ppm, f.prediction, f.deviation_pct
        FROM offers o JOIN forecasts f USING(offer_id)
        WHERE {clause} AND o.run_id=? AND f.deviation_pct>10
        ORDER BY f.deviation_pct DESC LIMIT 10
    """, [*params, target])]
    quality = json.loads(conn.execute("SELECT report FROM runs WHERE id=?", (target,)).fetchone()[0])
    factors, repair = [], None
    if district:
        factors = [dict(row) for row in conn.execute(
            "SELECT feature, importance, n FROM factors WHERE run_id=? AND district=? ORDER BY importance DESC",
            (target, district),
        )]
        pair = conn.execute("SELECT * FROM repair WHERE run_id=? AND district=?", (target, district)).fetchone()
        repair = dict(pair) if pair else None
    return {"active": active, "batches": options, "history": history, "current": history[-1],
            "regions": region_options, "actions": actions, "quality": quality,
            "factors": factors, "repair": repair}


@app.get("/metrics")
def metrics(run_id: int | None = None, okrug: Annotated[str | None, Query(max_length=80)] = None,
            district: Annotated[str | None, Query(max_length=80)] = None):
    try:
        with connect(database_path()) as conn:
            return read_metrics(conn, run_id, okrug, district)
    except (FileNotFoundError, sqlite3.Error, ValueError) as exc:
        raise HTTPException(503, "Хранилище недоступно") from exc


@app.get("/", include_in_schema=False)
def dashboard():
    return FileResponse(STATIC / "index.html")


@app.get("/dashboard.js", include_in_schema=False)
def dashboard_javascript():
    return FileResponse(STATIC / "dashboard.js", media_type="text/javascript")


@app.get("/dashboard.css", include_in_schema=False)
def dashboard_styles():
    return FileResponse(STATIC / "dashboard.css", media_type="text/css")
