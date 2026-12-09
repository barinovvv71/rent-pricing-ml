"""Регистрация новой CSV-порции, прогноз и обновление витрин одной транзакцией."""
import argparse
from hashlib import sha256 as hash_bytes
import json
from pathlib import Path
from time import perf_counter

import joblib
import pandas as pd

from src.features.build import PARAMS_PATH, load, load_params
from src.models.pipeline import TARGET
from src.models.train import sha256
from src.service.store import SCHEMA, active_model, add_deployment, connect, database_path, json_text
from src.validation.evaluate import (
    HIT_LIMIT, MAPE_LIMIT, MAX_BATCH_INCREASE, PSI_COLUMNS, explain, psi, summarize,
)
from src.validation.indicators import indicators, market_snapshot
from src.validation.quality import assess_file, flat_keys

INITIAL = Path("data/initial/initial.csv")
TRAIN = Path("data/processed/train.parquet")
TEST = Path("data/processed/test.parquet")
BASE_INFO = Path("models/model_v1.json")
BASE_MODEL = Path("models/model_v1.joblib")
HISTORY_FIELDS = ["district", "okrug", TARGET, "published"]
MODEL_FIELDS = [
    "area_sqm", "rooms", "floor", "floors_total", "metro_time_min", "kitchen_area_sqm",
    "living_area_sqm", "combined_wcs_count", "build_year", "children_allowed",
    "district_group", "repair_type", "house_material", "okrug", "has_conditioner",
    "has_dishwasher", "meters_included", "short_term", "equipment_count", "residential_complex",
]


def house_digest(house):
    return hash_bytes(house.encode("utf-8")).hexdigest()


def offer_rows(frame, run_id=None):
    records = None
    if run_id is not None:
        records = frame[MODEL_FIELDS].to_json(orient="records", force_ascii=False, double_precision=15)
        records = iter(json.loads(records))
    for row in frame.fillna({"district": "не указан"}).itertuples(index=False):
        yield (int(row.offer_id), run_id, row.district, row.okrug, str(row.published), row.ppm,
               house_digest(row.house) if records is not None else None,
               json_text(next(records)) if records is not None else None)


def initialize(path):
    with connect(path, create=True) as conn:
        conn.execute("PRAGMA journal_mode=WAL")
        conn.executescript(SCHEMA)
    with connect(path, write=True) as conn:
        if conn.execute("SELECT 1 FROM deployments LIMIT 1").fetchone():
            return {"status": "initialized", "db": str(path)}
        raw = load(INITIAL)
        initial = pd.concat([pd.read_parquet(TRAIN), pd.read_parquet(TEST)], ignore_index=True)
        passport = json.loads(BASE_INFO.read_text(encoding="utf-8"))
        digest = sha256(BASE_MODEL)
        if digest != passport["model_sha256"]:
            raise ValueError("Контрольная сумма модели v1 отличается от паспорта")
        test = pd.read_parquet(TEST)
        passport["test_mape"] = summarize(test[TARGET].to_numpy(), joblib.load(BASE_MODEL).predict(test))["mape"]
        conn.execute("INSERT INTO models VALUES (?, ?, ?, ?, 1)",
                     ("v1", str(BASE_MODEL), digest, json_text(passport)))
        add_deployment(conn, "v1", None, "Модель ПР № 3, проверенная в ПР № 4")
        conn.executemany("INSERT INTO seen_ids VALUES (?)",
                         ((int(value),) for value in raw["offer_id"].dropna().unique()))
        conn.executemany("INSERT INTO seen_flats VALUES (?)",
                         ((str(value),) for value in flat_keys(raw).dropna().unique()))
        conn.executemany("INSERT INTO offers VALUES (?, ?, ?, ?, ?, ?, ?, ?)", offer_rows(initial))
        return {"status": "created", "initial": len(initial), "db": str(path)}


def log_run(conn, file, digest, status, report, started):
    elapsed = perf_counter() - started
    return conn.execute(
        "INSERT INTO runs(filename, sha256, status, elapsed_s, report) VALUES (?, ?, ?, ?, ?)",
        (file.name, digest, status, elapsed, json_text(report)),
    ).lastrowid


def monitoring(scores, drift, report, test_mape, market_change):
    alerts = list(report["warnings"])
    limit = min(MAPE_LIMIT, test_mape + MAX_BATCH_INCREASE)
    if scores["mape"] > limit:
        alerts.append(f"MAPE выше {limit:.2f} %")
    if scores["hit10"] < HIT_LIMIT:
        alerts.append("В пределах ±10 % меньше 40 % прогнозов")
    for field, value in drift.items():
        if value >= 0.25:
            alerts.append(f"PSI {field} ≥ 0,25")
        elif value >= 0.10:
            alerts.append(f"PSI {field} ≥ 0,10: наблюдение")
    if abs(market_change) > 10:
        alerts.append("Медианная ставка изменилась более чем на 10 %")
    return alerts, scores["mape"] > limit or scores["hit10"] < HIT_LIMIT or max(drift.values()) >= 0.25


def process(path, filename):
    started = perf_counter()
    file = Path(filename)
    digest = sha256(file)
    with connect(path, write=True) as conn:
        prior = conn.execute("SELECT id FROM runs WHERE sha256=? AND status='accepted'", (digest,)).fetchone()
        if prior:
            report = {"original_run": prior["id"]}
            run_id = log_run(conn, file, digest, "skipped", report, started)
            return {"status": "skipped", "run_id": run_id, **report}

        registry = active_model(conn)
        config = load_params()
        transform = json.loads(PARAMS_PATH.read_text(encoding="utf-8"))
        ids = {row[0] for row in conn.execute("SELECT offer_id FROM seen_ids")}
        flats = {int(row[0]) for row in conn.execute("SELECT flat_hash FROM seen_flats")}
        report, frame = assess_file(file, config, transform, ids, flats)
        if sha256(file) != digest:
            raise ValueError("Файл изменился во время чтения")
        if frame is not None and not frame.empty:
            last = pd.Timestamp(conn.execute("SELECT max(published) FROM offers").fetchone()[0])
            if frame["published"].isna().any() or frame["published"].min() < last:
                report.update(status="rejected", date_error="Нужны даты и хронологическая подача порций")
        if report["status"] == "rejected":
            run_id = log_run(conn, file, digest, "rejected", report, started)
            return {"status": "rejected", "run_id": run_id, "quality": report}

        frame["district"] = frame["district"].fillna("не указан")
        train = pd.read_parquet(TRAIN)
        history = pd.read_sql_query("SELECT district, okrug, ppm, published FROM offers", conn,
                                    parse_dates=["published"])
        old_date = history["published"].max()
        as_of = frame["published"].max()
        new_history = pd.concat([history, frame[HISTORY_FIELDS]], ignore_index=True)
        previous = market_snapshot(history, old_date)
        current = market_snapshot(new_history, as_of)
        median = window_median(new_history, as_of)
        change = 100 * (median / window_median(history, old_date) - 1)

        if sha256(registry["path"]) != registry["sha256"]:
            raise ValueError("Контрольная сумма действующей модели отличается от реестра")
        model = joblib.load(registry["path"])
        prediction = model.predict(frame)
        facts = frame[TARGET].to_numpy()
        scores = summarize(facts, prediction)
        shap = explain(model, frame)
        market, factors, repair = indicators(frame, prediction, shap, current, previous, 0)
        # История медиан включает и районы без новых объектов в текущей порции.
        reported = {(row[1], row[2]) for row in market}
        for (level, location), (size, value) in current.items():
            old = previous.get((level, location))
            delta = 100 * (value / old[1] - 1) if old else None
            if (level, location) not in reported:
                market.append((0, level, location, 0, size, value, delta, None))
        drift = {column: psi(train[column], frame[column]) for column in PSI_COLUMNS}
        passport = json.loads(registry["details"])
        baseline_mape = passport["test_mape"]
        alerts, retrain = monitoring(scores, drift, report, baseline_mape, change)

        run_id = log_run(conn, file, digest, "accepted", report, started)
        conn.executemany("INSERT OR IGNORE INTO seen_ids VALUES (?)", ((value,) for value in ids))
        conn.executemany("INSERT OR IGNORE INTO seen_flats VALUES (?)", ((str(value),) for value in flats))
        conn.executemany("INSERT INTO offers VALUES (?, ?, ?, ?, ?, ?, ?, ?)", offer_rows(frame, run_id))
        deviations = (facts / prediction - 1) * 100
        conn.executemany("INSERT INTO forecasts VALUES (?, ?, ?, ?, ?)", (
            (int(offer_id), registry["version"], float(pred), float(delta), json_text(effects))
            for offer_id, pred, delta, effects in zip(frame["offer_id"], prediction, deviations,
                                                     shap.to_dict(orient="records"))
        ))
        for sql, rows in (
            ("INSERT INTO market VALUES (?, ?, ?, ?, ?, ?, ?, ?)", market),
            ("INSERT INTO factors VALUES (?, ?, ?, ?, ?)", factors),
            ("INSERT INTO repair VALUES (?, ?, ?, ?, ?)", repair),
        ):
            conn.executemany(sql, ((run_id, *row[1:]) for row in rows))
        conn.execute("INSERT INTO metrics VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)", (
            run_id, registry["version"], str(as_of), median, change,
            report["rows"], len(frame), 100 * report["excluded"] / report["rows"],
            float(100 * (deviations > 10).mean()), scores["mape"], scores["mae"], scores["hit10"],
            scores["bias"], json_text(drift), json_text(alerts), int(retrain),
        ))
        elapsed = perf_counter() - started
        conn.execute("UPDATE runs SET elapsed_s=? WHERE id=?", (elapsed, run_id))
        result = {"status": "accepted", "run_id": run_id, "version": registry["version"],
                  "accepted": len(frame), "elapsed_s": round(elapsed, 3), "alerts": alerts,
                  "retrain": retrain}
    return result


def window_median(frame, as_of):
    mask = frame["published"].between(as_of - pd.Timedelta(days=30), as_of, inclusive="right")
    return float(frame.loc[mask, TARGET].median())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--db", type=Path, default=database_path())
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("init")
    batch = sub.add_parser("batch")
    batch.add_argument("file", type=Path)
    args = parser.parse_args()
    result = initialize(args.db) if args.command == "init" else process(args.db, args.file)
    print(json_text(result))
    if result["status"] == "rejected":
        raise SystemExit(2)


if __name__ == "__main__":
    main()
