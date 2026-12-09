"""Проверка новой версии, публикация в реестре и откат."""
import argparse
import json
from pathlib import Path
import platform
import sqlite3
import subprocess
from tempfile import NamedTemporaryFile
from time import perf_counter

import catboost
import joblib
import mlflow
import pandas as pd
import sklearn

from src.features.build import PARAMS_PATH, frame_hash, load_params
from src.models.pipeline import TARGET
from src.models.train import build_model, sha256
from src.service.store import active_model, add_deployment, connect, database_path, json_text
from src.service.workflow import INITIAL, TEST, TRAIN, house_digest
from src.validation.evaluate import HIT_LIMIT, MAPE_LIMIT, MAX_BATCH_INCREASE, MIN_GAIN, summarize

MIN_IMPROVEMENT = 0.5
MAX_TEST_DEGRADATION = 0.5


def new_features(conn, sql, args):
    rows = conn.execute(sql, args).fetchall()
    return pd.DataFrame([
        {**json.loads(r["features"]), "house_hash": r["house_hash"], TARGET: r["ppm"]}
        for r in rows
    ])


def compare(old, new, frame):
    facts = frame[TARGET].to_numpy()
    return {"current": summarize(facts, old.predict(frame)), "candidate": summarize(facts, new.predict(frame))}


def register_candidate(path, *, replay=False):
    """Ретроспектива обучается на прошлых порциях и проверяется на порции сигнала."""
    with connect(path, write=True) as conn:
        active = active_model(conn)
        current = joblib.load(active["path"])
        active_passport = json.loads(active["details"])
        accepted = conn.execute("SELECT run_id, retrain FROM metrics WHERE version=? ORDER BY run_id",
                                (active["version"],)).fetchall()
        if not accepted:
            raise ValueError("Сначала обработайте новые порции")
        triggered = [i for i, row in enumerate(accepted) if row["retrain"]]
        if not triggered:
            return {"status": "no_signal"}
        signal = triggered[-1]
        if not replay:
            if len(accepted) > 1 and accepted[-1]["retrain"] and accepted[-2]["retrain"]:
                signal = len(accepted) - 2
            elif signal == len(accepted) - 1:
                return {"status": "awaiting_next_batch", "signal_run": accepted[signal]["run_id"]}
            else:
                return {"status": "no_confirmed_signal", "signal_run": accepted[signal]["run_id"]}
        holdout = accepted[signal if replay else -1]["run_id"]
        test = pd.read_parquet(TEST)
        original = pd.read_parquet(TRAIN)
        known_houses = set(original["house"].map(house_digest))
        fixed_houses = set(test["house"].map(house_digest))
        recent = new_features(conn, "SELECT features, house_hash, ppm FROM offers WHERE run_id<? ORDER BY offer_id",
                              (holdout,))
        later = new_features(conn, "SELECT features, house_hash, ppm FROM offers WHERE run_id=? ORDER BY offer_id",
                             (holdout,))
        later = later.loc[~later["house_hash"].isin(known_houses | fixed_houses)].copy()
        if recent.empty or later.empty:
            return {"status": "insufficient_data"}
        recent = recent.loc[~recent["house_hash"].isin(fixed_houses | set(later["house_hash"]))].copy()
        if recent.empty:
            return {"status": "insufficient_data"}
        train = pd.concat([original, recent], ignore_index=True)
        for field in ("district_group", "repair_type", "house_material", "okrug"):
            train[field] = train[field].astype("str")
            later[field] = later[field].astype("str")

        config = load_params()
        spec = config["train"]
        seed = config["model"]["seed"]
        candidate = build_model(spec["family"], spec["hyperparams"], seed)
        started = perf_counter()
        candidate.fit(train, train[TARGET])
        fit_seconds = perf_counter() - started
        fixed = compare(current, candidate, test)
        check = compare(current, candidate, later)
        baseline = json.loads(Path("reports/validation/summary.json").read_text(encoding="utf-8"))
        base_mape = baseline["metrics"]["district_median"]["mape"]
        target_mape = min(MAPE_LIMIT, fixed["candidate"]["mape"] + MAX_BATCH_INCREASE)
        eligible = (
            check["current"]["mape"] - check["candidate"]["mape"] >= MIN_IMPROVEMENT
            and check["candidate"]["mape"] <= target_mape
            and check["candidate"]["hit10"] >= HIT_LIMIT
            and fixed["candidate"]["mape"] <= min(MAPE_LIMIT, fixed["current"]["mape"] + MAX_TEST_DEGRADATION)
            and fixed["candidate"]["hit10"] >= HIT_LIMIT
            and base_mape - fixed["candidate"]["mape"] >= MIN_GAIN
        )
        # Ретроспектива на порции с сигналом служит пробным прогоном.
        approved = eligible and not replay
        version_count = conn.execute("SELECT count(*) FROM models").fetchone()[0]
        version = f"v{version_count + 1}"
        model_dir = Path(path).resolve().parent / "models"
        model_dir.mkdir(exist_ok=True)
        model_path = model_dir / f"model_{version}.joblib"
        with NamedTemporaryFile(dir=model_dir, delete=False) as tmp:
            candidate_path = Path(tmp.name)
        try:
            joblib.dump(candidate, candidate_path)
            candidate_path.replace(model_path)
        finally:
            candidate_path.unlink(missing_ok=True)
        descriptors = [dict(r) for r in conn.execute(
            "SELECT id, filename, sha256 FROM runs WHERE status='accepted' AND id<=? ORDER BY id", (holdout,),
        )]
        # Хеш модели и исходных наборов позволяет сопоставить отчёт и артефакт.
        detail = {
            "version": version, "previous": active["version"], "replay": replay, "eligible": bool(eligible),
            "approved": bool(approved), "test_mape": fixed["candidate"]["mape"],
            "fixed_test": fixed, "forward_check": check, "holdout_run": holdout,
            "signal_run": accepted[signal]["run_id"], "rows": {"original": len(original), "recent": len(recent),
                                                             "forward_check": len(later), "test": len(test)},
            "fit_s": round(fit_seconds, 3), "params": spec["hyperparams"], "seed": seed,
            "preprocessing_sha256": sha256(PARAMS_PATH), "initial_sha256": sha256(INITIAL),
            "train_sha256": sha256(TRAIN), "test_sha256": sha256(TEST),
            "forward_features_hash": frame_hash(later.reset_index(drop=True)),
            "batches": descriptors, "artifact_sha256": sha256(model_path),
            "git_commit": subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
            "environment": {"python": platform.python_version(), "catboost": catboost.__version__,
                            "scikit-learn": sklearn.__version__, "pandas": pd.__version__},
            "source_model_sha256": active["sha256"],
            "original_model_test_mape": active_passport.get("test_mape"),
        }
        mlflow.set_tracking_uri("sqlite:///" + str(model_dir.parent / "experiments.sqlite"))
        mlflow.set_experiment("rent-pricing-pr5")
        with mlflow.start_run(run_name=version) as run:
            detail["mlflow_run"] = run.info.run_id
            mlflow.log_params({**spec["hyperparams"], "seed": seed, "replay": replay,
                               "original_rows": len(original), "recent_rows": len(recent)})
            mlflow.log_metrics({f"{sample}_{model}_{key}": val for sample, result in
                                (("test", fixed), ("forward", check)) for model, metrics in result.items()
                                for key, val in metrics.items()})
            mlflow.log_dict(detail, "passport.json")
        model_path.with_suffix(".json").write_text(json.dumps(detail, ensure_ascii=False, indent=2), encoding="utf-8")
        conn.execute("INSERT INTO models VALUES (?, ?, ?, ?, ?)",
                     (version, str(model_path), detail["artifact_sha256"], json_text(detail), int(approved)))
        return detail


def switch(path, version=None, *, rollback=False):
    with connect(path, write=True) as conn:
        current = active_model(conn)
        target = current["previous"] if rollback else version
        if not target or target == current["version"]:
            raise ValueError("Нет другой версии для переключения")
        candidate = conn.execute("SELECT * FROM models WHERE version=?", (target,)).fetchone()
        if candidate is None or not candidate["approved"]:
            raise ValueError("Версия не прошла правило замены")
        if sha256(candidate["path"]) != candidate["sha256"]:
            raise ValueError("Контрольная сумма файла модели не совпадает с реестром")
        add_deployment(conn, target, current["version"], "Откат" if rollback else "Замена после проверки")
        return {"active": target, "previous": current["version"]}


def copy_for_demo(path, demo):
    """Учебная копия базы для демонстрации замены без допуска кандидата."""
    demo = Path(demo)
    demo.parent.mkdir(parents=True, exist_ok=True)
    with demo.open("xb"):
        pass
    with connect(path) as src, sqlite3.connect(demo) as dest:
        src.backup(dest)
    return demo


def demo_switch(path, demo, version):
    demo = copy_for_demo(path, demo)
    with connect(demo, write=True) as conn:
        row = conn.execute("SELECT details FROM models WHERE version=?", (version,)).fetchone()
        if row is None or not json.loads(row["details"])["replay"]:
            raise ValueError("Для демонстрации нужна версия из ретроспективного прогона")
        conn.execute("UPDATE models SET approved=1 WHERE version=?", (version,))
    return switch(demo, version)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--db", type=Path, default=database_path())
    sub = parser.add_subparsers(dest="command", required=True)
    fit = sub.add_parser("fit")
    fit.add_argument("--replay", action="store_true")
    replace = sub.add_parser("activate")
    replace.add_argument("version")
    demo = sub.add_parser("demo")
    demo.add_argument("version")
    demo.add_argument("copy_db", type=Path)
    sub.add_parser("rollback")
    args = parser.parse_args()
    if args.command == "fit":
        result = register_candidate(args.db, replay=args.replay)
    elif args.command == "demo":
        result = demo_switch(args.db, args.copy_db, args.version)
    else:
        result = switch(args.db, getattr(args, "version", None), rollback=args.command == "rollback")
    print(json_text(result))


if __name__ == "__main__":
    main()
