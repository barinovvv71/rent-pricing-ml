"""Обучение итоговой модели на всей обучающей выборке и сохранение вместе с описанием.

Модель и ее гиперпараметры задаются в params.yaml (раздел train) по итогам сравнения в experiments.py.

Результаты:
  models/model_v1.joblib  — объект Pipeline (признаки + предобработка + модель), под DVC;
  models/model_v1.json    — описание, достаточное для воспроизведения (данные, параметры, метрики, версии);
  MLflow: запуск «final model_v1» с параметрами, метриками и обоими файлами.

Запуск: python -m src.models.train  (или dvc repro train)
"""

from __future__ import annotations

import hashlib
import json
import os
import platform
import subprocess
from datetime import date
from pathlib import Path

os.environ.setdefault("MLFLOW_DISABLE_AGENT_HINT", "1")

import catboost  # noqa: E402
import joblib  # noqa: E402
import mlflow  # noqa: E402
import pandas as pd  # noqa: E402
import sklearn  # noqa: E402
import yaml  # noqa: E402
from sklearn.ensemble import RandomForestRegressor  # noqa: E402
from sklearn.linear_model import Ridge  # noqa: E402

from src.features.build import frame_hash  # noqa: E402
from src.models.pipeline import CatBoostModel, columns, cv_splitter, evaluate, load_train, make_pipeline  # noqa: E402

MODEL_DIR = Path("models")


def build_model(family: str, hp: dict, seed: int):
    if family == "catboost":
        return make_pipeline(CatBoostModel(random_seed=seed, **hp), catboost=True)
    if family == "random_forest":
        return make_pipeline(RandomForestRegressor(n_jobs=-1, random_state=seed, **hp), scale=False)
    if family == "linear":
        return make_pipeline(Ridge(**hp))
    raise ValueError(f"неизвестное семейство моделей: {family}")


def sha256(path: str | Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main() -> None:
    p = yaml.safe_load(open("params.yaml", encoding="utf-8"))
    tp, mp = p["train"], p["model"]
    X, y, g = load_train()
    model = build_model(tp["family"], tp["hyperparams"], mp["seed"])
    cv = evaluate(model, X, y, g, cv_splitter(mp["cv_folds"], mp["seed"]))
    model.fit(X, y)

    MODEL_DIR.mkdir(exist_ok=True)
    version = tp["version"]
    model_path, info_path = MODEL_DIR / f"model_{version}.joblib", MODEL_DIR / f"model_{version}.json"
    joblib.dump(model, model_path)
    manifest = pd.read_csv("data/manifest.csv")
    initial = manifest[manifest["file"].str.contains("initial")].iloc[0]
    info = {
        "version": version,
        "trained": date.today().isoformat(),
        "task": "регрессия ставки аренды, руб./м² в месяц (обучение на логарифме ставки)",
        "algorithm": tp["algorithm"],
        "family": tp["family"],
        "hyperparams": tp["hyperparams"],
        "seed": mp["seed"],
        "data": {
            "source": "data/initial/initial.csv",
            "source_sha256": initial["sha256"],
            "published": f"{initial['published_from']} .. {initial['published_to']}",
            "train_rows": int(len(X)),
            "train_houses": int(g.nunique()),
            "train_table_hash": frame_hash(X)[:16],
            "split": f"{1 - mp['test_share']:.0%} обучающая / {mp['test_share']:.0%} тестовая, "
                     "стратификация по округу, дом целиком в одной выборке",
            "preprocess_params_sha256": sha256("data/processed/preprocess_params.json"),
        },
        "features": columns("extended"),
        "cv": {"scheme": f"GroupKFold({mp['cv_folds']}), группа — дом",
               "mape": round(cv["mape"], 3), "mape_std": round(cv["mape_std"], 3), "mae": round(cv["mae"], 1),
               "hit10": round(cv["hit10"], 2), "mape_folds": cv["mape_folds"]},
        "fit_time_s": round(cv["fit_time"], 2),
        "git_commit": subprocess.run(["git", "rev-parse", "--short", "HEAD"], capture_output=True,
                                     text=True).stdout.strip(),
        "environment": {"python": platform.python_version(), "scikit-learn": sklearn.__version__,
                        "catboost": catboost.__version__, "pandas": pd.__version__},
        "model_file": str(model_path),
        "model_sha256": sha256(model_path),
        "reproduce": "dvc repro train  (или python -m src.models.train)",
    }
    with open(info_path, "w", encoding="utf-8") as f:
        json.dump(info, f, ensure_ascii=False, indent=2)

    mlflow.set_tracking_uri("sqlite:///mlflow.db")
    mlflow.set_experiment("rent-pricing-pr3")
    with mlflow.start_run(run_name=f"final model_{version}"):
        mlflow.set_tags({"stage": "final", "family": tp["family"], "git_commit": info["git_commit"]})
        mlflow.log_params({k: str(v) for k, v in tp["hyperparams"].items()})
        mlflow.log_metrics({"cv_mape": cv["mape"], "cv_mape_std": cv["mape_std"], "cv_mae": cv["mae"],
                            "cv_hit10": cv["hit10"]})
        mlflow.log_artifact(str(info_path))
        mlflow.log_artifact(str(model_path))
    print(json.dumps({k: info[k] for k in ["version", "algorithm", "cv"]}, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
