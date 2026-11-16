"""Пайплайн модели: признаки -> предобработка (ColumnTransformer) -> модель, общие метрики и кросс-валидация.

Предобработка с параметрами (медианы, масштабирование, кодирование категорий) находится внутри Pipeline,
поэтому при кросс-валидации она заново оценивается на каждом обучающем блоке и не создает утечки.
Целевая переменная — ставка, руб./м² в месяц; модели обучаются на ее логарифме (TransformedTargetRegressor).
"""

from __future__ import annotations

import time

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, RegressorMixin, TransformerMixin
from sklearn.compose import ColumnTransformer, TransformedTargetRegressor
from sklearn.impute import SimpleImputer
from sklearn.metrics import make_scorer, mean_absolute_error, mean_absolute_percentage_error
from sklearn.model_selection import GroupKFold, cross_validate
from sklearn.pipeline import FunctionTransformer, Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from src.features.build import add_features

TARGET = "ppm"
GROUP = "house"

# исходные признаки (без новых)
BASE_NUM = ["area_sqm", "rooms", "floor", "floors_total", "metro_time_min", "kitchen_area_sqm",
            "living_area_sqm", "combined_wcs_count"]
BASE_BIN = ["children_allowed"]
BASE_CAT = ["district_group", "repair_type", "house_material"]
# новые признаки по плану (таблица 10 ПР № 2)
NEW_NUM = ["area_per_room", "kitchen_share", "floor_ratio", "equipment_count"]
NEW_BIN = ["is_studio", "has_conditioner", "has_dishwasher", "meters_included", "short_term",
           "in_residential_complex"]
NEW_CAT = ["okrug", "building_era", "floor_position", "metro_band"]


def columns(feature_set: str = "extended") -> dict[str, list[str]]:
    if feature_set == "base":
        return {"num": BASE_NUM, "bin": BASE_BIN, "cat": BASE_CAT}
    return {"num": BASE_NUM + NEW_NUM, "bin": BASE_BIN + NEW_BIN, "cat": BASE_CAT + NEW_CAT}


class OkrugMedianImputer(BaseEstimator, TransformerMixin):
    """Год постройки: пропуск -> медиана по округу (оценивается на обучающих данных) + флаг пропуска."""

    def fit(self, X, y=None):
        X = pd.DataFrame(X, columns=["build_year", "okrug"])
        self.global_ = float(X["build_year"].median())
        self.medians_ = X.groupby("okrug")["build_year"].median().dropna().to_dict()
        return self

    def transform(self, X):
        X = pd.DataFrame(X, columns=["build_year", "okrug"])
        missing = X["build_year"].isna()
        filled = X["build_year"].fillna(X["okrug"].map(self.medians_)).fillna(self.global_)
        return np.column_stack([filled.to_numpy(float), missing.to_numpy(float)])

    def get_feature_names_out(self, input_features=None):
        return np.array(["build_year", "build_year_missing"])


def preprocessor(feature_set: str = "extended", scale: bool = True) -> ColumnTransformer:
    """ColumnTransformer: числовые -> медиана (+ масштабирование), год постройки -> медиана округа,
    бинарные -> наиболее частое значение, категориальные -> «не указано» + one-hot."""
    cols = columns(feature_set)
    num_steps = [("impute", SimpleImputer(strategy="median"))]
    year_steps = [("impute", OkrugMedianImputer())]
    if scale:
        num_steps.append(("scale", StandardScaler()))
        year_steps.append(("scale", StandardScaler()))
    return ColumnTransformer([
        ("num", Pipeline(num_steps), cols["num"]),
        ("year", Pipeline(year_steps), ["build_year", "okrug"]),
        ("bin", SimpleImputer(strategy="most_frequent"), cols["bin"]),
        ("cat", Pipeline([("impute", SimpleImputer(strategy="constant", fill_value="не указано")),
                          ("encode", OneHotEncoder(handle_unknown="ignore", sparse_output=False))]), cols["cat"]),
    ], verbose_feature_names_out=False)


def catboost_preprocessor(feature_set: str = "extended") -> ColumnTransformer:
    """Для CatBoost категории передаются строками без one-hot: модель кодирует их сама."""
    cols = columns(feature_set)
    return ColumnTransformer([
        ("num", SimpleImputer(strategy="median"), cols["num"]),
        ("year", OkrugMedianImputer(), ["build_year", "okrug"]),
        ("bin", SimpleImputer(strategy="most_frequent"), cols["bin"]),
        ("cat", SimpleImputer(strategy="constant", fill_value="не указано"), cols["cat"]),
    ], verbose_feature_names_out=False).set_output(transform="pandas")


def make_pipeline(model, feature_set: str = "extended", scale: bool = True, catboost: bool = False):
    """Признаки + предобработка + модель в одном объекте; обучение на логарифме ставки."""
    prep = catboost_preprocessor(feature_set) if catboost else preprocessor(feature_set, scale)
    pipe = Pipeline([("features", FunctionTransformer(add_features)), ("prep", prep), ("model", model)])
    return TransformedTargetRegressor(regressor=pipe, func=np.log, inverse_func=np.exp)


class CatBoostModel(RegressorMixin, BaseEstimator):
    """Обертка CatBoostRegressor для scikit-learn: категориальные столбцы (строки) определяются
    автоматически при обучении, поэтому объект корректно клонируется при кросс-валидации."""

    def __init__(self, iterations: int = 1000, learning_rate: float | None = None, depth: int = 6,
                 l2_leaf_reg: float = 3.0, random_seed: int = 42, thread_count: int = -1):
        self.iterations = iterations
        self.learning_rate = learning_rate
        self.depth = depth
        self.l2_leaf_reg = l2_leaf_reg
        self.random_seed = random_seed
        self.thread_count = thread_count

    def fit(self, X, y):
        from catboost import CatBoostRegressor

        cat = [c for c in X.columns if X[c].dtype == object or str(X[c].dtype) in ("str", "string", "category")]
        self.model_ = CatBoostRegressor(iterations=self.iterations, learning_rate=self.learning_rate,
                                        depth=self.depth, l2_leaf_reg=self.l2_leaf_reg,
                                        random_seed=self.random_seed, thread_count=self.thread_count,
                                        verbose=0, allow_writing_files=False)
        self.model_.fit(X, np.asarray(y), cat_features=cat)
        self.cat_features_ = cat
        return self

    def predict(self, X):
        return self.model_.predict(X)


class GroupMedianRegressor(RegressorMixin, BaseEstimator):
    """Базовое правило: прогноз — медианная ставка района (для малых районов — их группы),
    при неизвестном районе — медиана округа, затем общая медиана."""

    def __init__(self, keys: tuple[str, ...] = ("district_group", "okrug")):
        self.keys = keys

    def fit(self, X, y):
        y = pd.Series(np.asarray(y), index=X.index)
        self.medians_ = [y.groupby(X[k]).median().to_dict() for k in self.keys]
        self.global_ = float(y.median())
        return self

    def predict(self, X):
        pred = pd.Series(np.nan, index=X.index)
        for k, med in zip(self.keys, self.medians_):
            pred = pred.fillna(X[k].map(med))
        return pred.fillna(self.global_).to_numpy(float)


# ---------------------------------------------------------------- метрики
def mape(y, p) -> float:
    return float(mean_absolute_percentage_error(y, p) * 100)


def hit10(y, p) -> float:
    """Доля прогнозов, отличающихся от фактической ставки не более чем на 10 % (бизнес-метрика ПР № 1)."""
    y, p = np.asarray(y), np.asarray(p)
    return float(np.mean(np.abs(p - y) / y <= 0.10) * 100)


SCORING = {
    "mape": make_scorer(mape, greater_is_better=False),
    "mae": make_scorer(mean_absolute_error, greater_is_better=False),
    "hit10": make_scorer(hit10),
}


def load_train() -> tuple[pd.DataFrame, pd.Series, pd.Series]:
    df = pd.read_parquet("data/processed/train.parquet")
    return df, df[TARGET], df[GROUP]


def cv_splitter(n_splits: int = 5, seed: int = 42) -> GroupKFold:
    return GroupKFold(n_splits=n_splits, shuffle=True, random_state=seed)


def evaluate(model, X, y, groups, cv, train_score: bool = False) -> dict:
    """Кросс-валидация: среднее и стандартное отклонение метрик по блокам, время обучения."""
    t0 = time.perf_counter()
    res = cross_validate(model, X, y, groups=groups, cv=cv, scoring=SCORING,
                         return_train_score=train_score, n_jobs=1)
    out = {
        "mape": float(-res["test_mape"].mean()), "mape_std": float(res["test_mape"].std()),
        "mae": float(-res["test_mae"].mean()), "hit10": float(res["test_hit10"].mean()),
        "fit_time": float(res["fit_time"].mean()), "total_time": time.perf_counter() - t0,
        "mape_folds": [round(float(-v), 3) for v in res["test_mape"]],
    }
    if train_score:
        out["train_mape"] = float(-res["train_mape"].mean())
    return out
