"""Проверки пайплайна подготовки данных (ПР № 3): повторяемость, идемпотентность, защита от утечек."""

import numpy as np
import pandas as pd
import pytest
from sklearn.linear_model import Ridge

from src.features.build import LEAK_PII_SERVICE, add_features, frame_hash, prepare_file
from src.models.pipeline import columns, make_pipeline

BATCH = "data/incoming/batch_01.csv"


@pytest.fixture(scope="module")
def batch() -> pd.DataFrame:
    return prepare_file(BATCH, save=False)


def test_two_runs_identical(batch):
    """Два запуска на одних данных дают одинаковую таблицу признаков (N-03)."""
    again = prepare_file(BATCH, save=False)
    assert frame_hash(batch) == frame_hash(again)


def test_add_features_idempotent(batch):
    pd.testing.assert_frame_equal(add_features(batch), batch)


def test_no_leakage_or_personal_data(batch):
    assert not set(LEAK_PII_SERVICE) & set(batch.columns)


def test_all_model_columns_present(batch):
    cols = columns("extended")
    needed = cols["num"] + cols["bin"] + cols["cat"] + ["build_year", "okrug", "ppm", "house"]
    assert not set(needed) - set(batch.columns)


def test_unknown_category_does_not_break_prediction():
    """Новая категория в порции (handle_unknown='ignore') не приводит к ошибке."""
    train = pd.read_parquet("data/processed/train.parquet").head(2000)
    model = make_pipeline(Ridge(alpha=1.0)).fit(train, train["ppm"])
    sample = train.head(5).copy()
    sample["district_group"] = "несуществующий район"
    sample["house_material"] = "деревянный"
    pred = model.predict(sample)
    assert np.isfinite(pred).all() and (pred > 0).all()
