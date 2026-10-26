from datetime import date

import pandas as pd
import pytest

from src.data.split_batches import parse_added

SCRAPE = date(2026, 6, 10)


@pytest.mark.parametrize("value, expected", [
    ("сегодня, 12:39", "2026-06-10 12:39"),
    ("вчера, 17:55", "2026-06-09 17:55"),
    ("8 июн, 14:35", "2026-06-08 14:35"),
    ("26 май, 12:31", "2026-05-26 12:31"),
    ("12 ноя, 09:00", "2025-11-12 09:00"),  # месяц позже июня -> прошлый год
])
def test_parse_added(value, expected):
    assert parse_added(value, SCRAPE) == pd.Timestamp(expected)


def test_parse_added_garbage():
    assert pd.isna(parse_added("давно", SCRAPE))
    assert pd.isna(parse_added(None, SCRAPE))


def test_parts_cover_raw_without_overlap():
    manifest = pd.read_csv("data/manifest.csv")
    raw = pd.read_csv("data/raw/moscow_rent_all.csv", sep=";", usecols=["offer_id"])
    ids = []
    for path in manifest["file"]:
        ids.extend(pd.read_csv(path, sep=";", usecols=["offer_id"])["offer_id"].tolist())
    assert len(ids) == len(raw) == manifest["rows"].sum()
    assert len(set(ids)) == len(ids)  # порции не пересекаются
    share = manifest.loc[manifest["file"].str.contains("initial"), "rows"].item() / len(raw)
    assert abs(share - 0.6) < 0.01


def test_batches_follow_time_order():
    manifest = pd.read_csv("data/manifest.csv", parse_dates=["published_from", "published_to"])
    assert (manifest["published_from"].iloc[1:].values >= manifest["published_to"].iloc[:-1].values).all()
