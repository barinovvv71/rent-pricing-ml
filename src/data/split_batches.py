"""Деление исходной выгрузки на базовую часть и порции «новых» данных.

Объявления упорядочиваются по дате публикации или обновления (поле added).
Первые 60 % записей образуют исходную часть (data/initial/initial.csv), остальные
делятся на n_batches последовательных порций (data/incoming/batch_XX.csv).
Строки переносятся без изменений: исходный файл в data/raw не трогаем.

Запуск: python -m src.data.split_batches  (или dvc repro split)
"""

from __future__ import annotations

import hashlib
import re
from datetime import date, datetime, timedelta
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

MONTHS = {"янв": 1, "фев": 2, "мар": 3, "апр": 4, "май": 5, "мая": 5, "июн": 6,
          "июл": 7, "авг": 8, "сен": 9, "окт": 10, "ноя": 11, "дек": 12}
ADDED_RE = re.compile(r"^\s*(?:(сегодня|вчера)|(\d{1,2})\s+([а-я]+))\s*,\s*(\d{1,2}):(\d{2})")


def parse_added(value: object, scrape: date) -> pd.Timestamp:
    """'8 июн, 14:35' / 'вчера, 17:55' -> Timestamp. Месяцы позже месяца выгрузки относим к прошлому году."""
    if not isinstance(value, str):
        return pd.NaT
    m = ADDED_RE.match(value)
    if not m:
        return pd.NaT
    rel, day, mon, hh, mm = m.groups()
    if rel:
        d = scrape - timedelta(days=1 if rel == "вчера" else 0)
    else:
        month = MONTHS.get(mon[:3])
        if month is None:
            return pd.NaT
        year = scrape.year if month <= scrape.month else scrape.year - 1
        d = date(year, month, int(day))
    return pd.Timestamp(datetime(d.year, d.month, d.day, int(hh), int(mm)))


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main() -> None:
    params = yaml.safe_load(open("params.yaml", encoding="utf-8"))
    p_data, p_split = params["data"], params["split"]
    raw_path = Path(p_data["raw_path"])
    df = pd.read_csv(raw_path, sep=p_data["sep"], dtype=str, keep_default_na=False)

    scrape = date.fromisoformat(p_split["scrape_date"])
    published = df["added"].map(lambda v: parse_added(v, scrape))
    if published.notna().mean() > 0.95:
        # сортировка по времени; при равном времени — по offer_id, чтобы порядок был однозначным
        order = (pd.DataFrame({"t": published, "id": df["offer_id"].astype(np.int64)})
                 .sort_values(["t", "id"], na_position="first").index)
        mode = "time"
    else:
        order = np.random.default_rng(p_split["seed"]).permutation(len(df))
        mode = "random"
    df, published = df.loc[order].reset_index(drop=True), published.loc[order].reset_index(drop=True)

    n_initial = int(round(len(df) * p_split["initial_share"]))
    parts = {"data/initial/initial.csv": (0, n_initial)}
    bounds = np.linspace(n_initial, len(df), p_split["n_batches"] + 1).round().astype(int)
    for i in range(p_split["n_batches"]):
        parts[f"data/incoming/batch_{i + 1:02d}.csv"] = (bounds[i], bounds[i + 1])

    manifest = []
    for path, (lo, hi) in parts.items():
        out = Path(path)
        out.parent.mkdir(parents=True, exist_ok=True)
        df.iloc[lo:hi].to_csv(out, sep=p_data["sep"], index=False)
        manifest.append({
            "file": path, "rows": hi - lo,
            "published_from": published.iloc[lo:hi].min(), "published_to": published.iloc[lo:hi].max(),
            "sha256": sha256(out), "source": f"{raw_path.as_posix()} (Kaggle: beldmian/moscow-rent-cian-with-images)",
            "split_mode": mode,
        })
    pd.DataFrame(manifest).to_csv("data/manifest.csv", index=False)
    for m in manifest:
        print(f"{m['file']:<32} {m['rows']:>6}  {m['published_from']} .. {m['published_to']}")


if __name__ == "__main__":
    main()
