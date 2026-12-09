"""Подготовка данных и признаков: реализация пайплайна из практической работы № 2 (таблицы 9 и 10).

Одна команда превращает любой файл (исходную часть или порцию) в таблицу, готовую для модели:

    python -m src.features.build data/incoming/batch_01.csv     # порция -> data/processed/batch_01.parquet
    python -m src.features.build --fit                          # исходная часть: разбиение и оценка параметров

В режиме --fit исходная часть делится на обучающую и тестовую выборки, по обучающей оцениваются
параметры очистки (data/processed/preprocess_params.json). При обработке порции параметры только читаются.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd
import yaml
from sklearn.model_selection import StratifiedGroupKFold

from src.data.reference import district_to_okrug
from src.data.split_batches import parse_added

OUT_DIR = Path("data/processed")
PARAMS_PATH = OUT_DIR / "preprocess_params.json"
QUALITY_DIR = Path("reports/quality")

# Q-01: обязательные столбцы порции
REQUIRED_COLUMNS = ["offer_id", "price_rub", "area_sqm", "rooms", "floor", "floors_total", "district",
                    "metro_time_min", "added", "detail_features"]
# столбцы с утечкой целевой переменной, персональные данные и служебные поля (таблица 3 ПР № 2)
LEAK_PII_SERVICE = ["deposit_rub", "prepay_months", "price_formatted", "description", "author", "author_type",
                    "url", "image_urls", "image_paths", "images_count", "details_fetched", "deal_type",
                    "utilities_included", "detail_features", "added", "address", "metro", "repair"]
# столбцы-кандидаты для правила «доля пропусков > 70 %»
RAW_FEATURE_COLUMNS = ["rooms", "area_sqm", "floor", "floors_total", "metro_time_min", "residential_complex",
                       "repair_type", "ceiling_height_m", "build_year", "house_material", "heating_type",
                       "parking_type", "kitchen_area_sqm", "living_area_sqm", "loggias_count", "balconies_count",
                       "combined_wcs_count", "separate_wcs_count", "pets_allowed", "children_allowed",
                       "passenger_lifts_count", "title"]
CATEGORICAL_RAW = ["repair_type", "house_material"]
REPAIR_RU = {"design": "дизайнерский", "euro": "евроремонт", "cosmetic": "косметический", "no": "без ремонта"}
MATERIAL_RU = {"монолитно кирпичный": "монолитно-кирпичный", "монолит-кирпич": "монолитно-кирпичный"}
NOT_SET = "не указано"
OTHER = "прочее"


def load_params() -> dict:
    with open("params.yaml", encoding="utf-8") as f:
        return yaml.safe_load(f)


# ---------------------------------------------------------------- загрузка
def parse_details(raw: object) -> dict:
    """Разбор JSON detail_features: условия аренды и оснащение квартиры (признаки таблицы 10 ПР № 2)."""
    try:
        d = json.loads(raw) if isinstance(raw, str) else {}
    except json.JSONDecodeError:
        d = {}
    utilities = str(d.get("Оплата ЖКХ", ""))
    term = d.get("Срок аренды")
    equipment = str(d.get("В квартире есть", "")).lower()
    items = [x.strip() for x in equipment.split(",") if x.strip()]
    return {
        "meters_included": 1.0 if "счётчики включены" in utilities else (0.0 if utilities else np.nan),
        "short_term": 1.0 if term == "Несколько месяцев" else (0.0 if term else np.nan),
        "equipment_count": float(len(items)) if items else np.nan,
        "has_conditioner": float("кондиционер" in equipment) if items else np.nan,
        "has_dishwasher": float("посудомоечная" in equipment) if items else np.nan,
    }


def load(path: str | Path) -> pd.DataFrame:
    """Шаг «Загрузка»: чтение файла, проверка схемы (Q-01), приведение типов, разбор detail_features."""
    df = pd.read_csv(path, sep=";", low_memory=False)
    missing = [c for c in REQUIRED_COLUMNS if c not in df.columns]
    if missing:
        raise ValueError(f"Q-01: в файле {path} нет обязательных столбцов {missing}, порция не обрабатывается")
    for c in ["price_rub", "area_sqm", "rooms", "floor", "floors_total", "metro_time_min", "build_year",
              "kitchen_area_sqm", "living_area_sqm", "combined_wcs_count"]:
        if c in df.columns:
            df[c] = pd.to_numeric(df[c], errors="coerce")
    details = pd.DataFrame([parse_details(v) for v in df["detail_features"]], index=df.index)
    return pd.concat([df, details], axis=1)


# ---------------------------------------------------------------- проверка качества
def house_key(address: pd.Series) -> pd.Series:
    """Ключ дома для группового разбиения: адрес без страны и города, в нижнем регистре."""
    a = address.fillna("").str.lower().str.replace("ё", "е")
    a = a.str.replace(r"^россия,\s*", "", regex=True).str.replace(r"^москва,\s*", "", regex=True)
    return a.str.replace(r"\s+", " ", regex=True).str.strip()


def quality_report(df: pd.DataFrame, fp: dict, ppm_bounds: list[float] | None) -> dict:
    """Шаг «Проверка качества»: число нарушений требований Q-02…Q-08 (Q-01 проверяется при загрузке)."""
    ppm = df["price_rub"] / df["area_sqm"]
    year_now = date.today().year
    rep = {
        "rows": int(len(df)),
        "Q-02_duplicate_offer_id": int(df["offer_id"].duplicated().sum()),
        "Q-02_duplicate_flat": int(df.duplicated(["address", "area_sqm", "floor", "rooms"]).sum()),
        "Q-03_price_out_of_range": int((~df["price_rub"].between(fp["price_min"], fp["price_max"])).sum()),
        "Q-04_area_out_of_range": int((~df["area_sqm"].between(fp["min_area"], fp["max_area"])).sum()),
        "Q-06_floor_invalid": int((~((df["floor"] >= 1) & (df["floor"] <= df["floors_total"])
                                     & (df["floors_total"] <= fp["max_floors"]))).sum()),
        "Q-07_build_year_invalid": int((df["build_year"].notna()
                                        & ~df["build_year"].between(fp["min_build_year"], year_now)).sum()),
        "Q-07_kitchen_living_gt_area": int(((df["kitchen_area_sqm"] + df["living_area_sqm"])
                                            > df["area_sqm"]).sum()),
        "Q-08_district_unknown": int(df["district"].map(district_to_okrug).isna().sum()),
    }
    if ppm_bounds is not None:
        rep["Q-05_ppm_out_of_bounds"] = int((~ppm.between(*ppm_bounds)).sum())
    return rep


# ---------------------------------------------------------------- очистка без параметров
def clean_base(df: pd.DataFrame, fp: dict, scrape: date, *, require_price=True) -> tuple[pd.DataFrame, dict]:
    """Шаги очистки, не требующие оценки параметров: повторы, диапазоны Q-03/Q-04/Q-06/Q-07,
    студии, пропуски категорий, нормализация написания, округ, удаление утечек и персональных данных."""
    log = {"rows_in": int(len(df))}
    d = df.copy()
    # Q-02: остается самое свежее объявление
    d["published"] = d["added"].map(lambda v: parse_added(v, scrape))
    d = d.sort_values(["published", "offer_id"], kind="mergesort")
    n = len(d)
    d = d.drop_duplicates("offer_id", keep="last")
    d = d.drop_duplicates(["address", "area_sqm", "floor", "rooms"], keep="last")
    log["removed_duplicates"] = n - len(d)
    # Q-03, Q-04, Q-06: запись исключается
    n = len(d)
    ok = (d["area_sqm"].between(fp["min_area"], fp["max_area"])
          & (d["floor"] >= 1) & (d["floor"] <= d["floors_total"]) & (d["floors_total"] <= fp["max_floors"]))
    if require_price:
        ok &= d["price_rub"].between(fp["price_min"], fp["price_max"])
    d = d[ok].copy()
    log["removed_ranges"] = n - len(d)
    # Q-07: значение заменяется пропуском
    bad_year = d["build_year"].notna() & ~d["build_year"].between(fp["min_build_year"], date.today().year)
    d.loc[bad_year, "build_year"] = np.nan
    bad_area = (d["kitchen_area_sqm"] + d["living_area_sqm"]) > d["area_sqm"]
    d.loc[bad_area, ["kitchen_area_sqm", "living_area_sqm"]] = np.nan
    log["q07_values_cleared"] = int(bad_year.sum() + bad_area.sum())
    # пропуски: пустое число комнат и слово «студия» в описании -> 0 комнат
    studio = d["rooms"].isna() & d["description"].str.contains("студи", case=False, na=False)
    d.loc[studio, "rooms"] = 0
    log["studios_restored"] = int(studio.sum())
    # нормализация категорий
    d["repair_type"] = d["repair_type"].map(REPAIR_RU).fillna(NOT_SET)
    material = d["house_material"].str.lower().str.strip()
    d["house_material"] = material.replace(MATERIAL_RU).fillna(NOT_SET)
    d["children_allowed"] = (d["children_allowed"].astype(str) == "True").astype(float)
    # Q-08: район -> округ
    d["okrug"] = d["district"].map(district_to_okrug).fillna("не определен")
    d["house"] = house_key(d["address"])
    d["ppm"] = d["price_rub"] / d["area_sqm"]
    d = d.drop(columns=[c for c in LEAK_PII_SERVICE if c in d.columns])
    log["rows_out"] = int(len(d))
    return d, log


# ---------------------------------------------------------------- параметры (только при обучении)
def fit_params(train: pd.DataFrame, fp: dict) -> dict:
    """Шаг «Оценка параметров»: выполняется один раз по обучающей выборке, результат сохраняется."""
    lo, hi = train["ppm"].quantile([fp["ppm_low_q"], fp["ppm_high_q"]])
    counts = train["district"].value_counts()
    categories = {}
    for c in CATEGORICAL_RAW:
        share = train[c].value_counts(normalize=True)
        categories[c] = sorted(share[share >= fp["rare_share"]].index.tolist())
    missing = train[[c for c in RAW_FEATURE_COLUMNS if c in train.columns]].isna().mean()
    return {
        "ppm_bounds": [round(float(lo), 1), round(float(hi), 1)],
        "districts": sorted(counts[counts >= fp["min_district_size"]].index.tolist()),
        "categories": categories,
        "drop_columns": sorted(missing[missing > fp["max_missing_share"]].index.tolist()),
        "train_rows": int(len(train)),
    }


def apply_params(df: pd.DataFrame, params: dict) -> tuple[pd.DataFrame, dict]:
    """Шаги, использующие сохраненные параметры: фильтр ставки (Q-05, если цена известна),
    районы с малым числом объявлений -> «прочие районы округа», редкие категории -> «прочее»,
    удаление почти пустых столбцов."""
    d = df.copy()
    log = {}
    if d["price_rub"].notna().all():
        n = len(d)
        d = d[d["ppm"].between(*params["ppm_bounds"])].copy()
        log["removed_ppm"] = n - len(d)
    known = d["district"].isin(params["districts"])
    d["district_group"] = d["district"].where(known, "прочие районы " + d["okrug"])
    for c, allowed in params["categories"].items():
        d[c] = d[c].where(d[c].isin(allowed), OTHER)
    d = d.drop(columns=[c for c in params["drop_columns"] if c in d.columns])
    log["rows_out"] = int(len(d))
    return d, log


# ---------------------------------------------------------------- новые признаки (таблица 10 ПР № 2)
def add_features(df: pd.DataFrame) -> pd.DataFrame:
    """Расчет новых признаков. Функция не имеет параметров и идемпотентна: повторный вызов
    пересчитывает те же столбцы из исходных, поэтому ее можно ставить первым шагом Pipeline."""
    d = df.copy()
    rooms, floor, total = d["rooms"], d["floor"], d["floors_total"]
    d["is_studio"] = (rooms == 0).astype(float)
    d["area_per_room"] = d["area_sqm"] / rooms.clip(lower=1)
    d["kitchen_share"] = d["kitchen_area_sqm"] / d["area_sqm"]
    d["floor_ratio"] = floor / total
    d["floor_position"] = np.select([floor == 1, floor == total], ["первый", "последний"], "средний")
    era = pd.cut(d["build_year"], [0, 1957, 1990, 2009, 2100],
                 labels=["до 1958", "1958–1990", "1991–2009", "с 2010"])
    d["building_era"] = era.astype(object).where(era.notna(), "не указан")
    band = pd.cut(d["metro_time_min"], [-1, 5, 10, 15, 10_000], labels=["до 5", "6–10", "11–15", "более 15"])
    d["metro_band"] = band.astype(object).where(band.notna(), NOT_SET)
    d["in_residential_complex"] = d["residential_complex"].notna().astype(float)
    return d


# ---------------------------------------------------------------- разбиение исходной части
def split_train_test(df: pd.DataFrame, test_share: float, seed: int) -> tuple[np.ndarray, np.ndarray]:
    """Отложенная выборка ~20 % со стратификацией по округу; дом целиком попадает в одну выборку."""
    sgkf = StratifiedGroupKFold(n_splits=round(1 / test_share), shuffle=True, random_state=seed)
    train_idx, test_idx = next(sgkf.split(df, df["okrug"], groups=df["house"]))
    return train_idx, test_idx


def frame_hash(df: pd.DataFrame) -> str:
    """Контрольная сумма таблицы (для проверки повторяемости)."""
    h = pd.util.hash_pandas_object(df, index=True).values
    return hashlib.sha256(h.tobytes()).hexdigest()


def _save(df: pd.DataFrame, name: str) -> Path:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    out = OUT_DIR / f"{name}.parquet"
    df.reset_index(drop=True).to_parquet(out, index=False)
    return out


def _save_quality(rep: dict, name: str) -> None:
    QUALITY_DIR.mkdir(parents=True, exist_ok=True)
    with open(QUALITY_DIR / f"{name}.json", "w", encoding="utf-8") as f:
        json.dump(rep, f, ensure_ascii=False, indent=2)


# ---------------------------------------------------------------- точки входа
def prepare_training() -> dict:
    """Исходная часть: загрузка, проверка, очистка, разбиение, оценка параметров, признаки."""
    p = load_params()
    fp, mp = p["features"], p["model"]
    scrape = date.fromisoformat(p["split"]["scrape_date"])
    raw = load("data/initial/initial.csv")
    quality = quality_report(raw, fp, None)
    df, log_base = clean_base(raw, fp, scrape)
    train_idx, test_idx = split_train_test(df, mp["test_share"], mp["seed"])
    train, test = df.iloc[train_idx], df.iloc[test_idx]
    params = fit_params(train, fp)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    with open(PARAMS_PATH, "w", encoding="utf-8") as f:
        json.dump(params, f, ensure_ascii=False, indent=2)
    train, log_train = apply_params(train, params)
    test, log_test = apply_params(test, params)
    train, test = add_features(train), add_features(test)
    _save(train, "train")
    _save(test, "test")
    quality["Q-05_ppm_out_of_bounds_train"] = log_train.get("removed_ppm", 0)
    _save_quality(quality, "initial")
    summary = {"quality": quality, "clean_base": log_base, "train": log_train, "test": log_test,
               "train_rows": len(train), "test_rows": len(test),
               "train_houses": int(train["house"].nunique()), "test_houses": int(test["house"].nunique()),
               "common_houses": int(len(set(train["house"]) & set(test["house"]))),
               "ppm_bounds": params["ppm_bounds"], "districts_kept": len(params["districts"]),
               "drop_columns": params["drop_columns"], "categories": params["categories"],
               "okrug_share_train": train["okrug"].value_counts(normalize=True).round(3).to_dict(),
               "okrug_share_test": test["okrug"].value_counts(normalize=True).round(3).to_dict(),
               "hash_train": frame_hash(train), "hash_test": frame_hash(test)}
    with open("reports/prepare_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)
    return summary


def prepare_file(path: str | Path, save: bool = True) -> pd.DataFrame:
    """Любой файл (исходная часть или порция) -> таблица признаков по сохраненным параметрам."""
    p = load_params()
    fp = p["features"]
    scrape = date.fromisoformat(p["split"]["scrape_date"])
    with open(PARAMS_PATH, encoding="utf-8") as f:
        params = json.load(f)
    raw = load(path)
    quality = quality_report(raw, fp, params["ppm_bounds"])
    df, _ = clean_base(raw, fp, scrape)
    df, _ = apply_params(df, params)
    df = add_features(df).reset_index(drop=True)
    if save:
        name = re.sub(r"\.csv$", "", Path(path).name)
        _save_quality(quality, name)
        _save(df, name)
    return df


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("files", nargs="*", help="CSV-файлы порций")
    ap.add_argument("--fit", action="store_true", help="подготовить исходную часть и оценить параметры")
    args = ap.parse_args()
    if args.fit:
        s = prepare_training()
        print(json.dumps({k: s[k] for k in ["train_rows", "test_rows", "common_houses", "ppm_bounds"]},
                         ensure_ascii=False))
    for f in args.files:
        df = prepare_file(f)
        print(f"{f}: {len(df)} строк, хеш {frame_hash(df)[:16]}")


if __name__ == "__main__":
    main()
