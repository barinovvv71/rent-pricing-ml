"""Проверки новой порции по требованиям ПР № 2."""
from datetime import date
from pathlib import Path

import pandas as pd

from src.features.build import (
    add_features, apply_params, clean_base, house_key, load, quality_report,
)

FLAT_FIELDS = ["address", "area_sqm", "floor", "rooms"]
PIPELINE_FIELDS = (
    "address", "description", "build_year", "kitchen_area_sqm", "living_area_sqm",
    "repair_type", "house_material", "children_allowed", "residential_complex",
    "combined_wcs_count",
)


def flat_keys(frame):
    """Пустой адрес не позволяет отождествить две квартиры."""
    keys = frame[FLAT_FIELDS].copy()
    keys["address"] = house_key(keys["address"].astype("string"))
    keys[FLAT_FIELDS[1:]] = keys[FLAT_FIELDS[1:]].astype("float64")
    return pd.util.hash_pandas_object(keys, index=False).astype("UInt64").where(keys["address"].ne(""))


def assess_file(path, config, transform, seen_ids=None, seen_flats=None):
    """Проверить и очистить файл. Отчёт не содержит исходных персональных данных."""
    path = Path(path)
    try:
        raw = load(path)
    except (pd.errors.EmptyDataError, pd.errors.ParserError):
        return {"status": "rejected", "Q-01": "файл пуст или имеет неверный формат CSV"}, None
    except ValueError as exc:
        if not str(exc).startswith("Q-01:"):
            raise
        return {"status": "rejected", "Q-01": str(exc)}, None

    missing = sorted(set(PIPELINE_FIELDS) - set(raw))
    if missing:
        return {"status": "rejected", "Q-01": "нет полей пайплайна: " + ", ".join(missing)}, None
    for name in ("address", "description", "house_material"):
        raw[name] = raw[name].astype("string")

    rules = config["features"]
    report = quality_report(raw, rules, transform["ppm_bounds"])
    ids = pd.to_numeric(raw["offer_id"], errors="coerce")
    empty_id = ids.isna() | ids.le(0) | ids.mod(1).ne(0)
    fraction_price = raw["price_rub"].notna() & raw["price_rub"].mod(1).ne(0)
    report["Q-02_invalid_offer_id"] = int(empty_id.sum())
    report["Q-03_noninteger_price"] = int(fraction_price.sum())
    flats = flat_keys(raw)
    repeated_id = ids.isin(seen_ids if seen_ids is not None else set())
    repeated_flat = flats.isin(seen_flats if seen_flats is not None else set())
    historical = repeated_id | repeated_flat
    report["Q-02_historical"] = int(historical.sum())
    before = len(raw)
    valid = raw.loc[~(empty_id | fraction_price | historical)].copy()
    clean, clean_log = clean_base(valid, rules, date.fromisoformat(config["split"]["scrape_date"]))
    prepared, bound_log = apply_params(clean, transform)
    prepared = add_features(prepared).reset_index(drop=True)
    # Дополняем историю принятыми объектами. Дубли внутри файла уже удалены.
    accepted = valid["offer_id"].isin(prepared["offer_id"])
    if seen_ids is not None:
        seen_ids.update(pd.to_numeric(valid.loc[accepted, "offer_id"]).astype("int64"))
    if seen_flats is not None:
        seen_flats.update(flat_keys(valid.loc[accepted]).dropna())
    warnings = []
    repeats = historical | (ids.duplicated() & ~empty_id)
    repeats |= flats.duplicated(keep="last") & flats.notna()
    for flag, count, limit in [
        ("Q-02", int(repeats.sum()), 0.20),
        ("Q-05", report["Q-05_ppm_out_of_bounds"], 0.05),
        ("Q-08", report["Q-08_district_unknown"], 0.02),
    ]:
        if before and count / before > limit:
            warnings.append(flag)
    report.update({
        "status": "accepted" if len(prepared) else "rejected",
        "warnings": warnings,
        "rows_out": len(prepared),
        "excluded": before - len(prepared),
        "removed_duplicates_current": clean_log["removed_duplicates"],
        "removed_ranges": clean_log["removed_ranges"],
        "removed_ppm": bound_log["removed_ppm"],
    })
    return report, prepared
