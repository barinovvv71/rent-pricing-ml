"""Показатели витрины по районам и округам для следующего этапа проекта."""
import numpy as np
import pandas as pd

from src.models.pipeline import TARGET

MARKET_KEYS = ["district", "okrug"]


def market_snapshot(history, as_of):
    """Медианы за предыдущие 30 суток, включая публикации до as_of."""
    mask = history["published"].between(as_of - pd.Timedelta(days=30), as_of, inclusive="right")
    rows = history.loc[mask]
    current = {}
    for level in MARKET_KEYS:
        for location, group in rows.groupby(level, observed=True):
            current[level, location] = (len(group), float(group[TARGET].median()))
    return current


def indicators(frame, prediction, shap, current, previous, batch):
    """Расчёт сводок; размер групп хранится рядом с каждой оценкой."""
    report = frame[MARKET_KEYS + [TARGET, "repair_type"]].copy()
    report["above"] = report[TARGET].to_numpy() > prediction * 1.10
    # Распределяем разницу ставки с базовым прогнозом вдоль прямого пути
    # от базового логарифма к полному. Вклады в рублях точно складываются.
    base = np.exp(shap["base"].to_numpy())
    delta_log = shap.drop(columns="base").sum(axis=1).to_numpy()
    scale = np.divide(prediction - base, delta_log, out=base.copy(), where=np.abs(delta_log) > 1e-12)
    report["repair_rub"] = shap["repair_type"].to_numpy() * scale
    market, factors, repair = [], [], []
    for level in MARKET_KEYS:
        for location, rows in report.groupby(level, observed=True):
            key = (level, location)
            window_n, median = current[key]
            old = previous.get(key)
            change = 100 * (median / old[1] - 1) if old else None
            market.append((batch, level, location, len(rows), window_n, median, change,
                           100 * rows["above"].mean()))
            if level != "district":
                continue
            if len(rows) >= 20:
                avg = shap.loc[rows.index].drop(columns="base").abs().mean().nlargest(5)
                factors.extend((batch, location, len(rows), name, float(value))
                               for name, value in avg.items())
            repairs = rows.groupby("repair_type")["repair_rub"].agg(["size", "mean"])
            if {"дизайнерский", "косметический"} <= set(repairs.index):
                design, cosmetic = repairs.loc["дизайнерский"], repairs.loc["косметический"]
                if min(design["size"], cosmetic["size"]) >= 10:
                    repair.append((batch, location, int(design["size"]), int(cosmetic["size"]),
                                   float(design["mean"] - cosmetic["mean"])))
    return market, factors, repair
