"""Построение рисунков практической работы № 4."""
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.validation.evaluate import OUT

FEATURE_NAMES = {
    "district_group": "Район или группа районов",
    "okrug": "Округ",
    "repair_type": "Вид ремонта",
    "area_sqm": "Общая площадь",
    "area_per_room": "Площадь на комнату",
    "metro_time_min": "Время до метро",
    "metro_band": "Интервал времени до метро",
    "building_era": "Период постройки",
    "living_area_sqm": "Жилая площадь",
    "kitchen_area_sqm": "Площадь кухни",
    "floor": "Этаж",
    "floors_total": "Этажность",
    "floor_ratio": "Доля этажа",
    "floor_position": "Положение этажа",
    "build_year": "Год постройки",
    "build_year_missing": "Год не указан",
    "has_conditioner": "Кондиционер",
    "has_dishwasher": "Посудомоечная машина",
    "in_residential_complex": "В жилом комплексе",
    "residential_complex": "Наличие жилого комплекса",
    "equipment_count": "Количество удобств",
    "house_material": "Материал дома",
    "combined_wcs_count": "Совмещённые санузлы",
    "is_studio": "Студия",
    "rooms": "Число комнат",
    "children_allowed": "Можно с детьми",
    "meters_included": "Платежи по счётчикам",
    "short_term": "Краткий срок",
    "kitchen_share": "Доля кухни",
}
BLUE = "#34678c"
ORANGE = "#b55b28"


def name(key):
    return FEATURE_NAMES.get(key, key)


def save(fig, target):
    fig.savefig(OUT / target, dpi=220, facecolor="white", bbox_inches="tight", pad_inches=.08)
    plt.close(fig)


def prepare_axes(axes):
    for ax in np.ravel(axes):
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(axis="y", alpha=.22)
        ax.set_axisbelow(True)


def diagnostics(points):
    actual, forecast = points["actual"], points["prediction"]
    error = forecast - actual
    fig, axes = plt.subplots(1, 2, figsize=(9.0, 3.25), layout="constrained")
    prepare_axes(axes)
    top = max(actual.max(), forecast.max()) * 1.03
    axes[0].scatter(actual, forecast, s=7, alpha=.26, color=BLUE, linewidth=0)
    axes[0].plot([0, top], [0, top], "--", color=ORANGE, label="Точное предсказание")
    axes[0].set(xlabel="Факт, руб./м² в месяц", ylabel="Прогноз, руб./м² в месяц",
                xlim=(0, top), ylim=(0, top))
    axes[0].legend(frameon=False, loc="upper left")
    axes[1].hist(error, bins=40, alpha=.90, color=BLUE)
    axes[1].axvline(0, color=ORANGE, linestyle="--", label="Нулевая ошибка")
    axes[1].set(xlabel="Прогноз минус факт, руб./м²", ylabel="Объявления, шт.")
    axes[1].legend(frameon=False, loc="upper left")
    save(fig, "01_diagnostics.png")


def importance(data):
    fig, axes = plt.subplots(1, 2, figsize=(9.2, 3.55), layout="constrained")
    for ax, values, field in [(axes[0], data["pfi"], "Рост MAPE, п. п."),
                              (axes[1], data["shap_global"], "Средний |SHAP|, лог. шкала")]:
        ax.spines[["top", "right"]].set_visible(False)
        chosen = list(values.items())[:7][::-1]
        ax.barh([name(k) for k, _ in chosen], [v[0] if isinstance(v, list) else v for _, v in chosen],
                xerr=[v[1] for _, v in chosen] if isinstance(chosen[0][1], list) else None,
                color=BLUE, alpha=.92, error_kw={"elinewidth": .8, "capsize": 2})
        ax.set_xlabel(field)
        ax.grid(axis="x", alpha=.20)
        ax.set_axisbelow(True)
    save(fig, "02_importance.png")


def dependence(data):
    fig, axes = plt.subplots(1, 3, figsize=(10.2, 3.2), layout="constrained")
    prepare_axes(axes)
    for ax, (feature, points) in zip(axes, data.items()):
        x, y = zip(*points)
        if feature == "area_sqm":
            ax.plot(x, y, "o-", color=BLUE, markersize=4)
            ax.set_xlabel("Общая площадь, м²")
            ax.set_ylabel("Средний прогноз, руб./м² в месяц")
        else:
            labels = [str(label).removeprefix("р-н ") for label in x]
            ax.barh(labels[::-1], y[::-1], color=BLUE)
            ax.set_xlabel("Средний прогноз, руб./м² в месяц", fontsize=8)
            ax.set_title(name(feature), fontsize=9)
    save(fig, "03_dependence.png")


def monitoring(data, test_mape, limits):
    fig, axes = plt.subplots(1, 2, figsize=(9.0, 3.5), layout="constrained")
    prepare_axes(axes)
    x = np.arange(1, len(data) + 1)
    axes[0].plot(x, [b["mape"] for b in data], "o-", color=BLUE, label="MAPE порции")
    axes[0].axhline(test_mape, ls=":", color="#555555", label="MAPE теста")
    axes[0].axhline(min(limits["mape"], test_mape + limits["max_batch_increase"]), ls="--",
                     color=ORANGE, label="Порог для порций")
    axes[0].set(ylabel="MAPE, %", xlabel="Порция", xticks=x)
    axes[0].legend(frameon=False, fontsize=8)
    for column in data[0]["psi"]:
        axes[1].plot(x, [b["psi"][column] for b in data], marker="o", label=name(column))
    axes[1].axhline(.25, ls="--", color="#595959", label="PSI = 0,25")
    axes[1].set(ylabel="Индекс PSI", xlabel="Порция", xticks=x, ylim=(0, None))
    axes[1].legend(frameon=False, fontsize=8)
    save(fig, "04_batches.png")


def main():
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9.5})
    summary = json.loads((OUT / "summary.json").read_text())
    diagnostics(pd.read_csv(OUT / "diagnostic_points.csv"))
    importance(summary["explain"])
    dependence(summary["explain"]["partial"])
    monitoring(summary["batches"], summary["metrics"]["v1"]["mape"], summary["limits"])


if __name__ == "__main__":
    main()
