"""Предметный разведочный анализ исходной части данных (data/initial/initial.csv).

Результаты:
  reports/figures/eda/*.png  — графики для отчета;
  reports/eda_summary.json   — числовые итоги: качество данных, утечки, проверка гипотез.

Запуск: python -m src.eda.run_eda  (или dvc repro eda)
"""

from __future__ import annotations

import json
import re
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import yaml  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402
from scipy import stats  # noqa: E402

from src.data.reference import CENTER_OKRUG, district_to_okrug  # noqa: E402

FIG_DIR = Path("reports/figures/eda")
SERIES = "#2a78d6"      # основной цвет одиночного ряда
ACCENT = "#eb6834"      # второй полюс для расходящейся шкалы
INK, INK2, GRID = "#0b0b0b", "#52514e", "#d9d8d4"
OKRUG_ORDER = ["ЦАО", "ЗАО", "САО", "СЗАО", "ЮЗАО", "СВАО", "ЮАО", "ВАО", "ЮВАО", "ЗелАО", "НАО", "ТАО"]
REPAIR_RU = {"design": "дизайнерский", "euro": "евроремонт", "cosmetic": "косметический", "no": "без ремонта"}

plt.rcParams.update({
    "font.family": "Arial", "font.size": 10, "axes.edgecolor": INK2, "axes.labelcolor": INK,
    "xtick.color": INK2, "ytick.color": INK2, "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6, "axes.axisbelow": True,
    "figure.dpi": 100, "savefig.dpi": 200, "savefig.bbox": "tight",
})


# ---------------------------------------------------------------- загрузка и разбор
def parse_details(raw: object) -> dict:
    """Достает из JSON detail_features условия аренды и оснащение квартиры."""
    try:
        d = json.loads(raw) if isinstance(raw, str) else {}
    except json.JSONDecodeError:
        d = {}
    utilities = str(d.get("Оплата ЖКХ", ""))
    equipment = str(d.get("В квартире есть", "")).lower()
    items = [x.strip() for x in equipment.split(",") if x.strip()]
    return {
        "meters_included": 1.0 if "счётчики включены" in utilities else (0.0 if utilities else np.nan),
        "short_term": 1.0 if d.get("Срок аренды") == "Несколько месяцев" else (0.0 if d.get("Срок аренды") else np.nan),
        "equipment_count": float(len(items)) if items else np.nan,
        "has_conditioner": float("кондиционер" in equipment) if items else np.nan,
        "has_dishwasher": float("посудомоечная" in equipment) if items else np.nan,
        "window_view": d.get("Вид из окон"),
    }


def load(path: str) -> pd.DataFrame:
    df = pd.read_csv(path, sep=";", low_memory=False)
    df["ppm"] = df["price_rub"] / df["area_sqm"]
    df["okrug"] = df["district"].map(district_to_okrug)
    details = pd.DataFrame(df["detail_features"].map(parse_details).tolist(), index=df.index)
    return pd.concat([df, details], axis=1)


def clean_for_analysis(df: pd.DataFrame, p: dict) -> tuple[pd.DataFrame, dict]:
    """Минимальная очистка для проверки гипотез; те же правила потом войдут в пайплайн."""
    log = {"rows_before": len(df)}
    d = df[df["area_sqm"].between(p["min_area"], p["max_area"])]
    log["removed_area"] = len(df) - len(d)
    lo, hi = d["ppm"].quantile([p["ppm_low_q"], p["ppm_high_q"]])
    log["ppm_bounds"] = [round(float(lo)), round(float(hi))]
    before = len(d)
    d = d[d["ppm"].between(lo, hi)]
    log["removed_ppm"] = before - len(d)
    before = len(d)
    d = d.drop_duplicates(["address", "area_sqm", "floor", "rooms"])
    log["removed_duplicates"] = before - len(d)
    log["rows_after"] = len(d)
    return d.copy(), log


# ---------------------------------------------------------------- графики
def save(fig, name: str) -> None:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIG_DIR / name, facecolor="white")
    plt.close(fig)


def fig_target(df: pd.DataFrame) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.4))
    clip = df["ppm"].quantile(0.995)
    axes[0].hist(df.loc[df["ppm"] <= clip, "ppm"], bins=60, color=SERIES, edgecolor="white", linewidth=0.4)
    axes[0].axvline(df["ppm"].median(), color=INK, linewidth=1, linestyle="--")
    axes[0].text(df["ppm"].median() * 1.04, axes[0].get_ylim()[1] * 0.9,
                 f"медиана {df['ppm'].median():,.0f}".replace(",", " "), color=INK, fontsize=9)
    axes[0].set(title="а) ставка, руб./м² в месяц", xlabel="руб./м²", ylabel="число объявлений")
    axes[1].hist(np.log(df["ppm"]), bins=60, color=SERIES, edgecolor="white", linewidth=0.4)
    axes[1].set(title="б) натуральный логарифм ставки", xlabel="ln(руб./м²)", ylabel="число объявлений")
    for ax in axes:
        ax.title.set_fontsize(10)
    save(fig, "01_target_distribution.png")


def fig_missing(df: pd.DataFrame, cols: list[str]) -> None:
    share = df[cols].isna().mean().sort_values()
    share = share[share > 0]
    fig, ax = plt.subplots(figsize=(8, 0.28 * len(share) + 0.8))
    ax.barh(share.index, share.values * 100, color=SERIES, height=0.65)
    for y, v in enumerate(share.values * 100):
        ax.text(v + 1, y, f"{v:.1f} %", va="center", fontsize=8, color=INK2)
    ax.axvline(70, color=INK, linewidth=0.8, linestyle=":")
    ax.text(70.5, -0.9, "порог исключения 70 %", fontsize=8, color=INK)
    ax.set(xlabel="доля пропусков, %", xlim=(0, 112))
    ax.grid(axis="y", visible=False)
    save(fig, "02_missing_share.png")


def fig_okrug(df: pd.DataFrame) -> None:
    order = df.groupby("okrug")["ppm"].median().sort_values(ascending=False).index.tolist()
    data = [df.loc[df["okrug"] == o, "ppm"].values for o in order]
    fig, ax = plt.subplots(figsize=(9, 3.8))
    labels = [f"{o}\nn={len(v)}" for o, v in zip(order, data)]
    ax.boxplot(data, tick_labels=labels, showfliers=False, widths=0.55, patch_artist=True,
               boxprops=dict(facecolor="#d6e6f8", edgecolor=SERIES), medianprops=dict(color=INK, linewidth=1.4),
               whiskerprops=dict(color=INK2), capprops=dict(color=INK2))
    ax.tick_params(axis="x", labelsize=8.5)
    ax.set(ylabel="руб./м² в месяц")
    ax.grid(axis="x", visible=False)
    save(fig, "03_ppm_by_okrug.png")


def _median_bars(ax, labels, values, counts, title):
    ax.bar(labels, values, color=SERIES, width=0.6)
    for x, (v, n) in enumerate(zip(values, counts)):
        ax.text(x, v + 25, f"{v:,.0f}".replace(",", " "), ha="center", fontsize=8, color=INK)
        ax.text(x, 60, f"n={n}", ha="center", fontsize=7, color="white")
    ax.set_title(title, fontsize=10)
    ax.set_ylabel("медиана, руб./м²")
    ax.grid(axis="x", visible=False)
    ax.tick_params(axis="x", labelsize=8)


def fig_hypotheses(df: pd.DataFrame) -> None:
    fig, axes = plt.subplots(2, 2, figsize=(9, 6.6))
    g = df.groupby(pd.cut(df["metro_time_min"], [0, 5, 10, 15, 60], labels=["до 5", "6–10", "11–15", "более 15"]),
                   observed=True)["ppm"]
    _median_bars(axes[0, 0], g.median().index.astype(str), g.median().values, g.size().values,
                 "а) время до метро, мин")
    r = df[df["repair_type"].isin(["cosmetic", "euro", "design"])]
    g = r.groupby("repair_type")["ppm"]
    order = ["cosmetic", "euro", "design"]
    _median_bars(axes[0, 1], [REPAIR_RU[k] for k in order], g.median()[order].values, g.size()[order].values,
                 "б) тип ремонта")
    rooms = df["rooms"].fillna(0).clip(upper=4).map({0: "студия", 1: "1", 2: "2", 3: "3", 4: "4+"})
    g = df.groupby(rooms)["ppm"]
    order = ["студия", "1", "2", "3", "4+"]
    _median_bars(axes[1, 0], order, g.median()[order].values, g.size()[order].values, "в) число комнат")
    era = pd.cut(df["build_year"], [0, 1957, 1990, 2009, 2030],
                 labels=["до 1958", "1958–1990", "1991–2009", "2010 и новее"])
    g = df.groupby(era, observed=True)["ppm"]
    _median_bars(axes[1, 1], g.median().index.astype(str), g.median().values, g.size().values,
                 "г) год постройки дома")
    fig.tight_layout(h_pad=2.2)
    save(fig, "04_hypotheses.png")


def fig_corr(df: pd.DataFrame, cols: dict[str, str]) -> pd.DataFrame:
    corr = df[list(cols)].corr(method="spearman").rename(index=cols, columns=cols)
    cmap = LinearSegmentedColormap.from_list("div", [SERIES, "#ececea", ACCENT])
    fig, ax = plt.subplots(figsize=(8.6, 7.2))
    im = ax.imshow(corr.values, cmap=cmap, vmin=-1, vmax=1)
    ax.set_xticks(range(len(corr)), corr.columns, rotation=45, ha="right", fontsize=8.5)
    ax.set_yticks(range(len(corr)), corr.index, fontsize=8.5)
    ax.grid(False)
    for i in range(len(corr)):
        for j in range(len(corr)):
            v = corr.values[i, j]
            ax.text(j, i, f"{v:.2f}".replace("0.", ".").replace("-.", "−."), ha="center", va="center",
                    fontsize=7, color="white" if abs(v) > 0.6 else INK)
    cb = fig.colorbar(im, ax=ax, fraction=0.04, pad=0.02)
    cb.set_label("коэффициент Спирмена")
    save(fig, "05_spearman_corr.png")
    return corr


# ---------------------------------------------------------------- гипотезы
def mw(a: pd.Series, b: pd.Series, alternative: str) -> dict:
    res = stats.mannwhitneyu(a.dropna(), b.dropna(), alternative=alternative)
    return {"median_a": round(float(a.median())), "median_b": round(float(b.median())),
            "n_a": int(a.notna().sum()), "n_b": int(b.notna().sum()), "p_value": float(res.pvalue)}


def test_hypotheses(df: pd.DataFrame) -> dict:
    h = {}
    center = df["okrug"] == CENTER_OKRUG
    h["H1_center"] = mw(df.loc[center, "ppm"], df.loc[~center, "ppm"], "greater")

    rho = stats.spearmanr(df["metro_time_min"], df["ppm"], nan_policy="omit")
    within = {}
    for o, part in df.groupby("okrug"):
        if len(part) >= 300:
            r = stats.spearmanr(part["metro_time_min"], part["ppm"], nan_policy="omit")
            within[o] = {"rho": round(float(r.statistic), 3), "p_value": float(r.pvalue), "n": len(part)}
    h["H2_metro"] = {"rho": round(float(rho.statistic), 3), "p_value": float(rho.pvalue), "within_okrug": within}

    groups = {k: df.loc[df["repair_type"] == k, "ppm"] for k in ["cosmetic", "euro", "design"]}
    kw = stats.kruskal(*groups.values())
    h["H3_repair"] = {"medians": {k: round(float(v.median())) for k, v in groups.items()},
                      "n": {k: int(len(v)) for k, v in groups.items()},
                      "kruskal_H": round(float(kw.statistic), 1), "p_value": float(kw.pvalue),
                      "design_vs_euro": mw(groups["design"], groups["euro"], "greater")}

    small = df["area_sqm"] <= 40
    rho_area = stats.spearmanr(df["area_sqm"], df["ppm"])
    within_area = {}
    for o, part in df.groupby("okrug"):
        if len(part) >= 300:
            within_area[o] = round(float(stats.spearmanr(part["area_sqm"], part["ppm"]).statistic), 3)
    h["H4_small_flats"] = {**mw(df.loc[small, "ppm"], df.loc[~small, "ppm"], "greater"),
                           "rho_area": round(float(rho_area.statistic), 3), "within_okrug_rho": within_area}

    new = df["build_year"] >= 2010
    known = df["build_year"].notna()
    h["H5_new_buildings"] = mw(df.loc[known & new, "ppm"], df.loc[known & ~new, "ppm"], "greater")
    # тот же тест без ЦАО: в центре почти нет новостроек, а ставка самая высокая
    outer = df["okrug"] != CENTER_OKRUG
    h["H5_new_buildings"]["outside_center"] = mw(df.loc[known & new & outer, "ppm"],
                                                 df.loc[known & ~new & outer, "ppm"], "greater")

    first = df["floor"] == 1
    h["H6_first_floor"] = mw(df.loc[first, "ppm"], df.loc[~first, "ppm"], "less")
    st = df["short_term"] == 1
    h["H7_short_term"] = mw(df.loc[st, "ppm"], df.loc[df["short_term"] == 0, "ppm"], "greater")
    h["H8_meters_included"] = mw(df.loc[df["meters_included"] == 1, "ppm"],
                                 df.loc[df["meters_included"] == 0, "ppm"], "greater")
    return h


# ---------------------------------------------------------------- утечки
def leakage(df: pd.DataFrame) -> dict:
    def price_in_text(row) -> bool:
        text = row["description"]
        if not isinstance(text, str):
            return False
        s = text.replace("\xa0", "").replace(" ", "").lower()
        p = int(row["price_rub"])
        return str(p) in s or (p % 1000 == 0 and re.search(rf"(?<!\d){p // 1000}(тыс|т\.р|к\b)", s) is not None)

    pf = df["price_formatted"].astype(str).str.replace(r"\D", "", regex=True)
    return {
        "deposit_equals_price_share": round(float((df["deposit_rub"] == df["price_rub"]).mean()), 3),
        "deposit_price_spearman": round(float(df[["deposit_rub", "price_rub"]].corr("spearman").iloc[0, 1]), 3),
        "price_formatted_equals_price_share": round(float((pf == df["price_rub"].astype(str)).mean()), 3),
        "description_contains_price_share": round(float(df.apply(price_in_text, axis=1).mean()), 3),
        "utilities_included_values": df["utilities_included"].dropna().astype(str).unique().tolist(),
    }


# ---------------------------------------------------------------- main
def main() -> None:
    params = yaml.safe_load(open("params.yaml", encoding="utf-8"))["eda"]
    raw = load("data/initial/initial.csv")

    quality = {
        "rows": len(raw), "columns": len(pd.read_csv("data/initial/initial.csv", sep=";", nrows=0).columns),
        "duplicates_offer_id": int(raw["offer_id"].duplicated().sum()),
        "duplicates_flat": int(raw.duplicated(["address", "area_sqm", "floor", "rooms"]).sum()),
        "area_gt_300": int((raw["area_sqm"] > params["max_area"]).sum()),
        "area_max": float(raw["area_sqm"].max()),
        "price_gt_1m": int((raw["price_rub"] > 1_000_000).sum()),
        "price_min": int(raw["price_rub"].min()), "price_max": int(raw["price_rub"].max()),
        "ppm_lt_500": int((raw["ppm"] < 500).sum()), "ppm_gt_10000": int((raw["ppm"] > 10_000).sum()),
        "floor_gt_total": int((raw["floor"] > raw["floors_total"]).sum()),
        "build_year_lt_1800": int((raw["build_year"] < 1800).sum()),
        "kitchen_plus_living_gt_area": int(((raw["kitchen_area_sqm"] + raw["living_area_sqm"]) > raw["area_sqm"]).sum()),
        "rooms_missing": int(raw["rooms"].isna().sum()),
        "rooms_missing_studio_share": round(float(raw.loc[raw["rooms"].isna(), "description"]
                                                  .str.contains("студи", case=False, na=False).mean()), 3),
        "missing_share": {k: round(float(v), 3) for k, v in raw.isna().mean().items() if v > 0},
        "districts": int(raw["district"].nunique()),
        "districts_ge_100": int((raw["district"].value_counts() >= params["min_district_size"]).sum()),
        "okrug_counts": raw["okrug"].value_counts().to_dict(),
        "published_range": [str(raw["added"].iloc[0]), str(raw["added"].iloc[-1])],
    }
    target = {
        "price_median": float(raw["price_rub"].median()), "area_median": float(raw["area_sqm"].median()),
        "ppm_describe": {k: round(float(v), 1) for k, v in raw["ppm"].describe(
            percentiles=[.005, .05, .25, .5, .75, .95, .995]).items()},
        "skew_price": round(float(raw["price_rub"].skew()), 2), "skew_ppm": round(float(raw["ppm"].skew()), 2),
        "skew_log_ppm": round(float(np.log(raw["ppm"]).skew()), 2),
        "rooms_counts": raw["rooms"].fillna(0).value_counts().sort_index().to_dict(),
    }

    df, cleaning = clean_for_analysis(raw, params)
    fig_target(df)
    fig_missing(raw, [c for c in raw.columns if c not in {"ppm", "okrug", "meters_included", "short_term",
                                                         "equipment_count", "has_conditioner", "has_dishwasher",
                                                         "window_view"}])
    fig_okrug(df)
    fig_hypotheses(df)
    df["balconies_total"] = df[["loggias_count", "balconies_count"]].sum(axis=1, min_count=1)
    df["wcs_total"] = df[["combined_wcs_count", "separate_wcs_count"]].sum(axis=1, min_count=1)
    corr = fig_corr(df, {
        "ppm": "ставка, руб./м²", "price_rub": "цена, руб./мес", "area_sqm": "общая площадь",
        "living_area_sqm": "жилая площадь", "kitchen_area_sqm": "площадь кухни", "rooms": "комнат",
        "floor": "этаж", "floors_total": "этажность", "build_year": "год постройки",
        "metro_time_min": "минут до метро", "wcs_total": "санузлов", "balconies_total": "балконов/лоджий",
        "equipment_count": "единиц оснащения", "images_count": "фотографий", "deposit_rub": "залог",
    })
    summary = {
        "quality": quality, "target": target, "cleaning": cleaning, "leakage": leakage(raw),
        "hypotheses": test_hypotheses(df),
        "okrug_median_ppm": df.groupby("okrug")["ppm"].median().round(0).to_dict(),
        "okrug_n": df["okrug"].value_counts().to_dict(),
        "corr_top": {f"{a} ~ {b}": round(float(corr.loc[a, b]), 2)
                     for i, a in enumerate(corr.index) for b in corr.columns[i + 1:]
                     if abs(corr.loc[a, b]) >= 0.5},
        "short_term_share": round(float(df["short_term"].mean()), 3),
        "meters_included_share": round(float(df["meters_included"].mean()), 3),
        "equipment_count_median": float(df["equipment_count"].median()),
    }
    Path("reports").mkdir(exist_ok=True)
    with open("reports/eda_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2, default=str)
    print(json.dumps(summary, ensure_ascii=False, indent=1, default=str))


if __name__ == "__main__":
    main()
