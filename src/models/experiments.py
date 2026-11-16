"""Эксперименты практической работы № 3: базовые решения, линейные модели с L1/L2, модели регрессии
разной природы, ансамбли, польза новых признаков, подбор гиперпараметров.

Все сравнения выполняются по пятиблочной групповой кросс-валидации на обучающей выборке
(группа — дом); тестовая выборка здесь не используется.

Результаты:
  reports/experiments.csv            — журнал всех экспериментов (одна строка — один эксперимент);
  reports/experiments_summary.json   — итоги по этапам и выбор итоговой модели;
  reports/figures/models/*.png       — графики для отчета;
  mlflow.db, mlruns/                 — те же эксперименты в MLflow (локально, в Git не попадают).

Запуск: python -m src.models.experiments  (или dvc repro experiments)
"""

from __future__ import annotations

import json
import os
import re
import subprocess
import time
import warnings
from datetime import datetime
from pathlib import Path

os.environ.setdefault("MLFLOW_DISABLE_AGENT_HINT", "1")
warnings.filterwarnings("ignore", category=FutureWarning)
warnings.filterwarnings("ignore", message=".*did not converge.*")

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import mlflow  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import yaml  # noqa: E402
from matplotlib.ticker import FuncFormatter  # noqa: E402
from sklearn.dummy import DummyRegressor  # noqa: E402
from sklearn.ensemble import RandomForestRegressor  # noqa: E402
from sklearn.linear_model import Lasso, Ridge  # noqa: E402
from sklearn.model_selection import GridSearchCV, cross_validate  # noqa: E402
from sklearn.neighbors import KNeighborsRegressor  # noqa: E402
from sklearn.tree import DecisionTreeRegressor  # noqa: E402

from src.features.build import frame_hash  # noqa: E402
from src.models.pipeline import (SCORING, CatBoostModel, GroupMedianRegressor, cv_splitter,  # noqa: E402
                                 evaluate, load_train, make_pipeline)

FIG_DIR = Path("reports/figures/models")
LOG_PATH = Path("reports/experiments.csv")
SUMMARY_PATH = Path("reports/experiments_summary.json")
SERIES, ACCENT, NEUTRAL = "#2a78d6", "#eb6834", "#9a9893"
INK, INK2, GRID = "#0b0b0b", "#52514e", "#d9d8d4"
plt.rcParams.update({
    "font.family": "Arial", "font.size": 10, "axes.edgecolor": INK2, "axes.labelcolor": INK,
    "xtick.color": INK2, "ytick.color": INK2, "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6, "axes.axisbelow": True,
    "figure.dpi": 100, "savefig.dpi": 200, "savefig.bbox": "tight",
})
COMMA = FuncFormatter(lambda v, _: f"{v:g}".replace(".", ","))


def _log_label(v, _):
    if v <= 0:
        return ""
    e = np.log10(v)
    if abs(e - round(e)) > 1e-9:
        return ""
    e = int(round(e))
    return f"{v:g}".replace(".", ",") if -2 <= e <= 4 else f"$10^{{{e}}}$"


LOGFMT = FuncFormatter(_log_label)

RIDGE_ALPHAS = [0.01, 0.03, 0.1, 0.3, 1, 3, 10, 30, 100, 300, 1000, 3000, 10000]
LASSO_ALPHAS = [1e-5, 3e-5, 1e-4, 3e-4, 1e-3, 3e-3, 0.01, 0.03, 0.1, 0.3]
KNN_K = [5, 10, 15, 25, 50]
TREE_DEPTHS = list(range(1, 21)) + [None]
GRIDS = {
    "catboost": {"regressor__model__iterations": [500, 1000], "regressor__model__learning_rate": [0.03, 0.1],
                 "regressor__model__depth": [4, 6, 8], "regressor__model__l2_leaf_reg": [1, 3, 10]},
    "random_forest": {"regressor__model__max_features": [0.3, 0.5, 1.0],
                      "regressor__model__min_samples_leaf": [1, 2, 5],
                      "regressor__model__max_depth": [None, 25]},
    "linear": {"regressor__model__alpha": [0.1, 0.3, 1, 3, 10, 30]},
}
FAMILY_RU = {"baseline": "базовое решение", "linear": "линейная модель", "knn": "k ближайших соседей",
             "tree": "дерево решений", "random_forest": "случайный лес", "catboost": "градиентный бустинг"}


class Journal:
    """Учет экспериментов: строка в reports/experiments.csv и запуск в MLflow."""

    def __init__(self, data_hash: str, seed: int):
        self.rows: list[dict] = []
        self.commit = subprocess.run(["git", "rev-parse", "--short", "HEAD"], capture_output=True,
                                     text=True).stdout.strip()
        self.data_hash = data_hash[:16]
        self.seed = seed
        mlflow.set_tracking_uri("sqlite:///mlflow.db")
        mlflow.set_experiment("rent-pricing-pr3")

    def log(self, stage: str, name: str, family: str, params: dict, res: dict, feature_set: str = "extended",
            extra: dict | None = None) -> dict:
        row = {"stage": stage, "experiment": name, "family": family, "feature_set": feature_set,
               "params": json.dumps(params, ensure_ascii=False, default=str),
               "mape": round(res["mape"], 3), "mape_std": round(res["mape_std"], 3), "mae": round(res["mae"], 1),
               "hit10": round(res["hit10"], 2), "train_mape": round(res.get("train_mape", np.nan), 3),
               "fit_time_s": round(res["fit_time"], 3), "mape_folds": json.dumps(res["mape_folds"]),
               "date": datetime.now().isoformat(timespec="seconds"), "git_commit": self.commit,
               "data_hash": self.data_hash, "seed": self.seed, **(extra or {})}
        self.rows.append(row)
        with mlflow.start_run(run_name=name):
            mlflow.set_tags({"stage": stage, "family": family, "feature_set": feature_set,
                             "git_commit": self.commit, "data_hash": self.data_hash})
            mlflow.log_params({k: str(v)[:250] for k, v in params.items()})
            mlflow.log_metrics({"cv_mape": res["mape"], "cv_mape_std": res["mape_std"], "cv_mae": res["mae"],
                                "cv_hit10": res["hit10"], "fit_time_s": res["fit_time"]})
        print(f"[{stage}] {name}: MAPE {res['mape']:.2f} ± {res['mape_std']:.2f}, MAE {res['mae']:.0f}, "
              f"±10 % {res['hit10']:.1f}, {res['fit_time']:.2f} с", flush=True)
        pd.DataFrame(self.rows).to_csv(LOG_PATH, index=False)
        return row


def save(fig, name: str) -> None:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIG_DIR / name, facecolor="white")
    plt.close(fig)


def nonzero(estimators) -> float:
    return float(np.mean([np.sum(np.abs(e.regressor_.named_steps["model"].coef_) > 1e-10) for e in estimators]))


# ---------------------------------------------------------------- этапы
def linear_path(J: Journal, X, y, g, cv) -> dict:
    out = {"ridge": [], "lasso": []}
    for kind, alphas in [("ridge", RIDGE_ALPHAS), ("lasso", LASSO_ALPHAS)]:
        for a in alphas:
            model = Ridge(alpha=a) if kind == "ridge" else Lasso(alpha=a, max_iter=20000)
            t0 = time.perf_counter()
            res = cross_validate(make_pipeline(model), X, y, groups=g, cv=cv, scoring=SCORING,
                                 return_estimator=True)
            r = {"mape": -res["test_mape"].mean(), "mape_std": res["test_mape"].std(), "mae": -res["test_mae"].mean(),
                 "hit10": res["test_hit10"].mean(), "fit_time": res["fit_time"].mean(),
                 "total_time": time.perf_counter() - t0, "mape_folds": [round(-v, 3) for v in res["test_mape"]]}
            nz = nonzero(res["estimator"])
            total = res["estimator"][0].regressor_.named_steps["model"].coef_.size
            J.log("regularization", f"{kind} alpha={a:g}", "linear", {"model": kind, "alpha": a}, r,
                  extra={"n_nonzero": nz, "n_coef": total})
            out[kind].append({"alpha": a, "mape": float(r["mape"]), "nonzero": nz, "total": int(total)})
    return out


def ridge_coefficients(X, y, alpha: float) -> list[dict]:
    model = make_pipeline(Ridge(alpha=alpha)).fit(X, y)
    pipe = model.regressor_
    names = pipe.named_steps["prep"].get_feature_names_out()
    coef = pipe.named_steps["model"].coef_
    prep = pipe.named_steps["prep"]
    scale = dict(zip(prep.named_transformers_["num"].feature_names_in_,
                     prep.named_transformers_["num"].named_steps["scale"].scale_))
    scale["build_year"] = float(prep.named_transformers_["year"].named_steps["scale"].scale_[0])
    rows = [{"feature": n, "coef": float(c), "effect_pct": float((np.exp(c) - 1) * 100),
             "std": float(scale[n]) if n in scale else None} for n, c in zip(names, coef)]
    return sorted(rows, key=lambda r: -abs(r["coef"]))


LABELS = {"area_sqm": "общая площадь", "rooms": "число комнат", "floor": "этаж", "floors_total": "этажность",
          "metro_time_min": "минут до метро", "kitchen_area_sqm": "площадь кухни", "living_area_sqm": "жилая площадь",
          "combined_wcs_count": "совмещенных санузлов", "area_per_room": "площадь на комнату",
          "kitchen_share": "доля кухни", "floor_ratio": "доля этажа", "equipment_count": "единиц оснащения",
          "build_year": "год постройки", "build_year_missing": "год постройки не указан",
          "children_allowed": "можно с детьми", "is_studio": "студия", "has_conditioner": "есть кондиционер",
          "has_dishwasher": "есть посудомоечная машина", "meters_included": "счетчики включены в цену",
          "short_term": "краткосрочная аренда", "in_residential_complex": "дом в ЖК"}
PREFIX = {"district_group_": "район: ", "repair_type_": "ремонт: ", "house_material_": "дом: ", "okrug_": "округ: ",
          "building_era_": "период постройки: ", "floor_position_": "этаж: ", "metro_band_": "до метро, мин: "}


def label(name: str) -> str:
    if name == "repair_type_прочее":
        return "без ремонта"
    if name in LABELS:
        return LABELS[name]
    for p, ru in PREFIX.items():
        if name.startswith(p):
            return ru + name[len(p):].replace("р-н ", "")
    return name


def fig_regularization(path: dict) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(11, 3.3))
    r, l = pd.DataFrame(path["ridge"]), pd.DataFrame(path["lasso"])
    for ax, d, title, color in [(axes[0], r, "а) L2 (Ridge): MAPE", SERIES), (axes[1], l, "б) L1 (Lasso): MAPE", ACCENT)]:
        ax.plot(d["alpha"], d["mape"], marker="o", markersize=4, linewidth=2, color=color)
        best = d.loc[d["mape"].idxmin()]
        ax.scatter([best["alpha"]], [best["mape"]], s=60, facecolor="white", edgecolor=INK, zorder=3, linewidth=1.2)
        ax.annotate("α = " + _log_label(best["alpha"], None), (best["alpha"], best["mape"]),
                    textcoords="offset points", xytext=(4, 9), fontsize=8.5, color=INK)
        ax.set(xscale="log", xlabel="сила регуляризации α", ylabel="MAPE, %", title=title)
    axes[2].plot(l["alpha"], l["nonzero"], marker="o", markersize=4, linewidth=2, color=ACCENT, label="L1 (Lasso)")
    axes[2].axhline(r["total"].iloc[0], color=SERIES, linewidth=2, linestyle="--",
                    label=f"L2 (Ridge): все {r['total'].iloc[0]}")
    axes[2].set(xscale="log", xlabel="сила регуляризации α", ylabel="ненулевых коэффициентов",
                title="в) число ненулевых коэффициентов")
    axes[2].legend(frameon=False, fontsize=8.5, loc="lower left")
    for ax in axes:
        ax.title.set_fontsize(10)
        ax.yaxis.set_major_formatter(COMMA)
        ax.xaxis.set_major_formatter(LOGFMT)
    fig.tight_layout(w_pad=2)
    save(fig, "01_regularization.png")


LOCATION = ("district_group_", "okrug_")


def _coef_panel(ax, rows: list[dict], title: str) -> None:
    rows = sorted(rows, key=lambda c: c["effect_pct"])
    colors = [SERIES if c["coef"] > 0 else ACCENT for c in rows]
    ax.barh([label(c["feature"]) for c in rows], [c["effect_pct"] for c in rows], color=colors, height=0.66)
    lim = max(abs(c["effect_pct"]) for c in rows) * 1.35
    for i, c in enumerate(rows):
        v = c["effect_pct"]
        ax.text(v + (lim * 0.02 if v > 0 else -lim * 0.02), i, f"{v:+.1f} %".replace(".", ",").replace("-", "−"),
                va="center", ha="left" if v > 0 else "right", fontsize=8, color=INK2)
    ax.set(xlim=(-lim, lim), xlabel="изменение ставки, %", title=title)
    ax.title.set_fontsize(10)
    ax.axvline(0, color=INK2, linewidth=0.8)
    ax.grid(axis="y", visible=False)
    ax.tick_params(axis="y", labelsize=8.5)
    ax.xaxis.set_major_formatter(COMMA)


def fig_coefficients(coefs: list[dict], n_loc: int = 5, n_flat: int = 7) -> None:
    loc = [c for c in coefs if c["feature"].startswith(LOCATION)]
    flat = [c for c in coefs if not c["feature"].startswith(LOCATION)]
    pick = lambda rows, n: [c for c in rows if c["coef"] > 0][:n] + [c for c in rows if c["coef"] < 0][:n]
    a, b = pick(loc, n_loc), pick(flat, n_flat)
    fig, axes = plt.subplots(2, 1, figsize=(9, 0.3 * (len(a) + len(b)) + 2.2),
                             gridspec_kw={"height_ratios": [len(a), len(b)]})
    _coef_panel(axes[0], a, "а) местоположение (относительно среднего по городу)")
    _coef_panel(axes[1], b, "б) характеристики квартиры и дома (числовые — на одно стандартное отклонение)")
    fig.tight_layout(h_pad=1.6)
    save(fig, "02_ridge_coefficients.png")


def fig_tree(depth_rows: list[dict]) -> None:
    d = pd.DataFrame([r for r in depth_rows if r["depth"] is not None])
    free = [r for r in depth_rows if r["depth"] is None][0]
    fig, ax = plt.subplots(figsize=(8, 3.5))
    ax.plot(d["depth"], d["train_mape"], marker="o", markersize=3.5, linewidth=2, color=SERIES,
            label="обучающие блоки")
    ax.plot(d["depth"], d["mape"], marker="o", markersize=3.5, linewidth=2, color=ACCENT,
            label="проверочные блоки")
    best = d.loc[d["mape"].idxmin()]
    ax.scatter([best["depth"]], [best["mape"]], s=70, facecolor="white", edgecolor=INK, zorder=3, linewidth=1.2)
    ax.annotate(f"минимум: глубина {int(best['depth'])}, MAPE {best['mape']:.1f} %".replace(".", ","),
                (best["depth"], best["mape"]), textcoords="offset points", xytext=(0, 10), ha="center", fontsize=8.5,
                color=INK)
    ax.annotate(f"без ограничения глубины: {free['mape']:.1f} % на проверке, {free['train_mape']:.1f} % на обучении"
                .replace(".", ","), xy=(0.99, 0.97), xycoords="axes fraction", ha="right", va="top", fontsize=8.5,
                color=INK2)
    ax.set(xlabel="максимальная глубина дерева", ylabel="MAPE, %", xticks=range(1, 21, 1))
    ax.yaxis.set_major_formatter(COMMA)
    ax.legend(frameon=False, loc="lower left")
    save(fig, "03_tree_depth.png")


def fig_comparison(main: list[dict], selected: str) -> None:
    d = pd.DataFrame(main).sort_values("mape", ascending=False)
    fig, ax = plt.subplots(figsize=(9, 0.42 * len(d) + 0.9))
    colors = [NEUTRAL if f == "baseline" else (ACCENT if e == selected else SERIES)
              for f, e in zip(d["family"], d["experiment"])]
    names = [re.sub(r"(\d)\.(\d)", r"\1,\2", e) for e in d["experiment"]]
    ax.barh(names, d["mape"], xerr=d["mape_std"], color=colors, height=0.62,
            error_kw=dict(ecolor=INK2, elinewidth=1, capsize=3))
    for i, (v, s) in enumerate(zip(d["mape"], d["mape_std"])):
        ax.text(v + s + 0.4, i, f"{v:.2f}".replace(".", ","), va="center", fontsize=8.5, color=INK)
    ax.set(xlabel="MAPE по пятиблочной кросс-валидации, % (меньше — лучше)", xlim=(0, d["mape"].max() * 1.15))
    ax.grid(axis="y", visible=False)
    ax.tick_params(axis="y", labelsize=9)
    ax.xaxis.set_major_formatter(COMMA)
    save(fig, "04_model_comparison.png")


# ---------------------------------------------------------------- main
def main() -> None:
    params = yaml.safe_load(open("params.yaml", encoding="utf-8"))["model"]
    seed, folds = params["seed"], params["cv_folds"]
    X, y, g = load_train()
    cv = cv_splitter(folds, seed)
    J = Journal(frame_hash(X), seed)
    summary: dict = {"train_rows": len(X), "houses": int(g.nunique()), "cv": f"GroupKFold({folds}), seed={seed}"}
    main_rows: list[dict] = []

    def run_main(name, family, model, p, feature_set="extended"):
        res = evaluate(model, X, y, g, cv)
        row = J.log("main", name, family, p, res, feature_set)
        main_rows.append(row)
        return row

    # 5. базовые решения
    run_main("Медиана по всей выборке", "baseline", DummyRegressor(strategy="median"), {"strategy": "median"})
    run_main("Медиана района", "baseline", GroupMedianRegressor(), {"keys": "district_group -> okrug"})

    # 6. линейные модели с L1 и L2
    path = linear_path(J, X, y, g, cv)
    fig_regularization(path)
    best_r = min(path["ridge"], key=lambda r: r["mape"])["alpha"]
    best_l = min(path["lasso"], key=lambda r: r["mape"])["alpha"]
    run_main(f"Ridge, L2 (α = {best_r:g})", "linear", make_pipeline(Ridge(alpha=best_r)), {"alpha": best_r})
    run_main(f"Lasso, L1 (α = {best_l:g})", "linear", make_pipeline(Lasso(alpha=best_l, max_iter=20000)),
             {"alpha": best_l})
    coefs = ridge_coefficients(X, y, best_r)
    fig_coefficients(coefs)
    summary["linear"] = {"path": path, "best_ridge_alpha": best_r, "best_lasso_alpha": best_l,
                         "ridge_coefficients": coefs}

    # 7. модели разной природы: k ближайших соседей и дерево решений
    knn = []
    for k in KNN_K:
        r = J.log("knn", f"kNN k={k}", "knn", {"n_neighbors": k},
                  evaluate(make_pipeline(KNeighborsRegressor(n_neighbors=k)), X, y, g, cv))
        knn.append({"k": k, "mape": r["mape"]})
    best_k = min(knn, key=lambda r: r["mape"])["k"]
    run_main(f"k ближайших соседей (k = {best_k})", "knn", make_pipeline(KNeighborsRegressor(n_neighbors=best_k)),
             {"n_neighbors": best_k})
    depth_rows = []
    for depth in TREE_DEPTHS:
        tree = make_pipeline(DecisionTreeRegressor(max_depth=depth, random_state=seed), scale=False)
        res = evaluate(tree, X, y, g, cv, train_score=True)
        J.log("tree_depth", f"tree depth={depth}", "tree", {"max_depth": depth}, res)
        depth_rows.append({"depth": depth, "mape": res["mape"], "train_mape": res["train_mape"]})
    fig_tree(depth_rows)
    best_depth = min([r for r in depth_rows if r["depth"] is not None], key=lambda r: r["mape"])["depth"]
    run_main(f"Дерево решений (глубина {best_depth})", "tree",
             make_pipeline(DecisionTreeRegressor(max_depth=best_depth, random_state=seed), scale=False),
             {"max_depth": best_depth})
    run_main("Дерево решений без ограничения глубины", "tree",
             make_pipeline(DecisionTreeRegressor(random_state=seed), scale=False), {"max_depth": None})
    summary["knn"] = knn
    summary["tree_depth"] = depth_rows

    # 7. ансамбли: случайный лес и градиентный бустинг (CatBoost)
    rf = make_pipeline(RandomForestRegressor(n_estimators=300, n_jobs=-1, random_state=seed), scale=False)
    run_main("Случайный лес (300 деревьев)", "random_forest", rf, {"n_estimators": 300})
    cb = make_pipeline(CatBoostModel(random_seed=seed), catboost=True)
    run_main("CatBoost (по умолчанию)", "catboost", cb, {"iterations": 1000, "depth": 6})

    # 7. польза новых признаков: те же модели на исходных признаках
    usefulness = []
    for name, family, model_fn in [
        ("Ridge", "linear", lambda fs: make_pipeline(Ridge(alpha=best_r), fs)),
        ("Случайный лес", "random_forest",
         lambda fs: make_pipeline(RandomForestRegressor(n_estimators=300, n_jobs=-1, random_state=seed), fs,
                                  scale=False)),
        ("CatBoost", "catboost", lambda fs: make_pipeline(CatBoostModel(random_seed=seed), fs, catboost=True)),
    ]:
        base = J.log("features", f"{name}: исходные признаки", family, {}, evaluate(model_fn("base"), X, y, g, cv),
                     feature_set="base")
        ext = next(r for r in main_rows if r["family"] == family)
        usefulness.append({"model": name, "base_mape": base["mape"], "ext_mape": ext["mape"],
                           "base_hit10": base["hit10"], "ext_hit10": ext["hit10"]})
    summary["feature_usefulness"] = usefulness

    # 8. подбор гиперпараметров двух лучших семейств
    fam_best = {}
    for r in main_rows:
        if r["family"] != "baseline" and (r["family"] not in fam_best or r["mape"] < fam_best[r["family"]]["mape"]):
            fam_best[r["family"]] = r
    top2 = [f for f in sorted(fam_best, key=lambda f: fam_best[f]["mape"]) if f in GRIDS][:2]
    tuning = {}
    for fam in top2:
        base_model = {
            "catboost": make_pipeline(CatBoostModel(random_seed=seed), catboost=True),
            "random_forest": make_pipeline(RandomForestRegressor(n_estimators=300, n_jobs=-1, random_state=seed),
                                           scale=False),
            "linear": make_pipeline(Ridge()),
        }[fam]
        t0 = time.perf_counter()
        gs = GridSearchCV(base_model, GRIDS[fam], scoring=SCORING, refit=False, cv=cv, n_jobs=1)
        gs.fit(X, y, groups=g)
        cvr = pd.DataFrame(gs.cv_results_)
        i = int(cvr["rank_test_mape"].idxmin())
        best = {k.replace("param_regressor__model__", ""): (None if pd.isna(v) else v)
                for k, v in cvr.loc[i].items() if k.startswith("param_")}
        best = {k: (int(v) if isinstance(v, (np.integer,)) else float(v) if isinstance(v, np.floating) else v)
                for k, v in best.items()}
        folds_mape = [round(-cvr.loc[i, f"split{s}_test_mape"], 3) for s in range(folds)]
        res = {"mape": -cvr.loc[i, "mean_test_mape"], "mape_std": cvr.loc[i, "std_test_mape"],
               "mae": -cvr.loc[i, "mean_test_mae"], "hit10": cvr.loc[i, "mean_test_hit10"],
               "fit_time": cvr.loc[i, "mean_fit_time"], "mape_folds": folds_mape}
        name = {"catboost": "CatBoost (после подбора)", "random_forest": "Случайный лес (после подбора)",
                "linear": "Ridge (после подбора)"}[fam]
        row = J.log("main", name, fam, best, res)
        main_rows.append(row)
        grid_ru = {k.replace("regressor__model__", ""): v for k, v in GRIDS[fam].items()}
        tuning[fam] = {"grid": grid_ru, "n_combinations": len(cvr), "best": best, "best_mape": float(res["mape"]),
                       "default_mape": float(fam_best[fam]["mape"]), "time_s": round(time.perf_counter() - t0, 1),
                       "top5": cvr.sort_values("rank_test_mape").head(5)[
                           ["params", "mean_test_mape", "mean_fit_time"]].astype(str).to_dict("records")}
        print(f"tuning {fam}: {best} -> {res['mape']:.3f}", flush=True)
    summary["tuning"] = tuning

    # 9. выбор итоговой модели: минимальный MAPE; при разнице меньше 0,5 п. п. — более быстрая модель
    candidates = [r for r in main_rows if r["family"] != "baseline"]
    best_mape = min(r["mape"] for r in candidates)
    close = [r for r in candidates if r["mape"] - best_mape < 0.5]
    selected = min(close, key=lambda r: r["fit_time_s"])
    summary["main"] = main_rows
    summary["selection"] = {"rule": "минимальный средний MAPE; при отставании меньше 0,5 п. п. — более быстрая",
                            "best_mape": best_mape, "close": [r["experiment"] for r in close],
                            "selected": selected["experiment"], "selected_family": selected["family"],
                            "selected_params": json.loads(selected["params"])}
    fig_comparison(main_rows, selected["experiment"])
    with open(SUMMARY_PATH, "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2, default=str)
    print("selected:", selected["experiment"], selected["mape"])


def figures_only() -> None:
    """Перерисовать графики по reports/experiments_summary.json без повторного обучения."""
    s = json.load(open(SUMMARY_PATH, encoding="utf-8"))
    X, y, _ = load_train()
    fig_regularization(s["linear"]["path"])
    fig_coefficients(ridge_coefficients(X, y, s["linear"]["best_ridge_alpha"]))
    fig_tree(s["tree_depth"])
    fig_comparison(s["main"], s["selection"]["selected"])


if __name__ == "__main__":
    import sys

    figures_only() if "--figures" in sys.argv else main()
