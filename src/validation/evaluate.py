"""Оценка сохранённой модели v1 и расчёт артефактов практической № 4."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import joblib
import numpy as np
import pandas as pd
from catboost import Pool

from src.features.build import load, load_params
from src.models.pipeline import GroupMedianRegressor, make_pipeline, CatBoostModel, TARGET, GROUP, columns
from src.models.train import sha256
from src.validation.quality import assess_file, flat_keys
from src.validation.indicators import indicators, market_snapshot

SEED = 42
REPEATS = 2000
OUT = Path("reports/validation")
PSI_COLUMNS = ("area_sqm", "metro_time_min", "okrug", "repair_type")
MAPE_LIMIT = 20.0
HIT_LIMIT = 40.0
MIN_GAIN = 3.0
MAX_BATCH_INCREASE = 3.0


def contributions(y, p):
    error = p - y
    relative = np.abs(error / y)
    return np.column_stack((relative * 100, np.abs(error), (relative <= 0.1) * 100, error))


def summarize(y, p):
    return dict(zip(("mape", "mae", "hit10", "bias"), contributions(y, p).mean(axis=0).tolist()))


def interval(samples):
    return np.quantile(samples, [0.025, 0.975], axis=0).T.tolist()


def grouped_bootstrap(y, predictions, houses):
    codes, groups = pd.factorize(houses)
    sizes = np.bincount(codes)
    samples = np.random.default_rng(SEED).integers(len(groups), size=(REPEATS, len(groups)))
    counts = sizes[samples].sum(axis=1)
    draws = {}
    for name, pred in predictions.items():
        terms = contributions(y, pred)
        draws[name] = np.column_stack([
            np.bincount(codes, weights=term)[samples].sum(axis=1) / counts for term in terms.T
        ])
    return {
        "metrics": {name: dict(zip(("mape", "mae", "hit10", "bias"), interval(values)))
                    for name, values in draws.items()},
        "tuned_minus_v1_mape": interval((draws["tuned"][:, 0] - draws["v1"][:, 0])[:, None])[0],
    }


def psi(reference, sample):
    if pd.api.types.is_numeric_dtype(reference):
        observed = reference.dropna().to_numpy(float)
        cuts = np.unique(np.quantile(observed, np.arange(1, 10) / 10))
        encode = lambda v: np.where(v.notna(), np.searchsorted(cuts, v.to_numpy(float), side="right"), -1)
        ref, cur = pd.Series(encode(reference)), pd.Series(encode(sample))
    else:
        ref, cur = (v.astype("string").fillna("(пропуск)") for v in (reference, sample))
    counts = pd.concat([ref.value_counts(), cur.value_counts()], axis=1).fillna(0) + 0.5
    shares = counts / counts.sum(axis=0)
    a, b = shares.iloc[:, 0], shares.iloc[:, 1]
    return float(((b - a) * np.log(b / a)).sum())


def slices(frame, predictions):
    results = []
    for name, groups in {
        "okrug": frame["okrug"],
        "area": pd.cut(frame["area_sqm"], [0, 30, 45, 60, 90, np.inf], right=False,
                       labels=["До 30", "30–44", "45–59", "60–89", "От 90"]),
    }.items():
        for label, idx in groups.groupby(groups, observed=True).groups.items():
            results.append({"slice": name, "group": str(label), "n": len(idx),
                            **summarize(frame.loc[idx, TARGET].to_numpy(), predictions[idx])})
    return results


def explain(model, frame):
    pipe = model.regressor_
    design = pipe[:-1].transform(frame)
    wrapper = pipe["model"]
    pool = Pool(design, cat_features=wrapper.cat_features_)
    arr = wrapper.model_.get_feature_importance(pool, type="ShapValues", thread_count=4)
    if not np.allclose(arr.sum(axis=1), np.log(model.predict(frame))):
        raise ValueError("Разложение SHAP не совпадает с логарифмом прогноза")
    return pd.DataFrame(arr, columns=[*design.columns, "base"], index=frame.index)


def diagnostics(model, test, y, prediction, shap):
    bundle = {
        "shap_global": shap.drop(columns="base").abs().mean().sort_values(ascending=False).to_dict(),
        "local": [],
    }
    selected = [c for c in columns()["num"] + columns()["bin"] + columns()["cat"]
                + ["build_year"] if c not in {
                    "area_per_room", "kitchen_share", "floor_ratio", "floor_position",
                    "metro_band", "building_era", "is_studio", "in_residential_complex",
                }] + ["residential_complex"]
    rng = np.random.default_rng(SEED)
    initial = summarize(y, prediction)["mape"]
    importance = {}
    for name in selected:
        deltas = []
        for _ in range(5):
            shuffled = test.assign(**{name: test[name].iloc[rng.permutation(len(test))].array})
            deltas.append(summarize(y, model.predict(shuffled))["mape"] - initial)
        importance[name] = [float(np.mean(deltas)), float(np.std(deltas))]
    bundle["pfi"] = dict(sorted(importance.items(), key=lambda item: -item[1][0]))
    # Лидеры перестановочной проверки. Для площади сохраняем пропорции
    # кухни и жилой площади, а при смене района меняем и его округ.
    grid_frame = test.sample(n=min(650, len(test)), random_state=SEED)
    area_grid = test["area_sqm"].quantile(np.linspace(0.10, 0.90, 9)).unique()
    district_grid = test["district_group"].value_counts().head(5).index
    district_okrug = test.groupby("district_group")["okrug"].agg(lambda s: s.mode().iloc[0])
    repair_grid = test["repair_type"].value_counts().head(4).index
    partial = {
        "area_sqm": [[float(v), float(model.predict(grid_frame.assign(
            area_sqm=v,
            living_area_sqm=grid_frame["living_area_sqm"] * v / grid_frame["area_sqm"],
            kitchen_area_sqm=grid_frame["kitchen_area_sqm"] * v / grid_frame["area_sqm"],
        )).mean())] for v in area_grid],
        "district_group": [[str(v), float(model.predict(grid_frame.assign(
            district_group=v, okrug=district_okrug[v])).mean())] for v in district_grid],
        "repair_type": [[str(v), float(model.predict(grid_frame.assign(repair_type=v)).mean())]
                        for v in repair_grid],
    }
    bundle["partial"] = partial
    rel = np.abs((prediction - y) / y)
    complete = test[["area_sqm", "metro_time_min", "repair_type"]].notna().all(axis=1)
    good = np.flatnonzero(complete & (rel <= 0.1))
    good_idx = int(good[np.argmin(np.abs(y[good] - np.median(y[good])))])
    candidates = np.flatnonzero(complete)
    bad_idx = int(candidates[np.argsort(rel[candidates])[int(0.99 * (len(candidates) - 1))]])
    for idx in (good_idx, bad_idx):
        row = test.iloc[idx]
        factors = shap.iloc[idx].drop("base").sort_values(key=abs, ascending=False).iloc[:5]
        bundle["local"].append({
            "district": row["district"], "area": float(row["area_sqm"]),
            "metro": float(row["metro_time_min"]), "repair": row["repair_type"],
            "actual": float(y[idx]), "prediction": float(prediction[idx]),
            "relative": float((prediction[idx] - y[idx]) / y[idx] * 100),
            "base": float(np.exp(shap.iloc[idx]["base"])),
            "factors": factors.to_dict(),
            "other": float(shap.iloc[idx].drop("base").sum() - factors.sum())
        })
    residual = prediction - y
    bundle["residual"] = {"median": float(np.median(residual)),
                          "negative_pct": float(100 * (residual < 0).mean()),
                          "quantiles": np.quantile(residual, [.05, .95]).tolist()}
    return bundle


def perturb(model, test, y):
    rng = np.random.default_rng(SEED)
    eligible = np.flatnonzero(test["metro_time_min"].notna())
    out = {"area_5pct": [], "metro_missing_10pct": []}
    for _ in range(5):
        noisy = test.assign(area_sqm=test["area_sqm"] * (1 + rng.normal(0, .05, len(test))))
        missing = test.copy()
        idx = rng.choice(eligible, round(len(eligible) * .10), replace=False)
        missing.iloc[idx, missing.columns.get_loc("metro_time_min")] = np.nan
        for key, frame in (("area_5pct", noisy), ("metro_missing_10pct", missing)):
            out[key].append(summarize(y, model.predict(frame)))
    return {name: pd.DataFrame(entries).mean().to_dict() for name, entries in out.items()}


def demo(config, transform):
    x = pd.read_csv("data/incoming/batch_01.csv", sep=";", nrows=14)
    x.loc[0, "offer_id"] = x.loc[13, "offer_id"]
    x.loc[1, "price_rub"] = -100
    x.loc[2, "area_sqm"] = 2
    x.loc[3, ["price_rub", "area_sqm"]] = [2_999_999, 15]
    x.loc[4, "floor"] = 999
    x.loc[5, "build_year"] = 1750
    x.loc[6, "district"] = "несуществующий район"
    x.loc[7, "offer_id"] = np.nan
    x["price_rub"] = x["price_rub"].astype(float)
    x.loc[8, "price_rub"] = 45_000.75
    with TemporaryDirectory() as folder:
        folder = Path(folder)
        altered = folder / "altered.csv"
        no_schema = folder / "no_schema.csv"
        x.to_csv(altered, index=False, sep=";")
        x.drop(columns="price_rub").to_csv(no_schema, index=False, sep=";")
        rejection, _ = assess_file(no_schema, config, transform)
        result, _ = assess_file(altered, config, transform)
    rejection["Q-01"] = "отсутствует обязательный столбец price_rub"
    return {"without_price": rejection, "bad_rows": result}


def batches(model, train, test, config, transform, test_mape):
    raw = load("data/initial/initial.csv")
    ids = set(pd.to_numeric(raw["offer_id"]).dropna().astype("int64"))
    flats = set(flat_keys(raw).dropna())
    rows, ranks, market, repair = [], [], [], []
    market_fields = ["district", "okrug", TARGET, "published"]
    history = pd.concat([train[market_fields], test[market_fields]], ignore_index=True)
    previous = market_snapshot(history, history["published"].max())
    manifest = pd.read_csv("data/manifest.csv").set_index("file")
    for path in sorted(Path("data/incoming").glob("batch_0[1-4].csv")):
        report, frame = assess_file(path, config, transform, ids, flats)
        if frame is None or frame.empty:
            raise ValueError(f"{path}: нет пригодных для проверки записей")
        y = frame[TARGET].to_numpy()
        pred = model.predict(frame)
        values = summarize(y, pred)
        drift = {column: psi(train[column], frame[column]) for column in PSI_COLUMNS}
        meta = manifest.loc[path.as_posix()]
        rows.append({"batch": path.stem, "period_from": meta["published_from"],
                     "period_to": meta["published_to"], "sha256": sha256(path),
                     "quality": report, **values, "psi": drift,
                     "overpriced_pct": float(100 * (y > pred * 1.10).mean()),
                     "passed": values["mape"] <= min(MAPE_LIMIT, test_mape + MAX_BATCH_INCREASE)
                               and values["hit10"] >= HIT_LIMIT})
        if rows[-1]["sha256"] != meta["sha256"]:
            raise ValueError(f"{path}: контрольная сумма не совпала с манифестом")
        expl = explain(model, frame)
        history = pd.concat([history, frame[market_fields]], ignore_index=True)
        current = market_snapshot(history, frame["published"].max())
        market_rows, rank_rows, repair_rows = indicators(frame, pred, expl, current, previous, path.stem)
        market.extend(market_rows)
        ranks.extend(rank_rows)
        repair.extend(repair_rows)
        previous = current
    return rows, ranks, market, repair


def main():
    np.random.seed(SEED)
    OUT.mkdir(parents=True, exist_ok=True)
    metadata = json.loads(Path("models/model_v1.json").read_text())
    modelfile = Path(metadata["model_file"])
    transforms = Path("data/processed/preprocess_params.json")
    if sha256(modelfile) != metadata["model_sha256"]:
        raise ValueError("Файл модели не соответствует паспорту ПР № 3")
    if sha256(transforms) != metadata["data"]["preprocess_params_sha256"]:
        raise ValueError("Параметры обработки не соответствуют модели")
    model = joblib.load(modelfile)
    config, transform = load_params(), json.loads(transforms.read_text())
    train, test = [pd.read_parquet(f"data/processed/{part}.parquet") for part in ("train", "test")]
    assert not set(train[GROUP]) & set(test[GROUP])
    y = test[TARGET].to_numpy()
    tuning = pd.read_csv("reports/experiments.csv")
    row = tuning.loc[tuning["experiment"].eq("CatBoost (после подбора)")].iloc[0]
    tuned = make_pipeline(CatBoostModel(**json.loads(row["params"]), random_seed=SEED, thread_count=4),
                          catboost=True, scale=False).fit(train, train[TARGET])
    baseline = GroupMedianRegressor().fit(train, train[TARGET])
    preds = {
        "overall_median": np.full(len(test), train[TARGET].median()),
        "district_median": baseline.predict(test),
        "v1": model.predict(test),
        "tuned": tuned.predict(test),
    }
    scores = {name: summarize(y, pred) for name, pred in preds.items()}
    shap = explain(model, test)
    parts, ranks, market, repair = batches(model, train, test, config, transform, scores["v1"]["mape"])
    results = {
        "n_train": len(train), "n_test": len(test), "test_houses": int(test[GROUP].nunique()),
        "model_sha256": sha256(modelfile), "cv": metadata["cv"], "tuned_cv": float(row["mape"]),
        "limits": {"mape": MAPE_LIMIT, "hit10": HIT_LIMIT, "gain": MIN_GAIN,
                   "max_batch_increase": MAX_BATCH_INCREASE},
        "metrics": scores, "bootstrap": grouped_bootstrap(y, preds, test[GROUP]),
        "slices": slices(test, preds["v1"]),
        "explain": diagnostics(model, test, y, preds["v1"], shap),
        "perturb": perturb(model, test, y), "demo": demo(config, transform), "batches": parts,
    }
    (OUT / "summary.json").write_text(json.dumps(results, ensure_ascii=False, indent=2, allow_nan=False) + "\n")
    pd.DataFrame({"actual": y, "prediction": preds["v1"]}).to_csv(OUT / "diagnostic_points.csv", index=False)
    pd.DataFrame(ranks, columns=["batch", "district", "n", "feature", "mean_abs_shap_log"]).to_csv(
        OUT / "district_factors.csv", index=False)
    pd.DataFrame(market, columns=["batch", "level", "location", "batch_n", "window_n",
                                "median_30d", "change_pct", "overpriced_pct"]).to_csv(
        OUT / "market_indicators.csv", index=False)
    pd.DataFrame(repair, columns=["batch", "district", "n_design", "n_cosmetic", "repair_premium_rub_m2"]).to_csv(
        OUT / "repair_premium.csv", index=False)
    print(json.dumps({"test": scores, "batches": [[r["batch"], r["mape"], r["hit10"]] for r in parts]},
                     ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
