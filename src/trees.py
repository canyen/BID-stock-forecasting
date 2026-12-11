"""Direct, horizon-specific return models with walk-forward tuning."""
from time import perf_counter

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from xgboost import XGBRegressor

from src.bid import HORIZONS, OUT, SEED, blocks, origins, predictions, save_json

GRIDS = {
    "XGBoost": [
        dict(n_estimators=250, max_depth=2, learning_rate=.025, min_child_weight=12,
             subsample=.85, colsample_bytree=.85, reg_alpha=.02, reg_lambda=5),
        dict(n_estimators=350, max_depth=3, learning_rate=.035, min_child_weight=20,
             subsample=.8, colsample_bytree=.7, reg_alpha=.05, reg_lambda=8),
    ],
    "Random Forest": [
        dict(n_estimators=100, max_depth=3, min_samples_leaf=32, min_samples_split=64,
             max_features=.7, bootstrap=True),
        dict(n_estimators=140, max_depth=5, min_samples_leaf=22, min_samples_split=45,
             max_features=.6, bootstrap=False),
    ],
}


def fit_tree(name, x, y, cutoff, h, params):
    # At cutoff t, row i is eligible only when its outcome i+h is already known.
    end = cutoff - h + 1
    eligible = np.arange(61, end)
    assert eligible.max() + h <= cutoff and np.isfinite(y.iloc[eligible]).all()
    if name == "Random Forest":
        model = RandomForestRegressor(**params, n_jobs=2, random_state=SEED)
        return model.fit(x.iloc[eligible], y.iloc[eligible]), params["n_estimators"]
    hold_start = int(.85 * end)
    inner_train = eligible[eligible + h < hold_start]
    inner_valid = eligible[eligible >= hold_start]
    base = dict(objective="reg:squarederror", eval_metric="mae", n_jobs=2,
                random_state=SEED, tree_method="hist")
    selector = XGBRegressor(**base, **params, early_stopping_rounds=20)
    selector.fit(x.iloc[inner_train], y.iloc[inner_train],
                 eval_set=[(x.iloc[inner_valid], y.iloc[inner_valid])], verbose=False)
    rounds = selector.best_iteration + 1
    model = XGBRegressor(**base, **(params | {"n_estimators": rounds}))
    return model.fit(x.iloc[eligible], y.iloc[eligible]), rounds


def evaluate(d, audit, name, h, params, split, radius=None):
    x, y = d[audit["features"]], d[f"target_{h}"]
    parts, rounds = [], []
    for idx in blocks(origins(d, audit, split)):
        t = idx[0]
        model, n = fit_tree(name, x, y, t, h, params)
        pred = model.predict(x.iloc[idx])
        price = d.GiaDieuChinh.iloc[idx].to_numpy() * np.exp(pred)
        bounds = (np.nan, np.nan) if radius is None else (
            price * np.exp(-radius), price * np.exp(radius))
        parts.append(predictions(d, idx, h, pred, name, d.index[t], *bounds))
        rounds.append(n)
    return pd.concat(parts, ignore_index=True), rounds


def block_importance(d, audit, name, params):
    h = 1
    idx = origins(d, audit, "validation")
    x, y = d[audit["features"]], d.target_1
    model, _ = fit_tree(name, x, y, idx[0], h, params)
    sample = x.iloc[idx].copy()
    actual, anchor = d.GiaDieuChinh.iloc[idx + 1].to_numpy(), d.GiaDieuChinh.iloc[idx].to_numpy()
    base = np.abs(actual - anchor * np.exp(model.predict(sample))).mean()
    groups = np.array_split(np.arange(len(sample)), len(sample) // 10)
    rng = np.random.default_rng(SEED)
    shifts = [np.concatenate([groups[i] for i in rng.permutation(len(groups))]) for _ in range(12)]
    result = {}
    for feature in sample:
        permuted = sample.copy()
        losses = []
        for order in shifts:
            permuted[feature] = sample[feature].to_numpy()[order]
            losses.append(np.abs(actual - anchor * np.exp(model.predict(permuted))).mean() - base)
        result[feature] = np.mean(losses)
    return pd.Series(result).sort_values(ascending=False)


def run_tree(d, audit, name):
    started = perf_counter()
    key = name.lower().replace(" ", "_")
    results, tuning, chosen = [], [], {}
    for h in HORIZONS:
        trials = []
        for params in GRIDS[name]:
            val, _ = evaluate(d, audit, name, h, params, "validation")
            mae = (val.actual_price - val.predicted_price).abs().mean()
            trials.append((mae, params, val))
            tuning.append({"horizon": h, "validation_mae": mae, **params})
        mae, params, val = min(trials, key=lambda row: row[0])
        radius = float(np.quantile(abs(val.actual_return - val.predicted_return), .9, method="higher"))
        test, rounds = evaluate(d, audit, name, h, params, "test", radius)
        results.append(test)
        chosen[str(h)] = dict(params=params, validation_mae=mae, radius=radius, fit_rounds=rounds)
    p = pd.concat(results, ignore_index=True)
    importance = block_importance(d, audit, name, chosen["1"]["params"])
    p.to_csv(OUT / f"{key}.csv", index=False)
    importance.to_csv(OUT / f"{key}_importance.csv", header=["delta_mae"])
    save_json(key, dict(chosen=chosen, elapsed_seconds=perf_counter() - started))
    return p, pd.DataFrame(tuning), importance
