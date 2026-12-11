"""Shared time alignment, scoring and plots for the BID notebooks."""
from pathlib import Path
import json

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs"
FIG = OUT / "figures"
HORIZONS = (1, 5, 20)
REFIT = 20
SEED = 42
plt.style.use("seaborn-v0_8-whitegrid")
plt.rcParams["figure.dpi"] = 105


def features(d):
    r = np.log(d.GiaDieuChinh).diff()
    result = pd.DataFrame({"return_0": r}, index=d.index)
    for lag in (1, 2, 3, 5, 10, 20, 60):
        result[f"return_lag_{lag}"] = r.shift(lag)
    for w in (5, 10, 20, 60):
        result[f"momentum_{w}"] = r.rolling(w).sum()
        result[f"volatility_{w}"] = r.rolling(w).std()
        denominator = d.KhoiLuongKhopLenh.rolling(w).mean()
        result[f"relative_volume_{w}"] = d.KhoiLuongKhopLenh / denominator.where(denominator > 0)
    result["intraday_range"] = (d.GiaCaoNhat - d.GiaThapNhat) / d.GiaDongCua
    result["volume_change"] = np.log1p(d.KhoiLuongKhopLenh).diff()
    return result


def prepare():
    file = ROOT / "LichSuGia_BID_01_01_2015_12_31_2025.xlsx"
    d = pd.read_excel(file, sheet_name="Demo")
    d["Ngay"] = pd.to_datetime(d.Ngay, format="%d/%m/%Y", errors="raise")
    d = d.sort_values("Ngay").set_index("Ngay", verify_integrity=True)
    numeric = d.columns.drop("ThayDoi")
    d[numeric] = d[numeric].apply(pd.to_numeric, errors="raise")
    price = ["GiaDieuChinh", "GiaDongCua", "GiaMoCua", "GiaCaoNhat", "GiaThapNhat"]
    assert d.index.notna().all() and d.index.is_monotonic_increasing
    assert np.isfinite(d[numeric]).all().all()
    assert (d[price] > 0).all().all() and (d.KhoiLuongKhopLenh >= 0).all()
    bounds = d[["GiaMoCua", "GiaDongCua"]]
    bad = (d.GiaThapNhat > bounds.min(axis=1) + 1e-8) | (d.GiaCaoNhat < bounds.max(axis=1) - 1e-8)
    x = features(d)
    cutoff = len(d) // 2
    changed = d.copy()
    changed.iloc[cutoff + 1:, changed.columns.get_loc("GiaDieuChinh")] *= 2
    pd.testing.assert_frame_equal(x.iloc[:cutoff + 1], features(changed).iloc[:cutoff + 1])
    logp = np.log(d.GiaDieuChinh)
    frame = d.join(x)
    for h in HORIZONS:
        frame[f"target_{h}"] = logp.shift(-h) - logp
    np.testing.assert_allclose(
        d.GiaDieuChinh.iloc[:-20] * np.exp(frame.target_20.iloc[:-20]),
        d.GiaDieuChinh.iloc[20:].to_numpy(),
    )
    train_end, test_start = int(.70 * len(d)), int(.85 * len(d))
    frame["split"] = np.repeat(["train", "validation", "test"],
                               [train_end, test_start - train_end, len(d) - test_start])
    OUT.mkdir(exist_ok=True)
    frame.to_csv(OUT / "prepared.csv", index_label="date")
    audit = dict(rows=len(d), missing_numeric=int(d[numeric].isna().sum().sum()),
                 zero_volume=int(d.KhoiLuongKhopLenh.eq(0).sum()), ohlc_flags=int(bad.sum()),
                 ohlc_dates=d.index[bad].strftime("%Y-%m-%d").tolist(),
                 train_end=train_end, test_start=test_start, features=x.columns.tolist())
    save_json("data_audit", audit)
    return frame, audit


def save_json(name, obj):
    (OUT / f"{name}.json").write_text(json.dumps(obj, indent=2, ensure_ascii=False), encoding="utf-8")


def load():
    d = pd.read_csv(OUT / "prepared.csv", index_col="date", parse_dates=True)
    return d, json.loads((OUT / "data_audit.json").read_text(encoding="utf-8"))


def origins(d, audit, split):
    start, stop = (
        (audit["train_end"], audit["test_start"]) if split == "validation"
        else (audit["test_start"], len(d))
    )
    return np.arange(start - 1, stop - max(HORIZONS))


def blocks(indices):
    for start in range(0, len(indices), REFIT):
        yield indices[start:start + REFIT]


def predictions(d, idx, h, log_return, model, fit, lower=np.nan, upper=np.nan):
    origin_price = d.GiaDieuChinh.iloc[idx].to_numpy()
    actual = d.GiaDieuChinh.iloc[idx + h].to_numpy()
    return pd.DataFrame(dict(origin=d.index[idx], date=d.index[idx + h], horizon=h,
                             model=model, origin_price=origin_price, actual_price=actual,
                             predicted_price=origin_price * np.exp(log_return),
                             actual_return=np.log(actual / origin_price), predicted_return=log_return,
                             lower=lower, upper=upper, fit_end_date=fit))


def baselines(d, audit):
    idx = origins(d, audit, "test")
    p = np.log(d.GiaDieuChinh.to_numpy())
    parts = []
    for h in HORIZONS:
        parts.append(predictions(d, idx, h, 0.0, "Naive", d.index[idx]))
        parts.append(predictions(d, idx, h, h * (p[idx] - p[0]) / idx, "Drift", d.index[idx]))
    return pd.concat(parts, ignore_index=True)


def scores(g, scale=1.0):
    actual, pred = g.actual_price, g.predicted_price
    error = (actual - pred).abs()
    r = g.actual_return
    nonflat = r.abs() > 1e-12
    result = dict(MAE=error.mean(), RMSE=np.sqrt((error**2).mean()),
                  sMAPE=100 * (2 * error / (actual.abs() + pred.abs())).mean(),
                  MASE=error.mean() / scale, n=len(g), n_direction=int(nonflat.sum()),
                  direction_pct=100 * (np.sign(r[nonflat]) == np.sign(g.predicted_return[nonflat])).mean(),
                  bias=(pred - actual).mean())
    if g.lower.notna().all():
        result.update(coverage_pct=100 * ((actual >= g.lower) & (actual <= g.upper)).mean(),
                      width=(g.upper - g.lower).mean(),
                      interval_score=(g.upper - g.lower + 20 * (g.lower - actual).clip(lower=0)
                                      + 20 * (actual - g.upper).clip(lower=0)).mean())
    return result


def show(fig, name):
    FIG.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIG / f"{name}.png", bbox_inches="tight", dpi=135)
    plt.show()
    plt.close(fig)


def model_plot(p, name):
    fig, axes = plt.subplots(3, 2, figsize=(14, 8), layout="constrained")
    for h, (ax, err) in zip(HORIZONS, axes):
        g = p[p.horizon == h]
        ax.plot(g.date, g.actual_price, color="#172554", label="Thực tế")
        ax.plot(g.date, g.predicted_price, color="#0d9488", alpha=.8, label="Dự báo")
        if g.lower.notna().all():
            ax.fill_between(g.date, g.lower, g.upper, color="#0d9488", alpha=.13, label="Khoảng 90%")
        ax.set(title=f"{name} · {h} phiên", ylabel="Giá điều chỉnh")
        ax.legend(loc="upper left", fontsize=8)
        e = g.predicted_price - g.actual_price
        err.plot(g.date, e, alpha=.7, color="#c2410c", label="Dự báo − thực tế")
        err.plot(g.date, e.abs().rolling(20).mean(), color="#172554", label="MAE 20 mốc")
        err.axhline(0, color="gray", lw=.8)
        err.set(ylabel="Sai số giá")
        err.legend(fontsize=8)
    show(fig, name.lower())
