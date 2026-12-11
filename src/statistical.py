"""ARIMA on scaled log prices and a one-session GARCH risk extension."""
from time import perf_counter
import warnings

from arch import arch_model
import numpy as np
import pandas as pd
from scipy.stats import norm, t as student
from statsmodels.stats.diagnostic import acorr_ljungbox, het_arch
from statsmodels.tools.sm_exceptions import InterpolationWarning
from statsmodels.tsa.arima.model import ARIMA
from statsmodels.tsa.stattools import adfuller, kpss

from src.bid import HORIZONS, OUT, blocks, origins, predictions, save_json


def fit_arima(z, order, drift):
    return ARIMA(z, order=order, trend="t" if drift else "n").fit()


def arima_walk(d, audit, order, drift, split, distribution=None):
    z = 100 * np.log(d.GiaDieuChinh.to_numpy())
    parts, risks, convergence = [], [], []
    for block in blocks(origins(d, audit, split)):
        start = block[0]
        fit = fit_arima(z[:start + 1], order, drift)
        convergence.append(bool(fit.mle_retvals["converged"]))
        constant = np.mean(fit.resid[20:] ** 2)
        if distribution:
            volatility = arch_model(fit.resid[20:], mean="Zero", p=1, q=1,
                                    dist=distribution).fit(disp="off", show_warning=False)
            if volatility.convergence_flag != 0:
                raise RuntimeError(f"GARCH convergence failure at {d.index[start]}")
            pars = volatility.params
            v = float(volatility.forecast(horizon=1, reindex=False).variance.iloc[-1, 0])
            nu = pars.get("nu")
            quantile = norm.ppf(.95) if nu is None else student.ppf(.95, nu) * np.sqrt((nu - 2) / nu)
        for i in block:
            forecast = fit.get_forecast(steps=max(HORIZONS))
            ci = forecast.conf_int(alpha=.1)
            mu = forecast.predicted_mean
            origin = np.array([i])
            for h in HORIZONS:
                parts.append(predictions(d, origin, h, (mu[h - 1] - z[i]) / 100,
                                         "ARIMA", d.index[start], *np.exp(ci[h - 1] / 100)))
            if distribution:
                shock = z[i + 1] - mu[0]
                low, high = np.exp((mu[0] + np.array([-1, 1]) * quantile * np.sqrt(v)) / 100)
                risks.append(dict(date=d.index[i + 1], proxy=shock**2, garch=v, constant=constant,
                                  lower=low, upper=high))
                v = pars["omega"] + pars["alpha[1]"] * shock**2 + pars["beta[1]"] * v
            if i < block[-1]:
                # Keep the full time index for integrated models with a linear trend.
                next_price = z[i + 1:i + 2]
                fit = fit.append(next_price, refit=False) if drift else fit.extend(next_price)
    return pd.concat(parts, ignore_index=True), pd.DataFrame(risks), convergence


def run_arima(d, audit):
    started = perf_counter()
    z = 100 * np.log(d.GiaDieuChinh.iloc[:audit["train_end"]].to_numpy())
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", InterpolationWarning)
        stationarity = {label: dict(adf=float(adfuller(series)[1]), kpss=float(kpss(series, nlags="auto")[1]))
                        for label, series in [("log_price", z), ("log_return", np.diff(z))]}
    screening = []
    for p, q in ((0, 0), (1, 0), (0, 1), (2, 0), (0, 2), (1, 1)):
        for drift in (False, True):
            order = (p, 1, q)
            fit = fit_arima(z, order, drift)
            screening.append((fit.bic, order, drift, bool(fit.mle_retvals["converged"])))
    trials = []
    valid = [row for row in screening if row[3]]
    for bic, order, drift, _ in sorted(valid)[:4]:
        val, _, converged = arima_walk(d, audit, order, drift, "validation")
        ratio = (val.actual_price - val.predicted_price).abs().groupby(val.horizon).mean() / (
            (val.actual_price - val.origin_price).abs().groupby(val.horizon).mean())
        trials.append(dict(bic=bic, order=order, drift=drift, validation_score=float(ratio.mean()),
                           nonconverged=converged.count(False)))
    chosen = min((row for row in trials if row["nonconverged"] == 0),
                 key=lambda row: row["validation_score"])
    first = fit_arima(z, chosen["order"], chosen["drift"])
    resid = first.resid[20:]
    dof = chosen["order"][0] + chosen["order"][2]
    diag = dict(ljung_box=float(acorr_ljungbox(resid, lags=[10], model_df=dof).lb_pvalue.iloc[0]),
                arch_lm=float(het_arch(resid, nlags=10, ddof=dof)[1]),
                squared_ljung_box=float(acorr_ljungbox(resid**2, lags=[10]).lb_pvalue.iloc[0]))
    distribution = None
    if diag["arch_lm"] < .05 and diag["squared_ljung_box"] < .05:
        candidates = {dist: arch_model(resid, mean="Zero", p=1, q=1, dist=dist).fit(
            disp="off", show_warning=False) for dist in ("normal", "t")}
        distribution = min((dist for dist in candidates if candidates[dist].convergence_flag == 0),
                           key=lambda dist: candidates[dist].bic)
        standardized = candidates[distribution].std_resid
        diag["garch_arch_lm"] = float(het_arch(standardized, nlags=10)[1])
        diag["garch_ljung_box"] = float(acorr_ljungbox(standardized, lags=[10]).lb_pvalue.iloc[0])
        diag["garch_squared_ljung_box"] = float(acorr_ljungbox(
            standardized**2, lags=[10]).lb_pvalue.iloc[0])
        diag["garch_bic"] = {dist: float(fit.bic) for dist, fit in candidates.items()}
    p, risk, converged = arima_walk(d, audit, chosen["order"], chosen["drift"], "test", distribution)
    p.to_csv(OUT / "arima.csv", index=False)
    if distribution:
        risk.to_csv(OUT / "garch_risk.csv", index=False)
    meta = dict(stationarity=stationarity, chosen=chosen, diagnostics=diag,
                garch_distribution=distribution, test_nonconverged=converged.count(False),
                elapsed_seconds=perf_counter() - started)
    save_json("arima", meta)
    return p, risk, meta, pd.DataFrame(trials), resid
