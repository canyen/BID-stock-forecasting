"""Compare aligned test predictions and publish a data-backed Markdown report."""
from importlib.metadata import version
import json

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.bid import FIG, HORIZONS, OUT, ROOT, SEED, load, origins, scores, save_json

FILES = ("baselines", "arima", "xgboost", "random_forest")
MODELS = ["Naive", "Drift", "ARIMA", "XGBoost", "Random Forest"]


def block_ci(delta, length):
    rng = np.random.default_rng(SEED)
    n = len(delta)
    starts = rng.integers(n, size=(2500, int(np.ceil(n / length))))
    indices = ((starts[:, :, None] + np.arange(length)) % n).reshape(2500, -1)[:, :n]
    return np.quantile(delta[indices].mean(axis=1), [.025, .975])


def compare(d, audit):
    p = pd.concat([pd.read_csv(OUT / f"{key}.csv", parse_dates=["origin", "date", "fit_end_date"])
                   for key in FILES], ignore_index=True)
    assert p.model.nunique() == len(MODELS)
    assert not p.duplicated(["model", "origin", "horizon"]).any()
    assert (p.fit_end_date <= p.origin).all() and (p.origin < p.date).all()
    idx = origins(d, audit, "test")
    p["abs_error"] = (p.actual_price - p.predicted_price).abs()
    vol = d.volatility_20
    threshold = vol.iloc[:audit["train_end"]].median()
    p["regime"] = np.where(p.origin.map(vol) > threshold, "Cao", "Thấp")
    p["quarter"] = p.date.dt.to_period("Q").astype(str)
    scale = d.GiaDieuChinh.iloc[:audit["train_end"]].diff().abs().mean()
    rows = []
    for h in HORIZONS:
        same = p[p.horizon == h]
        base = same[same.model == "Naive"].set_index("origin").sort_index()
        for name in MODELS:
            g = same[same.model == name].set_index("origin").sort_index()
            assert g.index.equals(d.index[idx].rename("origin"))
            assert (g.date.to_numpy() == d.index[idx + h].to_numpy()).all()
            np.testing.assert_allclose(g.actual_price, d.GiaDieuChinh.iloc[idx + h])
            assert np.isfinite(g.predicted_price).all() and (g.predicted_price > 0).all()
            # XGBoost returns float32; CSV is reloaded as float64 before this check.
            np.testing.assert_allclose(g.origin_price * np.exp(g.predicted_return), g.predicted_price,
                                       rtol=2 * np.finfo(np.float32).eps)
            metrics = scores(g, scale)
            delta = (g.abs_error - base.abs_error).to_numpy()
            lo, hi = block_ci(delta, max(20, 2 * h))
            rows.append(dict(model=name, horizon=h, **metrics,
                             improvement=100 * (1 - metrics["MAE"] / base.abs_error.mean()),
                             delta_low=lo, delta_high=hi))
    return p, pd.DataFrame(rows)


def comparison_plot(table):
    fig, axes = plt.subplots(1, 3, figsize=(13, 4), sharey=True, layout="constrained")
    for ax, (h, rows) in zip(axes, table.groupby("horizon")):
        rows = rows.set_index("model").loc[MODELS]
        ax.barh(rows.index, rows.improvement, color=np.where(rows.improvement >= 0, "#0e7490", "#b45309"))
        ax.axvline(0, c="#334155", lw=.9)
        ax.set(title=f"{h} phiên", xlabel="Giảm MAE so với Naive (%)")
    fig.savefig(FIG / "model_comparison.png", dpi=145, bbox_inches="tight")
    plt.close(fig)


def build_report():
    d, audit = load()
    p, table = compare(d, audit)
    p.to_csv(OUT / "test_forecasts.csv", index=False)
    table.to_csv(OUT / "test_metrics.csv", index=False)
    stability = p.groupby(["horizon", "model", "quarter"]).abs_error.mean().reset_index()
    stability.to_csv(OUT / "quarterly_mae.csv", index=False)
    regimes = p.groupby(["horizon", "model", "regime"]).abs_error.agg(["mean", "size"])
    regimes.to_csv(OUT / "regime_mae.csv")
    comparison_plot(table)
    from xgboost import __version__ as xgb_version

    save_json("versions", {**{name: version(name) for name in
                             ("pandas", "numpy", "statsmodels", "arch", "scikit-learn", "matplotlib")},
                           "xgboost": xgb_version})
    arima = json.loads((OUT / "arima.json").read_text(encoding="utf-8"))
    diag = arima["diagnostics"]
    stationarity = arima["stationarity"]
    order, drift = arima["chosen"]["order"], arima["chosen"]["drift"]
    direction = "có drift" if drift else "không drift"
    lines = [
        "# So sánh mô hình dự báo giá BID", "",
        "## Dữ liệu và cách đánh giá", "",
        f"Giá mục tiêu là giá điều chỉnh trong file Excel, gồm {len(d):,} phiên. Các chỉ số giá dùng đơn vị gốc của file. "
        f"Audit ghi nhận {audit['ohlc_flags']} phiên có cờ bất nhất OHLC và {audit['zero_volume']} phiên có khối lượng bằng 0.", "",
        "| Tập | Bắt đầu | Kết thúc | Số phiên |", "|---|---|---|---:|",
    ]
    for name, g in d.groupby("split", sort=False):
        lines.append(f"| {name} | {g.index.min().date()} | {g.index.max().date()} | {len(g)} |")
    if audit["ohlc_dates"]:
        dates = ", ".join(audit["ohlc_dates"])
        lines += ["", f"Cờ OHLC xuất hiện ở các ngày {dates}. Các phiên này được giữ trong chuỗi và "
                  "ngày cụ thể được lưu trong audit để đối chiếu với dữ liệu nguồn."]
    lines += [
        "", f"Mỗi chân trời có {len(origins(d, audit, 'test'))} mốc test chung. Dự báo sau khi đóng cửa phiên t. "
        "Mô hình dùng cửa sổ lịch sử mở rộng, cập nhật tham số mỗi 20 mốc và chốt cấu hình theo validation. "
        "ARIMA dự báo log giá nhiều bước. Hai mô hình cây dự báo trực tiếp lợi suất log tích lũy của từng chân trời. "
        "Naive giữ nguyên giá tại mốc phát hành, còn Drift dùng lợi suất log trung bình đã quan sát.", "",
        "![Giá, khối lượng, lợi suất và độ biến động theo tập](../outputs/figures/data_splits.png)", "",
        "## Kết quả ngoài mẫu", "",
        "| Phiên | Mô hình | MAE ↓ | RMSE ↓ | sMAPE (%) ↓ | MASE ↓ | Giảm MAE so với Naive (%) ↑ | Đúng hướng (%) ↑ |",
        "|---:|---|---:|---:|---:|---:|---:|---:|",
    ]
    for r in table.itertuples():
        hit = "—" if r.model == "Naive" else f"{r.direction_pct:.2f}"
        lines.append(f"| {r.horizon} | {r.model} | {r.MAE:.3f} | {r.RMSE:.3f} | {r.sMAPE:.2f} | "
                     f"{r.MASE:.2f} | {r.improvement:+.2f} | {hit} |")
    lines += [
        "", "MASE dùng sai số Naive một phiên trên train làm mẫu số. Cột giảm MAE dùng Naive cùng chân trời trên test. "
        "Tỷ lệ đúng hướng tính trên các phiên có giá thay đổi. Naive luôn dự báo đi ngang nên cột này để trống.", "",
        "![Mức cải thiện MAE so với Naive theo chân trời](../outputs/figures/model_comparison.png)", "",
        "## Kết quả này có ý nghĩa gì?", "",
    ]
    for h, subset in table.groupby("horizon"):
        selected = subset[subset.model.isin(MODELS[2:])]
        best = selected.loc[selected.MAE.idxmin()]
        rmse = selected.loc[selected.RMSE.idxmin()]
        sign = selected.loc[selected.direction_pct.idxmax()]
        sign_leaders = ", ".join(selected.loc[np.isclose(selected.direction_pct,
                                                         sign.direction_pct), "model"])
        g = p[(p.horizon == h) & (p.model == best.model)]
        market_up = 100 * (g.actual_return[g.actual_return.abs() > 1e-12] > 0).mean()
        change = "thấp" if best.improvement > 0 else "cao"
        evidence = ("khoảng nằm hoàn toàn dưới 0" if best.delta_high < 0 else
                    "khoảng nằm hoàn toàn trên 0" if best.delta_low > 0 else "khoảng chứa 0")
        lines.append(f"- **{h} phiên.** Trong ba mô hình, {best.model} có MAE thấp nhất ({best.MAE:.3f}), "
                     f"{change} hơn Naive {abs(best.improvement):.2f}%. "
                     f"Khoảng bootstrap 95% cho chênh lệch MAE là [{best.delta_low:+.5f}, {best.delta_high:+.5f}] "
                     f"và {evidence}. RMSE thấp nhất trong ba mô hình thuộc về {rmse.model}. "
                     f"Tỷ lệ đúng hướng cao nhất thuộc về {sign_leaders} "
                     f"({sign.direction_pct:.2f}%), trong khi tỷ lệ phiên tăng trong các quan sát có biến động là {market_up:.2f}%.")
    established = table[table.model.isin(MODELS[2:]) & (table.delta_high < 0)]
    if established.empty:
        conclusion = (
            "Trên mẫu test này, các khoảng bootstrap chưa cho thấy mô hình nào giảm MAE rõ ràng "
            "so với Naive. Giá hiện tại vẫn là mốc tham chiếu thực tế khi cần một dự báo điểm đơn giản."
        )
    else:
        pairs = ", ".join(f"{r.model} ở {r.horizon} phiên" for r in established.itertuples())
        conclusion = f"Các trường hợp có khoảng chênh lệch MAE hoàn toàn dưới 0 gồm {pairs}."
    lines += [
        "", conclusion, "",
        "Bootstrap lấy lại mẫu chênh lệch lỗi theo khối tròn 20 mốc cho dự báo 1 và 5 phiên, "
        "40 mốc cho dự báo 20 phiên. Các khoảng mang tính thăm dò vì có nhiều phép so sánh và các chân trời chồng lấn.", "",
        "MAE phản ánh sai lệch điển hình theo đơn vị giá trong file. RMSE nhạy với các lần dự báo lệch lớn. "
        "Độ chính xác hướng chỉ phản ánh dấu của thay đổi và chưa tính độ lớn biến động, phí hay trượt giá. "
        "Một đường dự báo sát đường giá có thể chủ yếu phản ánh thông tin từ giá tại mốc xuất phát. "
        "Để đánh giá phần giá trị gia tăng, hãy đối chiếu với Naive cùng chân trời.", "",
        "### Một dự báo lịch sử đọc như thế nào?", "",
    ]
    one = p[(p.horizon == 1) & (p.model.isin(MODELS[2:]))].copy()
    example = one[one.origin == one.origin.max()]
    sample = example.iloc[0]
    lines += [
        f"Sau phiên {sample.origin.date()}, giá điều chỉnh quan sát được là {sample.origin_price:.2f}. "
        f"Giá thực tế phiên {sample.date.date()} là {sample.actual_price:.2f}. "
        "Bảng dưới trình bày các dự báo ngoài mẫu mô phỏng từ mốc đó.", "",
        "| Mô hình | Giá dự báo | Khoảng 90% | Sai lệch tuyệt đối |",
        "|---|---:|---:|---:|",
    ]
    for r in example.itertuples():
        lines.append(f"| {r.model} | {r.predicted_price:.2f} | {r.lower:.2f}–{r.upper:.2f} | {r.abs_error:.2f} |")
    lines += [
        "",
        "### Độ ổn định và khoảng dự báo", "",
        "| Mô hình | MAE 1 phiên, biến động thấp (n) | MAE 1 phiên, biến động cao (n) | Khoảng MAE theo quý, 1 phiên |",
        "|---|---:|---:|---:|",
    ]
    for name in MODELS:
        low, high = regimes.loc[(1, name, "Thấp")], regimes.loc[(1, name, "Cao")]
        vals = stability[(stability.horizon == 1) & (stability.model == name)].abs_error
        lines.append(f"| {name} | {low['mean']:.3f} ({int(low['size'])}) | "
                     f"{high['mean']:.3f} ({int(high['size'])}) | {vals.min():.3f}–{vals.max():.3f} |")
    lines += [
        "", "Chế độ biến động dùng độ lệch chuẩn lợi suất 20 phiên quan sát tại mốc phát hành, "
        "với ngưỡng trung vị lấy từ train. Các quý đầu và cuối có thể chỉ có một phần số phiên.", "",
        "| Phiên | Mô hình | Bao phủ 90% quan sát (%) | Độ rộng TB | Interval score ↓ |",
        "|---:|---|---:|---:|---:|",
    ]
    for r in table.dropna(subset=["coverage_pct"]).itertuples():
        lines.append(f"| {r.horizon} | {r.model} | {r.coverage_pct:.2f} | {r.width:.3f} | {r.interval_score:.3f} |")
    lines += [
        "", "Khoảng ARIMA được chuyển từ log giá. Khoảng của hai mô hình cây dùng phân vị sai số lợi suất tuyệt đối "
        "trên chính validation dùng để chọn cấu hình. Độ rộng cần đọc cùng độ bao phủ test và interval score, "
        "vốn phạt các lần giá nằm ngoài khoảng.", "",
        "### ARIMA và GARCH", "",
        f"ARIMA{tuple(order)} {direction}. Trên train, Ljung–Box của phần dư có p = {diag['ljung_box']:.3g}, "
        f"ARCH-LM có p = {diag['arch_lm']:.3g} và Ljung–Box của phần dư bình phương có p = {diag['squared_ljung_box']:.3g}.",
        "", f"Trên log giá, ADF có p = {stationarity['log_price']['adf']:.3g} và KPSS có "
        f"p báo cáo = {stationarity['log_price']['kpss']:.3g}. Trên sai phân log giá, "
        f"ADF có p = {max(stationarity['log_return']['adf'], 1e-16):.3g} hoặc nhỏ hơn nếu chạm độ chính xác số, "
        f"và KPSS có p báo cáo = {stationarity['log_return']['kpss']:.3g}. "
        "Các p-value KPSS ở biên bảng tra được hiển thị theo giá trị thư viện trả về.",
    ]
    if order == [0, 1, 0] and drift:
        lines += ["", "Bậc được chọn tương ứng với bước đi ngẫu nhiên có drift trên log giá. "
                  "Dự báo điểm vì vậy gần baseline Drift. Sai khác chủ yếu đến từ thời điểm cập nhật hệ số."]
    if arima["garch_distribution"]:
        risk = pd.read_csv(OUT / "garch_risk.csv")
        g = p[(p.model == "ARIMA") & (p.horizon == 1)].sort_values("date").reset_index(drop=True)
        assert (pd.to_datetime(risk.date) == g.date).all()
        before = scores(g)
        after = scores(g.assign(lower=risk.lower, upper=risk.upper))
        qlike = {name: (np.log(risk[name]) + risk.proxy / risk[name]).mean() for name in ("constant", "garch")}
        lines += [
            "", f"GARCH(1,1) dùng phân phối **{arima['garch_distribution']}** do BIC trên train. "
            f"ARCH-LM sau chuẩn hóa có p = {diag['garch_arch_lm']:.3g}. Trên test 1 phiên, QLIKE "
            f"của GARCH là {qlike['garch']:.3f}, so với {qlike['constant']:.3f} của phương sai cố định "
            "theo lần fit (thấp hơn tốt hơn). Proxy là bình phương sai số lợi suất một phiên của ARIMA.",
            "", f"Khoảng 90% có độ bao phủ {after['coverage_pct']:.2f}% với GARCH và "
            f"{before['coverage_pct']:.2f}% với ARIMA. Độ rộng trung bình tương ứng là {after['width']:.3f} và "
            f"{before['width']:.3f}, interval score là {after['interval_score']:.3f} và {before['interval_score']:.3f}. "
            "Dự báo điểm vẫn lấy từ ARIMA. GARCH cung cấp thêm ước lượng độ bất định ở chân trời một phiên.",
            "", "![Dự báo phương sai một phiên](../outputs/figures/garch_risk.png)",
        ]
    else:
        lines += ["", "Tiêu chí chẩn đoán trên train chưa ủng hộ chạy GARCH trong cấu hình này."]
    lines += ["", "### Mô hình cây và giới hạn áp dụng", ""]
    for key, name in [("xgboost", "XGBoost"), ("random_forest", "Random Forest")]:
        imp = pd.read_csv(OUT / f"{key}_importance.csv", index_col=0).delta_mae
        top = ", ".join(f"`{label}` ({val:+.4f})" for label, val in imp.head(3).items())
        lines.append(f"- **{name}.** Ba biến đứng đầu theo mức tăng MAE khi xáo trộn khối trên validation 1 phiên gồm {top}. "
                     "Điểm số phản ánh độ phụ thuộc của lần fit này và có thể bị chia sẻ giữa các biến tương quan.")
    runtime = [
        (name, json.loads((OUT / f"{key}.json").read_text(encoding="utf-8"))["elapsed_seconds"])
        for name, key in zip(MODELS[2:], FILES[1:])
    ]
    times = ", ".join(f"{name} {seconds:.1f} giây" for name, seconds in runtime)
    lines += [
        "", f"Thời gian xử lý trong lần chạy này là {times}. Số đo gồm tìm cấu hình, "
        "backtest và chẩn đoán hoặc phân tích biến tương ứng, tùy mô hình.",
        "", "Kết quả áp dụng cho một mã và mẫu lịch sử kết thúc tháng 12/2025. Nguồn chưa có lịch sử phiên bản giá "
        "điều chỉnh tại từng thời điểm, nên backtest sử dụng bản chụp hồi cứu. Báo cáo đo sai số dự báo lịch sử "
        "và chưa lượng hóa hiệu quả giao dịch sau chi phí. Khoảng dự báo hỗ trợ mô tả kịch bản giá trong mẫu nghiên cứu.", "",
        "[Dự báo theo từng mốc](../outputs/test_forecasts.csv) · [Chỉ số đầy đủ](../outputs/test_metrics.csv) · "
        "[MAE theo quý](../outputs/quarterly_mae.csv) · [MAE theo chế độ](../outputs/regime_mae.csv)", "",
        "[Tham khảo về rolling-origin cross-validation](https://otexts.com/fpptr/tscv.html) · "
        "[Tham khảo về dự báo phương sai GARCH](https://arch.readthedocs.io/en/stable/univariate/univariate_volatility_forecasting.html)", "",
    ]
    report = ROOT / "reports" / "model_comparison.md"
    report.parent.mkdir(exist_ok=True)
    report.write_text("\n".join(lines), encoding="utf-8")
    return report
