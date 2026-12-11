# So sánh mô hình dự báo giá BID

## Dữ liệu và cách đánh giá

Giá mục tiêu là giá điều chỉnh trong file Excel, gồm 2,745 phiên. Các chỉ số giá dùng đơn vị gốc của file. Audit ghi nhận 1 phiên có cờ bất nhất OHLC và 0 phiên có khối lượng bằng 0.

| Tập | Bắt đầu | Kết thúc | Số phiên |
|---|---|---|---:|
| train | 2015-01-05 | 2022-09-14 | 1921 |
| validation | 2022-09-15 | 2024-05-13 | 412 |
| test | 2024-05-14 | 2025-12-31 | 412 |

Cờ OHLC xuất hiện ở các ngày 2015-03-20. Các phiên này được giữ trong chuỗi và ngày cụ thể được lưu trong audit để đối chiếu với dữ liệu nguồn.

Mỗi chân trời có 393 mốc test chung. Dự báo sau khi đóng cửa phiên t. Mô hình dùng cửa sổ lịch sử mở rộng, cập nhật tham số mỗi 20 mốc và chốt cấu hình theo validation. ARIMA dự báo log giá nhiều bước. Hai mô hình cây dự báo trực tiếp lợi suất log tích lũy của từng chân trời. Naive giữ nguyên giá tại mốc phát hành, còn Drift dùng lợi suất log trung bình đã quan sát.

![Giá, khối lượng, lợi suất và độ biến động theo tập](../outputs/figures/data_splits.png)

## Kết quả ngoài mẫu

| Phiên | Mô hình | MAE ↓ | RMSE ↓ | sMAPE (%) ↓ | MASE ↓ | Giảm MAE so với Naive (%) ↑ | Đúng hướng (%) ↑ |
|---:|---|---:|---:|---:|---:|---:|---:|
| 1 | Naive | 0.353 | 0.586 | 1.06 | 1.26 | +0.00 | — |
| 1 | Drift | 0.356 | 0.586 | 1.07 | 1.27 | -0.86 | 47.93 |
| 1 | ARIMA | 0.356 | 0.586 | 1.07 | 1.27 | -0.85 | 47.93 |
| 1 | XGBoost | 0.355 | 0.585 | 1.07 | 1.26 | -0.56 | 47.66 |
| 1 | Random Forest | 0.356 | 0.589 | 1.07 | 1.27 | -0.96 | 45.18 |
| 5 | Naive | 0.846 | 1.224 | 2.54 | 3.01 | +0.00 | — |
| 5 | Drift | 0.850 | 1.231 | 2.55 | 3.02 | -0.48 | 51.66 |
| 5 | ARIMA | 0.850 | 1.230 | 2.55 | 3.02 | -0.43 | 51.66 |
| 5 | XGBoost | 0.849 | 1.229 | 2.55 | 3.02 | -0.31 | 51.66 |
| 5 | Random Forest | 0.858 | 1.247 | 2.57 | 3.05 | -1.38 | 49.87 |
| 20 | Naive | 1.536 | 2.006 | 4.62 | 5.47 | +0.00 | — |
| 20 | Drift | 1.574 | 2.053 | 4.69 | 5.60 | -2.46 | 55.13 |
| 20 | ARIMA | 1.572 | 2.051 | 4.69 | 5.59 | -2.32 | 55.13 |
| 20 | XGBoost | 1.558 | 2.036 | 4.65 | 5.54 | -1.39 | 55.13 |
| 20 | Random Forest | 1.693 | 2.171 | 5.01 | 6.02 | -10.21 | 55.13 |

MASE dùng sai số Naive một phiên trên train làm mẫu số. Cột giảm MAE dùng Naive cùng chân trời trên test. Tỷ lệ đúng hướng tính trên các phiên có giá thay đổi. Naive luôn dự báo đi ngang nên cột này để trống.

![Mức cải thiện MAE so với Naive theo chân trời](../outputs/figures/model_comparison.png)

## Kết quả này có ý nghĩa gì?

- **1 phiên.** Trong ba mô hình, XGBoost có MAE thấp nhất (0.355), cao hơn Naive 0.56%. Khoảng bootstrap 95% cho chênh lệch MAE là [-0.00021, +0.00442] và khoảng chứa 0. RMSE thấp nhất trong ba mô hình thuộc về XGBoost. Tỷ lệ đúng hướng cao nhất thuộc về ARIMA (47.93%), trong khi tỷ lệ phiên tăng trong các quan sát có biến động là 47.93%.
- **5 phiên.** Trong ba mô hình, XGBoost có MAE thấp nhất (0.849), cao hơn Naive 0.31%. Khoảng bootstrap 95% cho chênh lệch MAE là [-0.01214, +0.01716] và khoảng chứa 0. RMSE thấp nhất trong ba mô hình thuộc về XGBoost. Tỷ lệ đúng hướng cao nhất thuộc về ARIMA, XGBoost (51.66%), trong khi tỷ lệ phiên tăng trong các quan sát có biến động là 51.66%.
- **20 phiên.** Trong ba mô hình, XGBoost có MAE thấp nhất (1.558), cao hơn Naive 1.39%. Khoảng bootstrap 95% cho chênh lệch MAE là [-0.08323, +0.12461] và khoảng chứa 0. RMSE thấp nhất trong ba mô hình thuộc về XGBoost. Tỷ lệ đúng hướng cao nhất thuộc về ARIMA, XGBoost, Random Forest (55.13%), trong khi tỷ lệ phiên tăng trong các quan sát có biến động là 55.13%.

Trên mẫu test này, các khoảng bootstrap chưa cho thấy mô hình nào giảm MAE rõ ràng so với Naive. Giá hiện tại vẫn là mốc tham chiếu thực tế khi cần một dự báo điểm đơn giản.

Bootstrap lấy lại mẫu chênh lệch lỗi theo khối tròn 20 mốc cho dự báo 1 và 5 phiên, 40 mốc cho dự báo 20 phiên. Các khoảng mang tính thăm dò vì có nhiều phép so sánh và các chân trời chồng lấn.

MAE phản ánh sai lệch điển hình theo đơn vị giá trong file. RMSE nhạy với các lần dự báo lệch lớn. Độ chính xác hướng chỉ phản ánh dấu của thay đổi và chưa tính độ lớn biến động, phí hay trượt giá. Một đường dự báo sát đường giá có thể chủ yếu phản ánh thông tin từ giá tại mốc xuất phát. Để đánh giá phần giá trị gia tăng, hãy đối chiếu với Naive cùng chân trời.

### Một dự báo lịch sử đọc như thế nào?

Sau phiên 2025-12-03, giá điều chỉnh quan sát được là 38.40. Giá thực tế phiên 2025-12-04 là 38.20. Bảng dưới trình bày các dự báo ngoài mẫu mô phỏng từ mốc đó.

| Mô hình | Giá dự báo | Khoảng 90% | Sai lệch tuyệt đối |
|---|---:|---:|---:|
| ARIMA | 38.43 | 37.00–39.90 | 0.23 |
| XGBoost | 38.41 | 37.08–39.79 | 0.21 |
| Random Forest | 38.44 | 37.09–39.84 | 0.24 |

### Độ ổn định và khoảng dự báo

| Mô hình | MAE 1 phiên, biến động thấp (n) | MAE 1 phiên, biến động cao (n) | Khoảng MAE theo quý, 1 phiên |
|---|---:|---:|---:|
| Naive | 0.327 (308) | 0.446 (85) | 0.232–0.514 |
| Drift | 0.331 (308) | 0.446 (85) | 0.235–0.515 |
| ARIMA | 0.331 (308) | 0.446 (85) | 0.235–0.515 |
| XGBoost | 0.329 (308) | 0.448 (85) | 0.232–0.520 |
| Random Forest | 0.330 (308) | 0.451 (85) | 0.234–0.520 |

Chế độ biến động dùng độ lệch chuẩn lợi suất 20 phiên quan sát tại mốc phát hành, với ngưỡng trung vị lấy từ train. Các quý đầu và cuối có thể chỉ có một phần số phiên.

| Phiên | Mô hình | Bao phủ 90% quan sát (%) | Độ rộng TB | Interval score ↓ |
|---:|---|---:|---:|---:|
| 1 | ARIMA | 96.44 | 2.544 | 3.143 |
| 1 | XGBoost | 95.93 | 2.354 | 3.010 |
| 1 | Random Forest | 95.93 | 2.389 | 3.049 |
| 5 | ARIMA | 96.95 | 5.711 | 6.656 |
| 5 | XGBoost | 93.64 | 4.474 | 5.905 |
| 5 | Random Forest | 93.13 | 4.579 | 6.041 |
| 20 | ARIMA | 98.98 | 11.587 | 11.810 |
| 20 | XGBoost | 97.96 | 9.802 | 10.226 |
| 20 | Random Forest | 98.73 | 10.555 | 10.890 |

Khoảng ARIMA được chuyển từ log giá. Khoảng của hai mô hình cây dùng phân vị sai số lợi suất tuyệt đối trên chính validation dùng để chọn cấu hình. Độ rộng cần đọc cùng độ bao phủ test và interval score, vốn phạt các lần giá nằm ngoài khoảng.

### ARIMA và GARCH

ARIMA(0, 1, 0) có drift. Trên train, Ljung–Box của phần dư có p = 0.111, ARCH-LM có p = 5.48e-09 và Ljung–Box của phần dư bình phương có p = 5.69e-16.

Trên log giá, ADF có p = 0.205 và KPSS có p báo cáo = 0.01. Trên sai phân log giá, ADF có p = 1e-16 hoặc nhỏ hơn nếu chạm độ chính xác số, và KPSS có p báo cáo = 0.1. Các p-value KPSS ở biên bảng tra được hiển thị theo giá trị thư viện trả về.

Bậc được chọn tương ứng với bước đi ngẫu nhiên có drift trên log giá. Dự báo điểm vì vậy gần baseline Drift. Sai khác chủ yếu đến từ thời điểm cập nhật hệ số.

GARCH(1,1) dùng phân phối **t** do BIC trên train. ARCH-LM sau chuẩn hóa có p = 0.99. Trên test 1 phiên, QLIKE của GARCH là 2.147, so với 2.246 của phương sai cố định theo lần fit (thấp hơn tốt hơn). Proxy là bình phương sai số lợi suất một phiên của ARIMA.

Khoảng 90% có độ bao phủ 94.91% với GARCH và 96.44% với ARIMA. Độ rộng trung bình tương ứng là 1.843 và 2.544, interval score là 2.597 và 3.143. Dự báo điểm vẫn lấy từ ARIMA. GARCH cung cấp thêm ước lượng độ bất định ở chân trời một phiên.

![Dự báo phương sai một phiên](../outputs/figures/garch_risk.png)

### Mô hình cây và giới hạn áp dụng

- **XGBoost.** Ba biến đứng đầu theo mức tăng MAE khi xáo trộn khối trên validation 1 phiên gồm `return_0` (+0.0007), `relative_volume_20` (+0.0006), `return_lag_5` (+0.0005). Điểm số phản ánh độ phụ thuộc của lần fit này và có thể bị chia sẻ giữa các biến tương quan.
- **Random Forest.** Ba biến đứng đầu theo mức tăng MAE khi xáo trộn khối trên validation 1 phiên gồm `return_0` (+0.0016), `relative_volume_60` (+0.0003), `return_lag_3` (+0.0002). Điểm số phản ánh độ phụ thuộc của lần fit này và có thể bị chia sẻ giữa các biến tương quan.

Thời gian xử lý trong lần chạy này là ARIMA 64.8 giây, XGBoost 25.8 giây, Random Forest 218.0 giây. Số đo gồm tìm cấu hình, backtest và chẩn đoán hoặc phân tích biến tương ứng, tùy mô hình.

Kết quả áp dụng cho một mã và mẫu lịch sử kết thúc tháng 12/2025. Nguồn chưa có lịch sử phiên bản giá điều chỉnh tại từng thời điểm, nên backtest sử dụng bản chụp hồi cứu. Báo cáo đo sai số dự báo lịch sử và chưa lượng hóa hiệu quả giao dịch sau chi phí. Khoảng dự báo hỗ trợ mô tả kịch bản giá trong mẫu nghiên cứu.

[Dự báo theo từng mốc](../outputs/test_forecasts.csv) · [Chỉ số đầy đủ](../outputs/test_metrics.csv) · [MAE theo quý](../outputs/quarterly_mae.csv) · [MAE theo chế độ](../outputs/regime_mae.csv)

[Tham khảo về rolling-origin cross-validation](https://otexts.com/fpptr/tscv.html) · [Tham khảo về dự báo phương sai GARCH](https://arch.readthedocs.io/en/stable/univariate/univariate_volatility_forecasting.html)
