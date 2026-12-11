# Dự báo giá điều chỉnh BID

Mở các notebook theo thứ tự và chọn kernel Python 3.12 có các gói trong `requirements.txt`.

1. [Xử lý dữ liệu và chia tập](notebooks/01_xu_ly_du_lieu.ipynb)
2. [ARIMA và kiểm tra ARCH/GARCH](notebooks/02_arima.ipynb)
3. [XGBoost](notebooks/03_xgboost.ipynb)
4. [Random Forest](notebooks/04_random_forest.ipynb)

Tạo môi trường Python 3.12 trên Windows và cài các thư viện.

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

Từ thư mục dự án, chạy toàn bộ notebook và tạo lại báo cáo bằng một lệnh.

```powershell
.\.venv\Scripts\python.exe run_notebooks.py
```

Nếu đã có môi trường cục bộ `.runtime` của dự án, có thể dùng `.\.runtime\python.exe run_notebooks.py`. Lệnh `run_notebooks.py --from-step 5` chỉ dựng lại báo cáo từ các kết quả đang có.

[Báo cáo so sánh](reports/model_comparison.md) kèm bảng kết quả, khoảng dự báo và diễn giải thực tế. Dự báo theo từng mốc, cấu hình đã chọn và biểu đồ được lưu trong `outputs/`. Các notebook cũng giữ bảng và hình sau khi chạy.
