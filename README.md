# Hệ thống Dự báo Điện thương phẩm Tây Ninh (Hybrid LR–XGBoost + Optuna TPE)

Ứng dụng web Python/Streamlit độc lập (không ghi đè `v42`), tập trung vào mô hình chính **Hybrid Linear Regression – XGBoost** kết hợp tối ưu siêu tham số **Optuna TPE (mục tiêu WAPE trên sản lượng kWh)**, mô phỏng đúng quy trình phát hành **ngày 14 hằng tháng** và chống rò rỉ dữ liệu tuyệt đối.

---

## 1. Hướng dẫn cài đặt và chạy cục bộ

Yêu cầu Python 3.10–3.12:

```bash
pip install -r requirements.txt
streamlit run app.py
```

Chạy toàn bộ kiểm thử tự động (Unit Test + Streamlit UI Test):

```bash
PYTHONPATH=. pytest -v
```

---

## 2. Hướng dẫn triển khai Cloud (Streamlit Community Cloud + Neon PostgreSQL)

Thay vì cấu hình Supabase phức tạp (nhiều khóa API và Object Storage riêng), hệ thống thiết kế lưu **tất cả trong 1 cơ sở dữ liệu PostgreSQL duy nhất** (Optuna Study, dữ liệu Excel Raw/Cleaned theo phiên bản, hệ số $k$, mô hình `model.joblib`, `best_params.json`, `run_metadata.json`).

### Bước 1: Tạo cơ sở dữ liệu PostgreSQL miễn phí trên Neon (2 phút)
1. Truy cập `https://neon.tech` → Đăng nhập bằng tài khoản GitHub.
2. Nhấn **Create a project** (chọn Region gần Việt Nam như `AWS Asia Pacific Singapore`).
3. Sao chép duy nhất 1 dòng **Connection string** có dạng:
   `postgresql://neondb_owner:...@ep-xxxx.ap-southeast-1.aws.neon.tech/neondb?sslmode=require`

### Bước 2: Đẩy mã nguồn lên GitHub (Private Repository)
- Tạo kho GitHub **Private** (để không công khai mã nguồn/dữ liệu) và đẩy toàn bộ thư mục dự án lên (file `.gitignore` đã tự chặn `.streamlit/secrets.toml` và dữ liệu cục bộ).

### Bước 3: Triển khai trên Streamlit Community Cloud
1. Truy cập `https://share.streamlit.io` → **New app** → Chọn repository và tệp chính `app.py`.
2. Nhấn **Advanced settings → Secrets** và dán 2 dòng sau (tham khảo `.streamlit/secrets.toml.example`):
   ```toml
   APP_PASSWORD = "mat_khau_noi_bo_cua_don_vi"
   DATABASE_URL = "postgresql://neondb_owner:...@ep-xxxx.ap-southeast-1.aws.neon.tech/neondb?sslmode=require"
   ```
3. Nhấn **Deploy**. Khi ứng dụng khởi động lại trên Cloud, toàn bộ Optuna Study, dữ liệu và mô hình vẫn được giữ nguyên.

*(Nếu muốn chạy bằng Docker/Render, đã có sẵn tệp `Dockerfile` kèm healthcheck.)*

---

## 3. Hướng dẫn cập nhật Excel hằng tháng

1. Mở trang **02 – Quản lý dữ liệu Excel**.
2. Chọn chế độ:
   - **Upload toàn bộ workbook lịch sử** (khi nạp lần đầu hoặc nạp đủ 60 tháng).
   - **Upload file cập nhật tháng mới** (khi bổ sung 1 tháng mới chốt vào lịch sử).
3. Chọn đúng Sheet (ví dụ `Bang tinh 5 tppt`), kiểm tra ánh xạ cột (`Năm`, `Tháng`, `Tổng thương phẩm`, `Số ngày`, `Nhiệt độ TB`, `Độ ẩm`, `Lượng mưa`).
4. Xem kết quả kiểm tra tự động (thiếu tháng, trùng tháng, lệch ngày lịch, lệch đơn vị kWh, ngoại lệ IQR).
5. Tích ô xác nhận và nhấn **Lưu dữ liệu**. Hệ thống luôn giữ cả bản nguyên gốc (`raw`) và bản đã xử lý (`cleaned`), cho phép khôi phục phiên bản cũ bất kỳ lúc nào.

---

## 4. Hướng dẫn chạy Optuna

1. Mở trang **04 – Cấu hình Hybrid & Ngày TĐ** để chọn nhóm biến đầu vào (mặc định: Thời gian, Thời tiết, Lag an toàn ngày 14; bật/tắt Lượng mưa, Ngày tương đương, Logarithm, Linear Trend).
2. Mở trang **05 – Tối ưu hóa Optuna TPE**:
   - Đặt số Trial (mặc định `50`, `Seed = 42`, `TPESampler`).
   - Nhấn **Bắt đầu / Tiếp tục tối ưu Optuna**. Optuna CHỈ tối ưu WAPE (kWh) trên tập **Validation** (Walk-forward), tuyệt đối không đụng Final Test.
   - Sau khi xong, nhấn **Áp dụng & Khóa Best Parameters cho Final Test**.
   - Những lần sau muốn xem lại, nhấn **Tải Study đã chạy** — không cần tối ưu lại.

---

## 5. Hướng dẫn huấn luyện và dự báo 1 tháng tiếp theo

1. Mở trang **06 – Đánh giá mô hình**:
   - Nhấn **Chạy kiểm định Walk-forward (Validation + Final Test)** để xem đủ 7 chỉ số (`WAPE`, `MAE`, `RMSE`, `MAPE`, `sMAPE`, `Bias`, `R²`), 9 biểu đồ và chạy **Ablation Study**.
   - Nhấn **Huấn luyện & Lưu mô hình cuối** để lưu `model.joblib`, `best_params.json`, `config.json`, `run_metadata.json`.
   - Tải báo cáo Excel đầy đủ **11 Sheet** nếu cần lưu trữ hồ sơ.
2. Mở trang **08 – Dự báo tháng tiếp theo**:
   - (Tùy chọn) Upload file Excel kỳ dự báo (`ban so lieu du bao.xlsx`).
   - Chọn **Năm / Tháng dự báo** (chỉ 1 tháng tiếp theo).
   - Kiểm tra & xác nhận thông tin thời tiết, ngày cắt điện kế hoạch có sẵn tại **ngày 14**.
   - Giữ tùy chọn **Nạp mô hình Hybrid đã huấn luyện sẵn** và nhấn **Chạy dự báo 1 tháng tiếp theo**.
   - Xuất kết quả ra Excel (`.xlsx`).

---

## 6. Hướng dẫn Backup & Khôi phục dữ liệu

- Tại trang **02 – Quản lý dữ liệu Excel → tab 3 (Lịch sử phiên bản & Khôi phục)**:
  - Nhấn **Tải bản sao lưu JSON** định kỳ hằng tháng để lưu cục bộ toàn bộ dữ liệu sạch, bản lưu ngày 14, cấu hình hệ số $k$ và `best_params`.
  - Khi cần quay về dữ liệu kỳ trước, chọn ID phiên bản trong bảng lịch sử và nhấn **Khôi phục phiên bản đã chọn**.
