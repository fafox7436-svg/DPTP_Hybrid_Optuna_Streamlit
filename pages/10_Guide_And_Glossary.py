"""Trang 10 – Hướng dẫn đọc biểu đồ, giải thích thông số tiếng Việt & quy chuẩn các file dữ liệu đầu vào."""
from __future__ import annotations

import sys
from pathlib import Path

_ROOT = str(Path(__file__).resolve().parent.parent)
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

import pandas as pd
import streamlit as st

from src.exporter import export_single_table_excel
from src.ui_helpers import init_page

init_page("10. Hướng dẫn & Giải thích thông số", icon="📘")
st.title("📘 Trang 10 – Giải thích thông số, Đồ thị & File dữ liệu đầu vào")
st.caption("Tài liệu tra cứu nhanh bằng tiếng Việt giúp đọc hiểu toàn bộ biểu đồ, siêu tham số và chuẩn bị đúng file Excel.")

tab_files, tab_metrics, tab_charts, tab_workflow = st.tabs(
    [
        "📁 1. Ghi chú các File dữ liệu đầu vào",
        "🔤 2. Giải thích Chỉ số & Siêu tham số",
        "📊 3. Cách đọc nhanh từng Đồ thị",
        "✅ 4. Quy trình vận hành ngày 14",
    ]
)

# =============================================================================
# TAB 1: GHI CHÚ CÁC FILE DỮ LIỆU ĐẦU VÀO
# =============================================================================
with tab_files:
    st.subheader("Tổng hợp 4 loại file dữ liệu đầu vào của hệ thống")
    file_guide = pd.DataFrame(
        [
            {
                "Loại file": "1. Dữ liệu lịch sử chốt (Bắt buộc)",
                "Ví dụ thực tế": "Du lieu dien thuong pham 2023-2025.xlsx",
                "Nạp ở trang": "Trang 02 – Tab 1",
                "Sheet khuyến nghị": "Bang tinh 5 tppt",
                "Cột bắt buộc": "Năm, Tháng, Tổng thương phẩm (kWh)",
                "Cột bổ sung khuyên có": "Số ngày, Nhiệt độ TB (°C), Độ ẩm (%), Lượng mưa, Số ngày cắt điện",
            },
            {
                "Loại file": "2. Dữ liệu kỳ dự báo tháng tới (Tùy chọn)",
                "Ví dụ thực tế": "ban so lieu du bao.xlsx",
                "Nạp ở trang": "Trang 08",
                "Sheet khuyến nghị": "Sheet1",
                "Cột bắt buộc": "Năm, Tháng",
                "Cột bổ sung khuyên có": "Số ngày, Nhiệt độ TB, Độ ẩm, Lượng mưa (không cần cột Tổng thương phẩm)",
            },
            {
                "Loại file": "3. Bản lưu ngày 14 – Snapshots (Tùy chọn)",
                "Ví dụ thực tế": "Ban_luu_ngay_14.xlsx",
                "Nạp ở trang": "Trang 02 – Tab 2",
                "Sheet khuyến nghị": "Sheet đầu tiên",
                "Cột bắt buộc": "Ngày phát hành (đúng ngày 14, vd: 14/11/2026)",
                "Cột bổ sung khuyên có": "Ước thương phẩm tháng phát hành, Nhiệt độ dự báo, Độ ẩm dự báo, Lượng mưa dự báo, Ngày tương đương kế hoạch",
            },
            {
                "Loại file": "4. Kết quả đối chứng Orange (Tùy chọn)",
                "Ví dụ thực tế": "Ket_qua_Orange.xlsx / .csv",
                "Nạp ở trang": "Trang 09",
                "Sheet khuyến nghị": "Sheet đầu tiên",
                "Cột bắt buộc": "Năm, Tháng (hoặc YYYY-MM), Thực tế (kWh), Dự báo Orange (kWh)",
                "Cột bổ sung khuyên có": "Cần xác nhận rõ đã chạy XGBoost (method_index = 1) hay Gradient Boosting (sklearn)",
            },
        ]
    )
    st.dataframe(file_guide, use_container_width=True, hide_index=True)

    st.markdown(
        """
### Những lưu ý quan trọng khi chuẩn bị file Excel
- **Đơn vị sản lượng:** Bắt buộc là **kWh** (hàng trăm triệu kWh/tháng, ví dụ `769.999.052`). Nếu nạp nhầm đơn vị MWh hoặc triệu kWh, hệ thống sẽ hiện cảnh báo màu vàng ở Trang 02.
- **Tính liên tục của chuỗi thời gian:** Các tháng phải **liên tục, không bị nhảy cóc và không trùng tháng**. Nếu thiếu 1 tháng, hệ thống sẽ báo đỏ và không cho lưu để tránh làm sai biến độ trễ (lag).
- **Quy mô dữ liệu:** Tối thiểu **24 tháng** để chạy kiểm định; khuyến nghị **60 tháng liên tục** để áp đúng chuẩn chia `1–35 (Train) / 36–47 (Validation) / 48 (Đệm) / 49–60 (Final Test)`. Khi chưa đủ 60 tháng (ví dụ 47 tháng), hệ thống tự chia thích ứng.
- **File cập nhật hằng tháng:** Bạn không cần sửa trực tiếp file gốc cũ — chỉ cần tạo 1 file Excel có 1 dòng tháng mới vừa chốt (cùng tên cột) rồi chọn chế độ **Upload file cập nhật tháng mới (bổ sung)** ở Trang 02.
- **Quy tắc chống rò rỉ dữ liệu tại ngày 14:** Khi dự báo tháng $t$ vào ngày 14 tháng $t-1$ (vd: ngày 14/11 dự báo tháng 12), hệ thống **chỉ dùng số chốt đến hết tháng $t-2$** (tháng 10). Sản lượng tháng $t-1$ (tháng 11) chưa chốt nên không được đưa vào tập huấn luyện.
"""
    )

    st.subheader("Tải nhanh file Excel mẫu chuẩn (để đối chiếu tên cột)")
    c1, c2, c3 = st.columns(3)
    sample_hist = pd.DataFrame(
        [
            {"Năm": 2026, "Tháng": 11, "Tổng thương phẩm": 769999052, "Số ngày": 30, "Nhiệt độ TB": 27.69, "Độ ẩm": 81.82, "Lượng mưa": 0.143, "Số ngày cắt điện": 0}
        ]
    )
    sample_fcst = pd.DataFrame(
        [
            {"Năm": 2026, "Tháng": 12, "Số ngày": 31, "Nhiệt độ TB": 26.43, "Độ ẩm": 80.86, "Lượng mưa": 0.200, "Số ngày cắt điện": 0}
        ]
    )
    sample_snap = pd.DataFrame(
        [
            {
                "Ngày phát hành": "14/11/2026",
                "Ước thương phẩm tháng phát hành": 775000000,
                "Nhiệt độ dự báo": 26.5,
                "Độ ẩm dự báo": 81.0,
                "Lượng mưa dự báo": 0.20,
                "Ngày tương đương kế hoạch": 29.72,
            }
        ]
    )
    c1.download_button(
        "📥 Mẫu File Lịch sử chốt (.xlsx)",
        data=export_single_table_excel(sample_hist, "Bang tinh 5 tppt"),
        file_name="Mau_Du_lieu_lich_su_chot.xlsx",
        use_container_width=True,
    )
    c2.download_button(
        "📥 Mẫu File Kỳ dự báo (.xlsx)",
        data=export_single_table_excel(sample_fcst, "Sheet1"),
        file_name="Mau_Ky_du_bao_thang_toi.xlsx",
        use_container_width=True,
    )
    c3.download_button(
        "📥 Mẫu Bản lưu ngày 14 (.xlsx)",
        data=export_single_table_excel(sample_snap, "Ban_luu_14"),
        file_name="Mau_Ban_luu_ngay_14.xlsx",
        use_container_width=True,
    )

# =============================================================================
# TAB 2: GIẢI THÍCH CHỈ SỐ & SIÊU THAM SỐ
# =============================================================================
with tab_metrics:
    st.subheader("A. 7 chỉ số đánh giá độ chính xác mô hình")
    metrics_vi = pd.DataFrame(
        [
            {
                "Thuật ngữ": "WAPE (%)",
                "Tên tiếng Việt": "Sai số tuyệt đối có trọng số",
                "Cách hiểu đơn giản": "Tổng sản lượng lệch (kWh) chia cho tổng sản lượng thực tế. Đây là chỉ số QUAN TRỌNG NHẤT để chọn mô hình và tối ưu Optuna.",
                "Mức nào là tốt?": "Càng nhỏ càng tốt (< 2% rất tốt; 2–3% tốt cho dự báo tháng).",
            },
            {
                "Thuật ngữ": "MAE (kWh)",
                "Tên tiếng Việt": "Sai số tuyệt đối trung bình",
                "Cách hiểu đơn giản": "Trung bình mỗi tháng dự báo lệch bao nhiêu kWh (không phân biệt lệch cao hay lệch thấp).",
                "Mức nào là tốt?": "Càng nhỏ càng tốt (so trực tiếp bằng triệu kWh).",
            },
            {
                "Thuật ngữ": "RMSE (kWh)",
                "Tên tiếng Việt": "Căn bậc hai sai số bình phương TB",
                "Cách hiểu đơn giản": "Giống MAE nhưng phạt RẤT NẶNG các tháng lệch lớn (như tháng Tết). Nếu RMSE lớn hơn MAE nhiều → có vài tháng bị vọt sai số.",
                "Mức nào là tốt?": "Càng gần MAE và càng nhỏ càng tốt.",
            },
            {
                "Thuật ngữ": "MAPE (%)",
                "Tên tiếng Việt": "Sai số phần trăm tuyệt đối TB",
                "Cách hiểu đơn giản": "Trung bình mỗi tháng lệch bao nhiêu % so với thực tế (tự động bỏ qua kỳ có thực tế = 0).",
                "Mức nào là tốt?": "Càng nhỏ càng tốt (thường gần với WAPE).",
            },
            {
                "Thuật ngữ": "sMAPE (%)",
                "Tên tiếng Việt": "Sai số phần trăm đối xứng",
                "Cách hiểu đơn giản": "Phiên bản cân bằng của MAPE để tránh bị méo khi có tháng sản lượng tụt thấp bất thường.",
                "Mức nào là tốt?": "Càng nhỏ càng tốt.",
            },
            {
                "Thuật ngữ": "Bias (kWh / %)",
                "Tên tiếng Việt": "Độ thiên lệch hệ thống",
                "Cách hiểu đơn giản": "Trung bình của (Dự báo − Thực tế). Dương (+) là mô hình hay dự báo CAO hơn thực tế; Âm (−) là hay dự báo THẤP hơn thực tế.",
                "Mức nào là tốt?": "Càng gần 0 càng tốt (trong khoảng ±1%).",
            },
            {
                "Thuật ngữ": "R²",
                "Tên tiếng Việt": "Hệ số xác định",
                "Cách hiểu đơn giản": "Tỷ lệ biến động thực tế mà mô hình giải thích được (tối đa = 1,0). Chỉ dùng tham khảo thêm, KHÔNG dùng làm tiêu chí duy nhất.",
                "Mức nào là tốt?": "Gần 1,0 (ví dụ > 0,90 là bám sát xu hướng).",
            },
        ]
    )
    st.dataframe(metrics_vi, use_container_width=True, hide_index=True)

    st.subheader("B. 8 siêu tham số XGBoost & thuật ngữ trong Optuna (Trang 05)")
    params_vi = pd.DataFrame(
        [
            {
                "Thuật ngữ": "Trial / TPESampler / Seed",
                "Nghĩa dễ hiểu": "Mỗi Trial là 1 lần Optuna thử một bộ tham số. TPESampler là thuật toán tự học từ các Trial trước để chọn bộ tham số thông minh hơn. Seed = 42 giúp chạy lại ra đúng kết quả cũ.",
                "Gợi ý vận hành": "Mặc định 50 Trial là đủ tốt và nhanh (~15–20 giây).",
            },
            {
                "Thuật ngữ": "n_estimators",
                "Nghĩa dễ hiểu": "Số lượng cây quyết định (50–250). Nhiều cây hơn giúp học kỹ hơn nhưng quá nhiều dễ học vẹt (overfitting).",
                "Gợi ý vận hành": "Để Optuna chọn trong 50–250.",
            },
            {
                "Thuật ngữ": "max_depth",
                "Nghĩa dễ hiểu": "Độ sâu tối đa của mỗi cây (1–3). Dữ liệu tháng chỉ ~47–60 dòng nên cây phải nông (1–3) để không học vẹt nhiễu.",
                "Gợi ý vận hành": "Không nên tăng quá 3 với dữ liệu 60 tháng.",
            },
            {
                "Thuật ngữ": "learning_rate",
                "Nghĩa dễ hiểu": "Tốc độ học mỗi bước (0,01–0,15). Nhỏ thì học chậm nhưng mượt và ít bị vọt lố.",
                "Gợi ý vận hành": "Để Optuna chọn theo thang log (0,01–0,15).",
            },
            {
                "Thuật ngữ": "min_child_weight",
                "Nghĩa dễ hiểu": "Số mẫu tối thiểu trong một nhánh lá (1–8). Càng lớn thì mô hình càng thận trọng, ít chia nhánh theo 1–2 tháng bất thường.",
                "Gợi ý vận hành": "Giá trị cao (4–8) giúp ổn định khi chuỗi ngắn.",
            },
            {
                "Thuật ngữ": "subsample",
                "Nghĩa dễ hiểu": "Tỷ lệ dòng dữ liệu lấy ngẫu nhiên cho mỗi cây (0,7–1,0). Giúp giảm học vẹt.",
                "Gợi ý vận hành": "Khoảng 0,7–1,0.",
            },
            {
                "Thuật ngữ": "colsample_bytree",
                "Nghĩa dễ hiểu": "Tỷ lệ cột đặc trưng lấy ngẫu nhiên cho mỗi cây (0,7–1,0). Tránh việc cây chỉ bám vào 1 biến duy nhất.",
                "Gợi ý vận hành": "Khoảng 0,7–1,0.",
            },
            {
                "Thuật ngữ": "reg_alpha / reg_lambda",
                "Nghĩa dễ hiểu": "Hệ số phạt L1 (alpha) và L2 (lambda) giúp làm mượt trọng số, chống học vẹt. Càng lớn mô hình càng 'hiền' và ổn định.",
                "Gợi ý vận hành": "Alpha 0–5; Lambda 0,5–10.",
            },
        ]
    )
    st.dataframe(params_vi, use_container_width=True, hide_index=True)

# =============================================================================
# TAB 3: CÁCH ĐỌC NHANH TỪNG ĐỒ THỊ
# =============================================================================
with tab_charts:
    st.subheader("Nhóm 1 – Đồ thị Phân tích dữ liệu (Trang 03)")
    eda_charts = pd.DataFrame(
        [
            {"Đồ thị": "Diễn biến sản lượng theo tháng", "Nhìn vào cái gì?": "Đường đi lên đều theo năm chứng tỏ có xu hướng tăng trưởng (lý do phải tách Linear Trend). Các điểm tụt sâu rơi vào tháng Tết (tháng 1 hoặc 2)."},
            {"Đồ thị": "Heatmap sản lượng Năm × Tháng", "Nhìn vào cái gì?": "Ô màu càng đậm là sản lượng càng cao. Giúp thấy ngay mùa cao điểm (thường tháng 3–5 nắng nóng và cuối năm) và tháng thấp điểm (Tết)."},
            {"Đồ thị": "Heatmap tương quan Pearson", "Nhìn vào cái gì?": "Số từ −1 đến +1. Gần +1 (đỏ đậm) là cùng tăng; gần −1 (xanh đậm) là ngược chiều; gần 0 là ít liên hệ tuyến tính."},
            {"Đồ thị": "Kiểm định ADF & KPSS", "Nhìn vào cái gì?": "Kiểm tra chuỗi có đứng yên hay đang trôi theo xu hướng. Nếu ADF có p-value > 0,05 (hoặc KPSS < 0,05) → chuỗi KHÔNG dừng → bắt buộc phải tách xu hướng tuyến tính trước khi đưa vào XGBoost."},
            {"Đồ thị": "ACF & PACF (Tự tương quan)", "Nhìn vào cái gì?": "Mỗi cột là độ liên hệ với tháng cách đây k kỳ (Lag). Cột nào vượt khỏi 2 đường đứt nét đỏ là có tương quan đáng kể (ví dụ Lag 12 cao → tính mùa vụ chu kỳ 12 tháng rất rõ)."},
            {"Đồ thị": "Linear Trend & Residual (e_t)", "Nhìn vào cái gì?": "Đường nét đứt cam là xu hướng tăng dài hạn z_t. Các cột bên dưới là phần dư e_t = z_t − Trend dao động quanh 0 — đây chính là phần mà XGBoost sẽ học."},
        ]
    )
    st.dataframe(eda_charts, use_container_width=True, hide_index=True)

    st.subheader("Nhóm 2 – 7 Đồ thị Optuna (Trang 05)")
    opt_charts = pd.DataFrame(
        [
            {"Đồ thị": "1. Optimization History", "Nhìn vào cái gì?": "Đường màu đỏ là Best WAPE giảm dần qua các Trial. Khi đường đỏ đi ngang nhiều Trial liên tiếp nghĩa là Optuna đã hội tụ, không cần chạy thêm quá nhiều."},
            {"Đồ thị": "2. Hyperparameter Importance", "Nhìn vào cái gì?": "Thanh nào dài nhất là siêu tham số ảnh hưởng mạnh nhất tới sai số WAPE (thường là learning_rate, max_depth hoặc reg_lambda)."},
            {"Đồ thị": "3. Slice Plot", "Nhìn vào cái gì?": "Xem 1 tham số cụ thể: vùng nào có nhiều chấm tụ ở vị trí THẤP nhất (WAPE nhỏ) là vùng giá trị tốt của tham số đó."},
            {"Đồ thị": "4. Contour Plot", "Nhìn vào cái gì?": "Bản đồ nhiệt kết hợp 2 tham số cùng lúc. Vùng màu xanh đậm (WAPE thấp) là cặp giá trị tối ưu nhất."},
            {"Đồ thị": "5. Parallel Coordinate Plot", "Nhìn vào cái gì?": "Mỗi đường nối xuyên qua 8 trục là 1 Trial. Lần theo các đường màu xanh đậm nhất (WAPE thấp nhất) để thấy tổ hợp tham số tốt."},
            {"Đồ thị": "6. Trial Performance Distribution", "Nhìn vào cái gì?": "Phân bố WAPE của tất cả Trial. Nếu đỉnh phân bố tụ gần vạch đỏ Best WAPE → không gian tìm kiếm ổn định, ít bị hên xui."},
            {"Đồ thị": "7. Top 10 Best Trials", "Nhìn vào cái gì?": "Xếp hạng 10 bộ tham số tốt nhất. Nếu Top 10 có WAPE chênh nhau rất ít → mô hình ổn định, không bị phụ thuộc 1 điểm duy nhất."},
        ]
    )
    st.dataframe(opt_charts, use_container_width=True, hide_index=True)

    st.subheader("Nhóm 3 – Đồ thị Đánh giá, Giám sát & Ablation (Trang 06)")
    eval_charts = pd.DataFrame(
        [
            {"Đồ thị": "1. Actual vs Predicted", "Nhìn vào cái gì?": "Đường xanh ngọc (Dự báo) bám càng sát đường xanh đậm (Thực tế) càng tốt."},
            {"Đồ thị": "2. Forecast Error (Cột sai số)", "Nhìn vào cái gì?": "Cột đỏ (dương) = dự báo CAO hơn thực tế; Cột xanh (âm) = dự báo THẤP hơn thực tế. Nếu toàn cột đỏ hoặc toàn cột xanh → mô hình đang bị lệch (Bias)."},
            {"Đồ thị": "3 & 4. Residual Plot & Distribution", "Nhìn vào cái gì?": "Sai số (%) nên dao động ngẫu nhiên quanh vạch 0, phân bố hình chuông cân đối quanh 0 là đẹp."},
            {"Đồ thị": "5. Scatter Thực tế vs Dự báo", "Nhìn vào cái gì?": "Các chấm nằm càng sát đường chéo đứt nét y = x thì dự báo càng chính xác."},
            {"Đồ thị": "6. Rolling WAPE (3 tháng)", "Nhìn vào cái gì?": "Theo dõi sai số trượt theo thời gian (giám sát Drift). Nếu đường này tăng vọt kéo dài ở các tháng gần đây → phụ tải có biến động mới, cần chạy lại Optuna."},
            {"Đồ thị": "7 & 8. Boxplot & Heatmap sai số", "Nhìn vào cái gì?": "Phát hiện tháng nào trong năm hay bị sai nhiều nhất (ví dụ tháng 1–2 có Tết Âm lịch)."},
            {"Đồ thị": "9. Conformal Forecast Interval (80%)", "Nhìn vào cái gì?": "Dải băng mờ là khoảng dao động tin cậy 80%. Đường thực tế nằm gọn trong dải băng này ở đa số các tháng nghĩa là khoảng dự báo đáng tin cậy."},
            {"Đồ thị": "Residual ACF (Giám sát phần dư)", "Nhìn vào cái gì?": "Nếu tất cả các cột đều nằm TRONG 2 đường đứt nét đỏ → sai số chỉ còn là nhiễu trắng, mô hình đã khai thác hết quy luật chuỗi thời gian."},
            {"Đồ thị": "Ablation Study", "Nhìn vào cái gì?": "Thử tắt từng bộ phận (Ngày TĐ, Log, Linear Trend, Lag, Thời tiết) trên cùng tập kiểm tra. Cột nào có WAPE tăng vọt khi bị tắt chứng tỏ bộ phận đó RẤT quan trọng."},
        ]
    )
    st.dataframe(eval_charts, use_container_width=True, hide_index=True)

    st.subheader("Nhóm 4 – 4 Đồ thị Giải thích SHAP (Trang 07)")
    shap_charts = pd.DataFrame(
        [
            {"Đồ thị": "1. XGBoost Feature Importance", "Nhìn vào cái gì?": "Mức độ sử dụng mỗi biến khi tách nhánh trong các cây XGBoost. Thanh càng dài biến càng hay được dùng."},
            {"Đồ thị": "2. SHAP Summary (Beeswarm)", "Nhìn vào cái gì?": "Mỗi chấm là 1 tháng. Chấm màu ĐỎ = giá trị biến đó CAO (vd: trời nóng); màu XANH = THẤP. Chấm nằm BÊN PHẢI vạch 0 → đẩy dự báo TĂNG; BÊN TRÁI vạch 0 → kéo dự báo GIẢM."},
            {"Đồ thị": "3. SHAP Bar", "Nhìn vào cái gì?": "Trung bình độ lớn tác động |SHAP| của từng biến. Xếp hạng nhanh biến nào chi phối mạnh nhất phần dư e_t."},
            {"Đồ thị": "4. SHAP Dependence", "Nhìn vào cái gì?": "Xem mối quan hệ phi tuyến của riêng 1 biến (trục ngang = giá trị biến, trục dọc = mức đẩy dự báo lên/xuống). Lưu ý: SHAP chỉ là đóng góp dự báo, KHÔNG phải quan hệ nhân quả."},
        ]
    )
    st.dataframe(shap_charts, use_container_width=True, hide_index=True)

# =============================================================================
# TAB 4: QUY TRÌNH VẬN HÀNH NGÀY 14
# =============================================================================
with tab_workflow:
    st.subheader("Checklist 5 bước vận hành định kỳ vào ngày 14 hằng tháng")
    st.markdown(
        """
1. **Bước 1 – Cập nhật số chốt mới (Trang 02):**
   Vào **02 – Quản lý dữ liệu Excel**, chọn chế độ *Upload file cập nhật tháng mới* (hoặc upload lại toàn bộ workbook lịch sử mới nhất), kiểm tra thông báo xanh hợp lệ rồi bấm **Lưu dữ liệu**.
2. **Bước 2 – Kiểm tra lịch nghỉ & cắt điện tháng tới (Trang 04):**
   Vào **04 – Cấu hình Hybrid & Ngày TĐ → Tab 2**, nhập năm/tháng cần dự báo để kiểm tra số ngày lễ, Tết, ngày tương đương $D_t$ đã đúng thực tế chưa.
3. **Bước 3 – Tối ưu lại tham số nếu dữ liệu thay đổi nhiều (Trang 05 — định kỳ 3–6 tháng/lần hoặc khi nạp đủ 60 tháng):**
   Vào **05 – Tối ưu hóa Optuna TPE**, chạy 50 Trial rồi bấm **Áp dụng & Khóa Best Parameters**. *(Các tháng bình thường chỉ cần bỏ qua bước này nếu WAPE vẫn ổn định).*
4. **Bước 4 – Đánh giá & Lưu mô hình mới nhất (Trang 06):**
   Vào **06 – Đánh giá mô hình**, bấm **Chạy kiểm định Walk-forward** để kiểm tra WAPE/Bias, sau đó bấm **Huấn luyện & Lưu mô hình cuối**.
5. **Bước 5 – Dự báo 1 tháng tiếp theo & Xuất Excel (Trang 08):**
   Vào **08 – Dự báo tháng tiếp theo**, upload file thời tiết kỳ dự báo (nếu có), xác nhận thông tin ngày 14, bấm **Chạy dự báo 1 tháng tiếp theo** và tải file Excel kết quả.
"""
    )
