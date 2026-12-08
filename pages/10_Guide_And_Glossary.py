"""Trang 10 – Trung tâm đường dẫn nạp file dữ liệu, giải thích thông số và hướng dẫn đọc biểu đồ."""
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

init_page("10. Hướng dẫn & Trung tâm nạp file", icon="📘")
st.title("📘 Trang 10 – Trung tâm nạp file, Giải thích thông số & Đồ thị")
st.caption("Tra cứu nhanh bằng tiếng Việt: bấm trực tiếp để mở đúng trang đổ dữ liệu, hiểu rõ file nào bắt buộc và đọc nhanh mọi đồ thị.")

tab_files, tab_metrics, tab_charts, tab_workflow = st.tabs(
    [
        "🗂️ 1. Trung tâm nạp file & Mức độ bắt buộc",
        "🔤 2. Giải thích Chỉ số & Siêu tham số",
        "📊 3. Cách đọc nhanh từng Đồ thị",
        "✅ 4. Quy trình vận hành ngày 14",
    ]
)

# =============================================================================
# TAB 1: TRUNG TÂM ĐƯỜNG DẪN NẠP FILE & GHI CHÚ MỨC ĐỘ TÁC ĐỘNG
# =============================================================================
with tab_files:
    st.subheader("Lối tắt chuyển thẳng đến trang đổ dữ liệu (Click 1 lần)")
    st.caption("Không cần tự tìm menu — bấm vào đúng loại file bạn đang có để chuyển thẳng tới trang nhập liệu tương ứng:")

    def _safe_link(page_path: str, label: str, icon: str) -> None:
        try:
            st.page_link(page_path, label=label, icon=icon, use_container_width=True)
        except Exception:
            st.markdown(f"**{icon} {label}** *(mở từ menu bên trái)*")

    lc1, lc2 = st.columns(2)
    with lc1:
        with st.container(border=True):
            st.markdown("🔴 **BẮT BUỘC — Tác động trực tiếp tới toàn bộ dự báo**")
            st.markdown("**1. File lịch sử điện thương phẩm chốt** (`Du lieu dien thuong pham 2023-2025.xlsx`, sheet `Bang tinh 5 tppt`)")
            st.caption("Thiếu file này hệ thống không thể huấn luyện, kiểm định hay dự báo.")
            _safe_link("pages/02_Data_Management.py", "Mở ngay Trang 02 – Nạp file Lịch sử chốt", "🗂️")

        with st.container(border=True):
            st.markdown("🟡 **TÁC ĐỘNG TRỰC TIẾP KHI DỰ BÁO THÁNG TỚI (Khuyên dùng)**")
            st.markdown("**2. File thời tiết & lịch kỳ dự báo tháng tới** (`ban so lieu du bao.xlsx`, sheet `Sheet1`)")
            st.caption("Cung cấp nhiệt độ, độ ẩm, lượng mưa dự báo cho tháng sắp tới (không cần cột Tổng thương phẩm).")
            _safe_link("pages/08_Monthly_Forecasting.py", "Mở ngay Trang 08 – Nạp file Kỳ dự báo tháng tới", "🔮")

    with lc2:
        with st.container(border=True):
            st.markdown("🟡 **TÁC ĐỘNG TRỰC TIẾP TỚI NGÀY TƯƠNG ĐƯƠNG ($D_t$)**")
            st.markdown("**3. Cấu hình hệ số ngày ($k$), lịch lễ/Tết & ngày cắt điện**")
            st.caption("Tác động trực tiếp tới bước chuẩn hóa $Y_t / D_t$ và hoàn nguyên sản lượng kWh.")
            _safe_link("pages/04_Hybrid_Model.py", "Mở ngay Trang 04 – Chỉnh hệ số Ngày tương đương", "🎛️")

        with st.container(border=True):
            st.markdown("🟢 **TÙY CHỌN BỔ TRỢ (Không bắt buộc để chạy dự báo)**")
            st.markdown("**4. Bản lưu ngày 14 (Snapshots)** & **5. File kết quả đối chứng Orange**")
            st.caption("Bản lưu ngày 14 mở khóa nhánh số ước khi đủ ≥ 12 tháng; file Orange chỉ dùng để so sánh sai số.")
            b_s1, b_s2 = st.columns(2)
            with b_s1:
                _safe_link("pages/02_Data_Management.py", "Nạp Bản lưu ngày 14 (Trang 02)", "🗂️")
            with b_s2:
                _safe_link("pages/09_Orange_Comparison.py", "Nạp file Orange (Trang 09)", "⚖️")

    st.subheader("Bảng quy chuẩn chi tiết các file dữ liệu đầu vào")
    file_guide = pd.DataFrame(
        [
            {
                "Mức độ": "🔴 BẮT BUỘC (Trực tiếp)",
                "Loại file": "1. Dữ liệu lịch sử điện thương phẩm chốt",
                "Tên file ví dụ": "Du lieu dien thuong pham 2023-2025.xlsx",
                "Trang nạp": "Trang 02 – Tab 1",
                "Sheet": "Bang tinh 5 tppt",
                "Cột bắt buộc & đơn vị": "Năm, Tháng, Tổng thương phẩm (đơn vị kWh), Số ngày, Nhiệt độ TB (°C), Độ ẩm (%)",
            },
            {
                "Mức độ": "🟡 KHUYÊN DÙNG (Trực tiếp kỳ tới)",
                "Loại file": "2. Dữ liệu thời tiết kỳ dự báo 1 tháng tới",
                "Tên file ví dụ": "ban so lieu du bao.xlsx",
                "Trang nạp": "Trang 08",
                "Sheet": "Sheet1",
                "Cột bắt buộc & đơn vị": "Năm, Tháng, Nhiệt độ TB (°C), Độ ẩm (%), Lượng mưa (không cần Tổng thương phẩm)",
            },
            {
                "Mức độ": "🟢 TÙY CHỌN (Mở khóa số ước)",
                "Loại file": "3. Bản lưu ngày 14 (Snapshots)",
                "Tên file ví dụ": "Ban_luu_ngay_14.xlsx",
                "Trang nạp": "Trang 02 – Tab 2",
                "Sheet": "Sheet đầu tiên",
                "Cột bắt buộc & đơn vị": "Ngày phát hành (đúng ngày 14), Ước thương phẩm tháng phát hành, Nhiệt độ/Độ ẩm dự báo",
            },
            {
                "Mức độ": "🟢 TÙY CHỌN (Chỉ để đối chiếu)",
                "Loại file": "4. Kết quả dự báo từ Orange",
                "Tên file ví dụ": "Ket_qua_Orange.xlsx / .csv",
                "Trang nạp": "Trang 09",
                "Sheet": "Sheet đầu tiên",
                "Cột bắt buộc & đơn vị": "Năm, Tháng (hoặc YYYY-MM), Thực tế (kWh), Dự báo Orange (kWh)",
            },
        ]
    )
    st.dataframe(file_guide, use_container_width=True, hide_index=True)

    st.subheader("Tải nhanh 3 file Excel mẫu chuẩn (đúng tên cột, đúng font tiếng Việt)")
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
                "Chỉ số": "WAPE (%)",
                "Tên tiếng Việt": "Sai số tuyệt đối có trọng số",
                "Cách hiểu đơn giản": "Tổng sản lượng lệch (kWh) chia cho tổng sản lượng thực tế. Đây là chỉ số QUAN TRỌNG NHẤT để chọn mô hình và tối ưu Optuna.",
                "Mức nào là tốt?": "Càng nhỏ càng tốt (< 2% rất tốt; 2–3% tốt cho dự báo tháng).",
            },
            {
                "Chỉ số": "MAE (kWh)",
                "Tên tiếng Việt": "Sai số tuyệt đối trung bình",
                "Cách hiểu đơn giản": "Trung bình mỗi tháng dự báo lệch bao nhiêu kWh (không phân biệt lệch cao hay thấp).",
                "Mức nào là tốt?": "Càng nhỏ càng tốt (so trực tiếp bằng triệu kWh).",
            },
            {
                "Chỉ số": "RMSE (kWh)",
                "Tên tiếng Việt": "Căn bậc hai sai số bình phương TB",
                "Cách hiểu đơn giản": "Phạt RẤT NẶNG các tháng lệch lớn (như tháng Tết). Nếu RMSE cao hơn MAE nhiều nghĩa là có vài tháng bị vọt sai số.",
                "Mức nào là tốt?": "Càng gần MAE và càng nhỏ càng tốt.",
            },
            {
                "Chỉ số": "MAPE (%)",
                "Tên tiếng Việt": "Sai số phần trăm tuyệt đối TB",
                "Cách hiểu đơn giản": "Trung bình mỗi tháng lệch bao nhiêu % so với thực tế (tự động lọc kỳ có thực tế = 0).",
                "Mức nào là tốt?": "Càng nhỏ càng tốt.",
            },
            {
                "Chỉ số": "sMAPE (%)",
                "Tên tiếng Việt": "Sai số phần trăm đối xứng",
                "Cách hiểu đơn giản": "Phiên bản cân bằng của MAPE để giảm méo khi có tháng sản lượng tụt thấp bất thường.",
                "Mức nào là tốt?": "Càng nhỏ càng tốt.",
            },
            {
                "Chỉ số": "Bias (kWh / %)",
                "Tên tiếng Việt": "Độ thiên lệch hệ thống",
                "Cách hiểu đơn giản": "Dương (+) là hay dự báo CAO hơn thực tế; Âm (−) là hay dự báo THẤP hơn thực tế.",
                "Mức nào là tốt?": "Càng gần 0 càng tốt (trong khoảng ±1%).",
            },
            {
                "Chỉ số": "R²",
                "Tên tiếng Việt": "Hệ số xác định",
                "Cách hiểu đơn giản": "Tỷ lệ biến động thực tế mà mô hình giải thích được (tối đa = 1,0). Chỉ dùng tham khảo thêm.",
                "Mức nào là tốt?": "Gần 1,0 (ví dụ > 0,90 là bám sát xu hướng).",
            },
        ]
    )
    st.dataframe(metrics_vi, use_container_width=True, hide_index=True)

    st.subheader("B. 8 siêu tham số XGBoost & thuật ngữ trong Optuna (Trang 05)")
    params_vi = pd.DataFrame(
        [
            {"Siêu tham số": "Số lần thử / Hạt giống (Seed)", "Nghĩa dễ hiểu": "Mỗi lần thử là 1 bộ tham số Optuna kiểm tra. Seed = 42 đảm bảo chạy lại ra đúng kết quả cũ.", "Gợi ý": "Mặc định 50 lần thử (~15–20 giây)."},
            {"Siêu tham số": "Số cây quyết định (n_estimators)", "Nghĩa dễ hiểu": "Số cây cộng dồn trong XGBoost (50–250). Quá nhiều cây dễ học vẹt.", "Gợi ý": "50–250."},
            {"Siêu tham số": "Độ sâu tối đa (max_depth)", "Nghĩa dễ hiểu": "Độ sâu mỗi cây (1–3). Dữ liệu tháng ~47–60 dòng cần cây nông để không học vẹt nhiễu.", "Gợi ý": "1–3."},
            {"Siêu tham số": "Tốc độ học (learning_rate)", "Nghĩa dễ hiểu": "Bước điều chỉnh mỗi cây (0,01–0,15). Nhỏ thì học chậm nhưng mượt và ổn định.", "Gợi ý": "0,01–0,15."},
            {"Siêu tham số": "Trọng số lá tối thiểu (min_child_weight)", "Nghĩa dễ hiểu": "Số mẫu tối thiểu ở nhánh lá (1–8). Lớn giúp mô hình thận trọng, không chạy theo 1–2 tháng bất thường.", "Gợi ý": "1–8."},
            {"Siêu tham số": "Tỷ lệ lấy mẫu dòng (subsample)", "Nghĩa dễ hiểu": "Tỷ lệ tháng lấy ngẫu nhiên cho mỗi cây (0,7–1,0) nhằm chống học vẹt.", "Gợi ý": "0,7–1,0."},
            {"Siêu tham số": "Tỷ lệ lấy mẫu cột (colsample_bytree)", "Nghĩa dễ hiểu": "Tỷ lệ biến lấy ngẫu nhiên cho mỗi cây (0,7–1,0) để không lệ thuộc 1 biến duy nhất.", "Gợi ý": "0,7–1,0."},
            {"Siêu tham số": "Hệ số phạt L1 / L2 (reg_alpha, reg_lambda)", "Nghĩa dễ hiểu": "Làm mượt trọng số, giảm độ nhạy quá mức trước nhiễu dữ liệu.", "Gợi ý": "L1: 0–5; L2: 0,5–10."},
        ]
    )
    st.dataframe(params_vi, use_container_width=True, hide_index=True)

# =============================================================================
# TAB 3: CÁCH ĐỌC NHANH TỪNG ĐỒ THỊ
# =============================================================================
with tab_charts:
    st.subheader("Nhóm 1 – Đồ thị Phân tích phụ tải & Thời tiết (Trang 03)")
    eda_charts = pd.DataFrame(
        [
            {"Đồ thị": "1. Diễn biến sản lượng theo tháng", "Cách đọc nhanh": "Đường đi lên đều theo năm chứng tỏ có xu hướng tăng trưởng (lý do phải tách xu hướng tuyến tính). Các điểm tụt sâu rơi vào tháng Tết."},
            {"Đồ thị": "2. Bản đồ nhiệt Năm × Tháng", "Cách đọc nhanh": "Ô màu càng đậm là sản lượng càng cao — nhìn ra ngay mùa nắng nóng cao điểm và tháng Tết thấp điểm."},
            {"Đồ thị": "3. Bản đồ nhiệt tương quan", "Cách đọc nhanh": "Gần +1 (đỏ đậm) là cùng tăng; gần −1 (xanh đậm) là ngược chiều; gần 0 là ít liên hệ tuyến tính."},
            {"Đồ thị": "4 & 5. Kiểm định dừng (ADF/KPSS) & ACF/PACF", "Cách đọc nhanh": "Nếu chuỗi không dừng (ADF p > 0,05) thì cần tách xu hướng. Cột ACF/PACF vượt đường đứt đỏ cho thấy tính mùa vụ rõ (vd: độ trễ 12 tháng)."},
            {"Đồ thị": "6 & 7. Xu hướng tuyến tính & Phần dư", "Cách đọc nhanh": "Đường nét đứt cam là xu hướng tăng dài hạn; phần dư dao động quanh 0 bên dưới chính là phần XGBoost sẽ học."},
        ]
    )
    st.dataframe(eda_charts, use_container_width=True, hide_index=True)

    st.subheader("Nhóm 2 – 7 Đồ thị Tối ưu Optuna (Trang 05)")
    opt_charts = pd.DataFrame(
        [
            {"Đồ thị": "1. Lịch sử tối ưu hóa sai số", "Cách đọc nhanh": "Đường đỏ giảm dần rồi đi ngang nghĩa là Optuna đã hội tụ tốt."},
            {"Đồ thị": "2. Mức độ ảnh hưởng siêu tham số", "Cách đọc nhanh": "Thanh nào dài nhất là tham số tác động mạnh nhất tới sai số WAPE."},
            {"Đồ thị": "3 & 4. Biểu đồ phân tán & Bản đồ đồng mức", "Cách đọc nhanh": "Vùng có nhiều chấm thấp hoặc màu xanh đậm nhất chính là vùng giá trị tối ưu."},
            {"Đồ thị": "5. Biểu đồ tọa độ song song", "Cách đọc nhanh": "Lần theo các đường màu xanh đậm nhất để thấy tổ hợp 8 tham số tốt nhất."},
            {"Đồ thị": "6 & 7. Phân bố sai số & Top 10 lần thử", "Cách đọc nhanh": "Top 10 chênh lệch nhau ít chứng tỏ mô hình ổn định, không ăn may."},
        ]
    )
    st.dataframe(opt_charts, use_container_width=True, hide_index=True)

    st.subheader("Nhóm 3 – Đồ thị Đánh giá, Giám sát & Giải thích SHAP (Trang 06 & 07)")
    eval_charts = pd.DataFrame(
        [
            {"Đồ thị": "Thực tế và Dự báo / Đối chiếu y = x", "Cách đọc nhanh": "Đường dự báo bám sát đường thực tế và các chấm tụ sát đường chéo y = x là đạt yêu cầu."},
            {"Đồ thị": "Sai lệch từng tháng (Đỏ/Xanh)", "Cách đọc nhanh": "Đỏ = dự báo cao hơn thực tế; Xanh = dự báo thấp hơn thực tế. Xen kẽ đều đỏ/xanh chứng tỏ không bị lệch hệ thống (Bias gần 0)."},
            {"Đồ thị": "WAPE trượt 3 tháng & ACF phần dư", "Cách đọc nhanh": "Nếu WAPE trượt tăng kéo dài gần đây → phụ tải đổi quy luật, nên chạy lại Optuna. Cột ACF phần dư nằm trong dải đứt đỏ là đẹp."},
            {"Đồ thị": "Khoảng tin cậy dự báo 80%", "Cách đọc nhanh": "Đa số điểm thực tế nằm trong dải băng mờ nghĩa là khoảng tin cậy đáng tin."},
            {"Đồ thị": "Thử nghiệm bật/tắt thành phần (Ablation)", "Cách đọc nhanh": "Tắt thành phần nào mà WAPE tăng vọt chứng tỏ thành phần đó rất quan trọng (vd: tách xu hướng & ngày tương đương)."},
            {"Đồ thị": "Biểu đồ phân bố SHAP (Đỏ/Xanh)", "Cách đọc nhanh": "Chấm ĐỎ = biến có giá trị cao, XANH = thấp; nằm BÊN PHẢI vạch 0 là đẩy dự báo tăng, BÊN TRÁI là kéo giảm (không diễn giải thành nhân quả)."},
        ]
    )
    st.dataframe(eval_charts, use_container_width=True, hide_index=True)

# =============================================================================
# TAB 4: QUY TRÌNH VẬN HÀNH NGÀY 14
# =============================================================================
with tab_workflow:
    st.subheader("Checklist 5 bước vận hành định kỳ ngày 14 hằng tháng")
    st.markdown(
        """
1. **Bước 1 – Nạp số chốt tháng mới (Trang 02):** Bổ sung 1 dòng tháng mới chốt hoặc nạp lại file lịch sử mới nhất → kiểm tra xanh hợp lệ → bấm **Lưu dữ liệu**.
2. **Bước 2 – Kiểm tra Ngày tương đương tháng tới (Trang 04):** Kiểm tra lịch nghỉ lễ, Tết và ngày cắt điện kế hoạch của tháng cần dự báo.
3. **Bước 3 – Tối ưu lại tham số (Trang 05 — định kỳ 3–6 tháng/lần hoặc khi nạp đủ 60 tháng):** Chạy 50 lần thử Optuna → bấm **Áp dụng & Khóa bộ tham số tối ưu**.
4. **Bước 4 – Đánh giá, Lưu mô hình & Xuất báo cáo (Trang 06):** Chạy kiểm định → bấm **Huấn luyện & Lưu mô hình cuối** → tải **file Excel 11 Sheet** hoặc **file Word (.docx)** để gửi AI phân tích sâu.
5. **Bước 5 – Dự báo 1 tháng tiếp theo (Trang 08):** Nạp file thời tiết kỳ dự báo (nếu có) → xác nhận dữ liệu ngày 14 → bấm **Chạy dự báo 1 tháng tiếp theo** → tải kết quả Excel.
"""
    )
