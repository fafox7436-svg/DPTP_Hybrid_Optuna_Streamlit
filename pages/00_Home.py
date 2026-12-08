"""Trang chủ giới thiệu và điều hướng nhanh hệ thống dự báo điện thương phẩm Tây Ninh."""
from __future__ import annotations

import sys
from pathlib import Path

_ROOT = str(Path(__file__).resolve().parent.parent)
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

import streamlit as st

from src.ui_helpers import init_page

store = init_page("Trang chủ", icon="⚡")

st.title("⚡ Hệ thống Dự báo Điện thương phẩm Tây Ninh")
st.subheader("Mô hình lai Hồi quy Tuyến tính – XGBoost tối ưu bằng Optuna (Quy trình ngày 14)")

st.markdown(
    """
Ứng dụng phục vụ dự báo **điện thương phẩm 1 tháng tiếp theo** tại Tây Ninh theo đúng mốc phát hành **ngày 14 hằng tháng**,
tập trung vào tính đúng đắn dữ liệu, **chống rò rỉ dữ liệu tuyệt đối** và vận hành bền vững trên nền tảng Cloud.
"""
)

c1, c2, c3 = st.columns(3)
with c1:
    st.markdown("#### 1. Dữ liệu & Phân tích")
    st.markdown("- **01. Tổng quan:** Xem nhanh sai số, sản lượng bình quân và trạng thái mô hình.")
    st.markdown("- **02. Quản lý dữ liệu Excel:** Nạp dữ liệu lịch sử, cập nhật tháng mới, kiểm tra lỗi và khôi phục phiên bản.")
    st.markdown("- **03. Phân tích dữ liệu:** Xem xu hướng, mùa vụ, thời tiết, tương quan và kiểm định tính dừng.")
with c2:
    st.markdown("#### 2. Mô hình & Tối ưu")
    st.markdown("- **04. Cấu hình mô hình & Ngày tương đương:** Bật/tắt nhóm biến, chỉnh hệ số ngày và xem độ nhạy.")
    st.markdown("- **05. Tối ưu siêu tham số (Optuna):** Tìm bộ tham số giảm sai số WAPE thấp nhất.")
    st.markdown("- **06. Đánh giá & Kiểm định:** Kiểm định cuốn chiếu theo thời gian, thử nghiệm bật/tắt thành phần và xuất Excel 11 sheet.")
with c3:
    st.markdown("#### 3. Giải thích & Vận hành")
    st.markdown("- **07. Giải thích mô hình (SHAP):** Xem biến nào ảnh hưởng mạnh nhất và phân tích tháng sai lệch lớn.")
    st.markdown("- **08. Dự báo tháng tiếp theo:** Quy trình 11 bước dự báo 1 tháng tới tại ngày 14 và xuất Excel.")
    st.markdown("- **09. So sánh với Orange:** Đối chiếu trực tiếp với kết quả xuất từ Orange.")
    st.markdown("- **10. Hướng dẫn & Tra cứu:** Giải thích tiếng Việt mọi biểu đồ, thông số và tải file Excel mẫu chuẩn.")

st.info(
    "**Kho lưu trữ hiện tại:** "
    + store.backend_label()
    + " — Mọi phiên bản dữ liệu, phiên tối ưu Optuna và mô hình đã huấn luyện đều được lưu giữ an toàn."
)
