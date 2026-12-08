"""Điểm vào chính của ứng dụng Streamlit với thanh điều hướng 100% tiếng Việt và biểu tượng chủ đề điện lực – dự báo."""
from __future__ import annotations

import sys
from pathlib import Path

_ROOT = str(Path(__file__).resolve().parent)
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

import streamlit as st

st.set_page_config(
    page_title="Dự báo Điện thương phẩm Tây Ninh",
    page_icon="⚡",
    layout="wide",
)

nav = st.navigation(
    {
        "Tổng quan & Dữ liệu phụ tải": [
            st.Page("pages/00_Home.py", title="Trang chủ", icon="⚡", default=True),
            st.Page("pages/01_Dashboard.py", title="01. Bảng điều khiển tổng quan", icon="📊"),
            st.Page("pages/02_Data_Management.py", title="02. Quản lý dữ liệu Excel", icon="🗂️"),
            st.Page("pages/03_Data_Analysis.py", title="03. Phân tích phụ tải & Thời tiết", icon="📈"),
        ],
        "Mô hình lai & Tối ưu hóa": [
            st.Page("pages/04_Hybrid_Model.py", title="04. Cấu hình & Ngày tương đương", icon="🎛️"),
            st.Page("pages/05_Optuna_Optimization.py", title="05. Tối ưu siêu tham số (Optuna)", icon="🎯"),
            st.Page("pages/06_Model_Evaluation.py", title="06. Đánh giá & Xuất báo cáo", icon="✅"),
            st.Page("pages/07_Model_Explainability.py", title="07. Giải thích mô hình (SHAP)", icon="💡"),
        ],
        "Dự báo & Tra cứu nhanh": [
            st.Page("pages/08_Monthly_Forecasting.py", title="08. Dự báo tháng tiếp theo", icon="🔮"),
            st.Page("pages/09_Orange_Comparison.py", title="09. Đối chiếu với Orange", icon="⚖️"),
            st.Page("pages/10_Guide_And_Glossary.py", title="10. Hướng dẫn & Trung tâm nạp file", icon="📘"),
        ],
    }
)
nav.run()
