"""Điểm vào chính của ứng dụng Streamlit Dự báo Điện thương phẩm Tây Ninh (Hybrid LR-XGBoost + Optuna)."""
from __future__ import annotations

import sys
from pathlib import Path

_ROOT = str(Path(__file__).resolve().parent)
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

import streamlit as st

from src.ui_helpers import init_page

store = init_page("Trang chủ", icon="⚡")

st.title("⚡ Hệ thống Dự báo Điện thương phẩm Tây Ninh")
st.subheader("Mô hình Hybrid Linear Regression – XGBoost tối ưu bằng Optuna TPE (Quy trình ngày 14)")

st.markdown(
    """
Ứng dụng phục vụ dự báo **điện thương phẩm 1 tháng tiếp theo** tại Tây Ninh theo đúng mốc phát hành **ngày 14 hằng tháng**,
tập trung vào tính đúng đắn dữ liệu, **chống rò rỉ dữ liệu tuyệt đối** và vận hành bền vững trên nền tảng Cloud.
"""
)

c1, c2, c3 = st.columns(3)
with c1:
    st.markdown("#### 1. Dữ liệu & Phân tích")
    st.page_link("pages/01_Dashboard.py", label="📊 01. Dashboard tổng quan")
    st.page_link("pages/02_Data_Management.py", label="📁 02. Quản lý dữ liệu Excel")
    st.page_link("pages/03_Data_Analysis.py", label="🔎 03. Phân tích dữ liệu (EDA)")
with c2:
    st.markdown("#### 2. Mô hình & Tối ưu Optuna")
    st.page_link("pages/04_Hybrid_Model.py", label="🧩 04. Cấu hình Hybrid & Ngày TĐ")
    st.page_link("pages/05_Optuna_Optimization.py", label="🎯 05. Tối ưu hóa Optuna TPE")
    st.page_link("pages/06_Model_Evaluation.py", label="📈 06. Đánh giá & Ablation Study")
with c3:
    st.markdown("#### 3. Giải thích & Vận hành")
    st.page_link("pages/07_Model_Explainability.py", label="🧠 07. Giải thích mô hình (SHAP)")
    st.page_link("pages/08_Monthly_Forecasting.py", label="🚀 08. Dự báo tháng tiếp theo")
    st.page_link("pages/09_Orange_Comparison.py", label="🍊 09. So sánh với Orange")
    st.page_link("pages/10_Guide_And_Glossary.py", label="📘 10. Giải thích thông số & File đầu vào")

st.info(
    "**Trạng thái lưu trữ hiện tại:** "
    + store.backend_label()
    + " — Mọi phiên bản dữ liệu, Optuna Study và mô hình đã huấn luyện đều được lưu bền vững."
)
