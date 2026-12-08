"""Trang 3 – Phân tích dữ liệu (EDA, Thời tiết, Ngày tương đương, ADF/KPSS/ACF/PACF, Xu hướng & Phần dư)."""
from __future__ import annotations

import sys
from pathlib import Path

_ROOT = str(Path(__file__).resolve().parent.parent)
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)


import numpy as np
import plotly.express as px
import streamlit as st

from src.backtesting import prepare_indexed_history
from src.config import COL_ENERGY, COL_EQ_DAYS, COL_HUMID, COL_RAIN, COL_TEMP
from src.ui_helpers import init_page
from src.visualization import (
    plot_acf_pacf,
    plot_correlation_heatmap,
    plot_linear_trend_and_residual,
    plot_monthly_energy,
    plot_year_month_heatmap,
    run_stationarity_tests,
)

init_page("03. Phân tích dữ liệu", icon="📈")
st.title("📈 Trang 3 – Phân tích dữ liệu chuyên sâu (EDA)")

df = st.session_state.get("cleaned_df")
if df is None or df.empty:
    st.warning("Chưa có dữ liệu. Vui lòng nạp Excel tại trang **02 – Quản lý dữ liệu Excel**.")
    st.stop()

prep = prepare_indexed_history(df, k_dict=st.session_state["k_dict"])
prep_reset = prep.reset_index(drop=True)

st.plotly_chart(plot_monthly_energy(prep_reset), use_container_width=True)

c1, c2 = st.columns(2)
with c1:
    st.plotly_chart(plot_year_month_heatmap(prep_reset), use_container_width=True)
with c2:
    st.plotly_chart(plot_correlation_heatmap(prep_reset), use_container_width=True)

st.subheader("Phân tích Thời tiết & Ngày tương đương")
wc1, wc2 = st.columns(2)
labels = [f"{int(y)}-{int(m):02d}" for y, m in zip(prep_reset["Năm"], prep_reset["Tháng"])]
with wc1:
    if COL_TEMP in prep_reset.columns:
        fig_t = px.line(x=labels, y=prep_reset[COL_TEMP], markers=True, title="Nhiệt độ trung bình (°C)", template="plotly_white")
        fig_t.update_layout(height=320, xaxis_title="Tháng", yaxis_title="°C")
        st.plotly_chart(fig_t, use_container_width=True)
    if COL_RAIN in prep_reset.columns:
        fig_r = px.bar(x=labels, y=prep_reset[COL_RAIN], title="Lượng mưa trung bình", template="plotly_white")
        fig_r.update_layout(height=320, xaxis_title="Tháng", yaxis_title="Lượng mưa")
        st.plotly_chart(fig_r, use_container_width=True)
with wc2:
    if COL_HUMID in prep_reset.columns:
        fig_h = px.line(x=labels, y=prep_reset[COL_HUMID], markers=True, title="Độ ẩm trung bình (%)", template="plotly_white")
        fig_h.update_layout(height=320, xaxis_title="Tháng", yaxis_title="%")
        st.plotly_chart(fig_h, use_container_width=True)
    fig_d = px.line(x=labels, y=prep_reset[COL_EQ_DAYS], markers=True, title="Số ngày tương đương (D_t)", template="plotly_white")
    fig_d.update_layout(height=320, xaxis_title="Tháng", yaxis_title="Ngày tương đương")
    st.plotly_chart(fig_d, use_container_width=True)

st.subheader("Kiểm định tính dừng (ADF / KPSS) & Tự tương quan (ACF / PACF)")
series_choice = st.radio(
    "Chọn chuỗi phân tích",
    ["Sản lượng gốc Y_t (kWh)", "Chuỗi đã biến đổi z_t = ln(1 + Y_t/D_t)"],
    horizontal=True,
)
if "z_t" in series_choice:
    target_series = np.log1p(prep_reset[COL_ENERGY] / prep_reset[COL_EQ_DAYS])
else:
    target_series = prep_reset[COL_ENERGY]

stat_df = run_stationarity_tests(target_series)
if not stat_df.empty:
    st.dataframe(stat_df, use_container_width=True, hide_index=True)

ac1, ac2 = st.columns(2)
with ac1:
    st.plotly_chart(plot_acf_pacf(target_series, kind="acf"), use_container_width=True)
with ac2:
    st.plotly_chart(plot_acf_pacf(target_series, kind="pacf"), use_container_width=True)

st.subheader("Xu hướng tuyến tính & Phần dư sau tách xu hướng")
fig_trend, fig_res = plot_linear_trend_and_residual(prep_reset)
st.plotly_chart(fig_trend, use_container_width=True)
st.plotly_chart(fig_res, use_container_width=True)
