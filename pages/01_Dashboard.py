"""Trang 1 – Dashboard tổng quan."""
from __future__ import annotations

import sys
from pathlib import Path

_ROOT = str(Path(__file__).resolve().parent.parent)
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)


import pandas as pd
import streamlit as st

from src.backtesting import compute_time_split_plan, prepare_indexed_history, run_walk_forward
from src.config import COL_ENERGY
from src.ui_helpers import fmt_kwh, fmt_mkwh, fmt_pct, init_page, prettify_df
from src.visualization import plot_actual_vs_predicted, plot_monthly_energy

store = init_page("01. Dashboard tổng quan", icon="📊")
st.title("📊 Trang 1 – Bảng điều khiển tổng quan")

df = st.session_state.get("cleaned_df")
if df is None or df.empty:
    st.warning("Chưa có dữ liệu điện thương phẩm. Vui lòng nạp file Excel tại trang **02 – Quản lý dữ liệu Excel**.")
    st.stop()

meta = st.session_state.get("dataset_meta") or {}
run_meta = st.session_state.get("run_metadata") or {}
best_params = st.session_state.get("best_params") or {}
trained_model = st.session_state.get("trained_model")
eval_detail = st.session_state.get("eval_detail_df")
eval_metrics = st.session_state.get("eval_stage_metrics") or {}

# Nếu chưa có kết quả đánh giá trong session, cho phép chạy nhanh 1 lần theo cấu hình hiện tại
if eval_detail is None and len(df) >= 24:
    with st.spinner("Đang tổng hợp kết quả kiểm định theo cấu hình hiện tại..."):
        prep = prepare_indexed_history(df, k_dict=st.session_state["k_dict"])
        plan = compute_time_split_plan(len(prep))
        eval_detail, eval_metrics = run_walk_forward(
            prep,
            st.session_state["hybrid_config"],
            plan,
            stage="all",
            snapshots=st.session_state.get("snapshots_df"),
        )
        st.session_state["eval_detail_df"] = eval_detail
        st.session_state["eval_stage_metrics"] = eval_metrics

test_m = eval_metrics.get("Final Test") or eval_metrics.get("Validation") or {}

r1c1, r1c2, r1c3, r1c4 = st.columns(4)
r1c1.metric("Tổng số tháng dữ liệu", f"{len(df)} tháng")
r1c2.metric("Khoảng thời gian", meta.get("date_range", "—"))
r1c3.metric("Sản lượng bình quân", fmt_mkwh(float(df[COL_ENERGY].mean())))
r1c4.metric("Trạng thái mô hình", "Đã huấn luyện" if trained_model is not None else "Chưa lưu mô hình")

r2c1, r2c2, r2c3, r2c4 = st.columns(4)
r2c1.metric("Sai số WAPE (Kiểm tra cuối)", fmt_pct(test_m.get("WAPE (%)")))
r2c2.metric("Sai số MAE (Kiểm tra cuối)", fmt_mkwh(test_m.get("MAE (kWh)")))
r2c3.metric("Sai số RMSE (Kiểm tra cuối)", fmt_mkwh(test_m.get("RMSE (kWh)")))
r2c4.metric("Độ lệch Bias (Kiểm tra cuối)", fmt_mkwh(test_m.get("Bias (kWh)")))

st.subheader("Biểu đồ so sánh Thực tế và Dự báo")
if eval_detail is not None and not eval_detail.empty:
    st.plotly_chart(plot_actual_vs_predicted(eval_detail), use_container_width=True)
else:
    st.plotly_chart(plot_monthly_energy(df), use_container_width=True)

col_left, col_right = st.columns(2)
with col_left:
    st.subheader("Bộ siêu tham số tối ưu hiện hành")
    if best_params:
        st.dataframe(
            prettify_df(pd.DataFrame([{"Siêu tham số": k, "Giá trị": v} for k, v in best_params.items()])),
            use_container_width=True,
            hide_index=True,
        )
    else:
        st.info("Chưa chạy Optuna. Đang dùng bộ tham số mặc định trong `src/config.py`.")

with col_right:
    st.subheader("Thông tin phiên bản & Tối ưu gần nhất")
    st.markdown(f"- **Phiên bản dữ liệu:** `{meta.get('version_tag', '—')}` ({meta.get('filename', '—')})")
    st.markdown(f"- **Thời điểm huấn luyện/tối ưu gần nhất (UTC):** `{run_meta.get('trained_at_utc', 'Chưa ghi nhận')}`")
    st.markdown(f"- **Hệ thống lưu trữ:** {store.backend_label()}")
    if len(df) < 60:
        st.warning(f"Bộ dữ liệu hiện có **{len(df)} tháng** (< 60 tháng mục tiêu). Hệ thống đang dùng chế độ phân chia thích ứng và sẽ tự động chuyển sang mốc chuẩn 1–35 / 36–47 / 48 / 49–60 khi nạp đủ 60 tháng.")
