"""Trang 7 – Giải thích mô hình (XGBoost Feature Importance, SHAP Summary/Bar/Dependence, phân tích tháng sai lệch lớn)."""
from __future__ import annotations

import sys
from pathlib import Path

_ROOT = str(Path(__file__).resolve().parent.parent)
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)


import streamlit as st

from src.backtesting import prepare_indexed_history
from src.explainability import (
    analyze_group_contributions,
    analyze_worst_error_months,
    compute_explainability,
)
from src.feature_engineering import add_safe_lag_features
from src.hybrid_model import HybridLRXGBModel
from src.ui_helpers import init_page, prettify_df, pretty_label
from src.visualization import (
    plot_shap_bar,
    plot_shap_dependence,
    plot_shap_summary_beeswarm,
    plot_xgb_feature_importance,
)

init_page("07. Giải thích mô hình", icon="💡")
st.title("💡 Trang 7 – Giải thích mô hình (Feature Importance & SHAP)")

st.info(
    "**Lưu ý phương pháp luận:** Giá trị SHAP phản ánh mức đóng góp của từng biến vào dự báo phần dư ($\\hat{e}_t$) "
    "của mô hình XGBoost trên tập dữ liệu quan sát, **không diễn giải thành quan hệ nhân quả trực tiếp**."
)

df = st.session_state.get("cleaned_df")
if df is None or df.empty:
    st.warning("Chưa có dữ liệu. Vui lòng nạp Excel tại trang **02 – Quản lý dữ liệu**.")
    st.stop()

prep = prepare_indexed_history(df, k_dict=st.session_state["k_dict"])
feat_full = add_safe_lag_features(prep, prep, snapshots=st.session_state.get("snapshots_df"))

model = st.session_state.get("trained_model")
if model is None:
    with st.spinner("Chưa có mô hình lưu sẵn — đang huấn luyện nhanh theo cấu hình hiện tại để giải thích..."):
        model = HybridLRXGBModel(st.session_state["hybrid_config"]).fit(feat_full)

exp = compute_explainability(model, feat_full)

c1, c2 = st.columns(2)
with c1:
    st.plotly_chart(plot_xgb_feature_importance(exp.feature_importance_df), use_container_width=True)
with c2:
    if exp.shap_available and not exp.shap_mean_abs_df.empty:
        st.plotly_chart(plot_shap_bar(exp.shap_mean_abs_df), use_container_width=True)
    else:
        st.warning(exp.shap_message)

if exp.shap_available and exp.shap_values is not None:
    st.plotly_chart(plot_shap_summary_beeswarm(exp.shap_values, exp.x_eval), use_container_width=True)

    sel_feat = st.selectbox("Chọn biến xem biểu đồ mức ảnh hưởng (SHAP)", list(exp.x_eval.columns), format_func=pretty_label)
    st.plotly_chart(plot_shap_dependence(exp.shap_values, exp.x_eval, sel_feat), use_container_width=True)

    st.subheader("Phân tích đóng góp theo nhóm biến (Thời tiết, Độ trễ, Thời gian)")
    grp_df = analyze_group_contributions(exp.shap_mean_abs_df)
    st.dataframe(grp_df, use_container_width=True, hide_index=True)

st.subheader("Phân tích các tháng dự báo sai lệch lớn nhất")
eval_detail = st.session_state.get("eval_detail_df")
if eval_detail is not None and not eval_detail.empty:
    worst_df = analyze_worst_error_months(eval_detail, top_n=5)
    st.dataframe(prettify_df(worst_df), use_container_width=True, hide_index=True)
else:
    st.info("Chạy kiểm định tại trang **06 – Đánh giá mô hình** để xem bảng các tháng có sai số cao nhất.")
