"""Trang 9 – So sánh với kết quả Orange (tự động ghép theo tháng, xác nhận loại mô hình Orange, đối chứng phụ)."""
from __future__ import annotations

import sys
from pathlib import Path

_ROOT = str(Path(__file__).resolve().parent.parent)
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)


import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from src.backtesting import compute_time_split_plan, prepare_indexed_history, run_walk_forward
from src.config import HybridConfig
from src.evaluation import compute_metrics
from src.ui_helpers import fmt_mkwh, fmt_pct, init_page
from src.visualization import plot_orange_comparison

init_page("09. So sánh với Orange", icon="⚖️")
st.title("⚖️ Trang 9 – So sánh Hybrid LR–XGBoost với kết quả Orange")

st.warning(
    "**Lưu ý từ kết quả kiểm tra workflow `du bao dien thuong pham.ows`:** "
    "Widget `Gradient Boosting` trong file `.ows` gốc đang đặt `method_index = 0` (**Gradient Boosting của scikit-learn**), "
    "chưa chuyển sang `Extreme Gradient Boosting (xgboost)` (`method_index = 1`). "
    "Vui lòng xác nhận đúng loại mô hình đã xuất file kết quả từ Orange bên dưới để đảm bảo tính trung thực khi đối chiếu."
)

orange_model_type = st.selectbox(
    "Xác nhận thuật toán thực tế đã chạy trong file kết quả Orange tải lên",
    [
        "Orange Extreme Gradient Boosting (XGBoost — đã xác nhận method_index = 1)",
        "Orange Gradient Boosting (scikit-learn — mặc định trong file .ows gốc)",
        "Mô hình Orange khác (ghi rõ theo file)",
    ],
)
orange_short = "Orange XGBoost" if "XGBoost" in orange_model_type else "Orange GB (sklearn)"

eval_detail = st.session_state.get("eval_detail_df")
if eval_detail is None or eval_detail.empty:
    st.info("Hãy chạy kiểm định tại trang **06 – Đánh giá mô hình** trước để có chuỗi dự báo Hybrid đối chiếu.")
    st.stop()

up_orange = st.file_uploader("Upload kết quả dự báo từ Orange (.xlsx hoặc .csv)", type=["xlsx", "xls", "csv"])
if up_orange is not None:
    if up_orange.name.lower().endswith(".csv"):
        o_df = pd.read_csv(up_orange)
    else:
        o_df = pd.read_excel(up_orange)
    st.markdown("**Xem trước file Orange (5 dòng đầu):**")
    st.dataframe(o_df.head(5), use_container_width=True)

    cols = list(o_df.columns)
    c1, c2, c3, c4 = st.columns(4)
    col_year = c1.selectbox("Cột Năm (hoặc Kỳ YYYY-MM)", cols)
    col_month = c2.selectbox("Cột Tháng (chọn '(Không dùng)' nếu cột trước là YYYY-MM)", ["(Không dùng)"] + cols)
    col_actual = c3.selectbox("Cột Sản lượng thực tế (kWh)", cols, index=min(1, len(cols) - 1))
    col_pred = c4.selectbox(f"Cột Dự báo {orange_short} (kWh)", cols, index=min(2, len(cols) - 1))

    tmp = o_df.copy()
    if col_month == "(Không dùng)":
        tmp["Kỳ"] = pd.to_datetime(tmp[col_year].astype(str), errors="coerce").dt.to_period("M").astype(str)
    else:
        tmp["Kỳ"] = [f"{int(y):04d}-{int(m):02d}" for y, m in zip(tmp[col_year], tmp[col_month])]
    tmp["Thực tế Orange (kWh)"] = pd.to_numeric(tmp[col_actual], errors="coerce")
    tmp["Orange (kWh)"] = pd.to_numeric(tmp[col_pred], errors="coerce")

    hyb = eval_detail[["Kỳ dự báo", "Thực tế (kWh)", "Dự báo (kWh)"]].rename(
        columns={"Kỳ dự báo": "Kỳ", "Dự báo (kWh)": "Hybrid (kWh)"}
    )
    merged = hyb.merge(tmp[["Kỳ", "Orange (kWh)"]], on="Kỳ", how="inner").dropna()

    if merged.empty:
        st.error("Không ghép được tháng chung nào giữa file Orange và tập kiểm định Hybrid. Kiểm tra lại định dạng Năm/Tháng.")
    else:
        st.success(f"Đã ghép thành công **{len(merged)} tháng** chung giữa Hybrid và {orange_short}.")
        m_hyb = compute_metrics(merged["Thực tế (kWh)"], merged["Hybrid (kWh)"])
        m_org = compute_metrics(merged["Thực tế (kWh)"], merged["Orange (kWh)"])

        comp_tbl = pd.DataFrame(
            [
                {"Mô hình": orange_short, **{k: m_org[k] for k in ["WAPE (%)", "MAE (kWh)", "RMSE (kWh)", "MAPE (%)", "Bias (kWh)", "R²"]}},
                {"Mô hình": "Hybrid LR–XGBoost (Optuna)", **{k: m_hyb[k] for k in ["WAPE (%)", "MAE (kWh)", "RMSE (kWh)", "MAPE (%)", "Bias (kWh)", "R²"]}},
            ]
        )
        st.session_state["orange_comparison_df"] = comp_tbl
        st.dataframe(comp_tbl, use_container_width=True, hide_index=True)

        wape_imp = m_org["WAPE (%)"] - m_hyb["WAPE (%)"]
        rel_imp = (wape_imp / m_org["WAPE (%)"] * 100.0) if m_org["WAPE (%)"] > 0 else 0.0
        st.metric(
            f"Mức cải thiện WAPE (Hybrid so với {orange_short})",
            f"{wape_imp:+.3f} điểm %",
            delta=f"{rel_imp:+.1f}% tương đối",
        )

        fig_line, fig_err = plot_orange_comparison(merged, orange_label=orange_short)
        st.plotly_chart(fig_line, use_container_width=True)
        st.plotly_chart(fig_err, use_container_width=True)

        fig_bar = go.Figure(
            go.Bar(
                x=[orange_short, "Hybrid LR–XGBoost"],
                y=[m_org["WAPE (%)"], m_hyb["WAPE (%)"]],
                marker_color=["#D95F02", "#008080"],
                text=[f"{m_org['WAPE (%)']:.3f}%", f"{m_hyb['WAPE (%)']:.3f}%"],
                textposition="outside",
            )
        )
        fig_bar.update_layout(title="So sánh WAPE tổng thể (%)", template="plotly_white", height=360, yaxis_title="WAPE (%)")
        st.plotly_chart(fig_bar, use_container_width=True)

st.divider()
with st.expander("Nghiên cứu đối chứng phụ: Chạy XGBoost trực tiếp trong Python (không tách xu hướng & không ngày TĐ)"):
    if st.button("Chạy đối chứng Pure XGBoost trên Final Test"):
        df = st.session_state["cleaned_df"]
        prep = prepare_indexed_history(df, k_dict=st.session_state["k_dict"])
        plan = compute_time_split_plan(len(prep))
        pure_cfg = HybridConfig.from_dict(st.session_state["hybrid_config"].to_dict())
        pure_cfg.use_equivalent_days = False
        pure_cfg.use_log_transform = False
        pure_cfg.use_linear_trend = False
        pure_detail, pure_m = run_walk_forward(prep, pure_cfg, plan, stage="test", snapshots=st.session_state.get("snapshots_df"))
        hyb_test_m = (st.session_state.get("eval_stage_metrics") or {}).get("Final Test", {})
        st.dataframe(
            pd.DataFrame(
                [
                    {"Mô hình (Final Test)": "Pure XGBoost (Python đối chứng phụ)", **pure_m["Final Test"]},
                    {"Mô hình (Final Test)": "Hybrid LR–XGBoost (Hệ thống chính)", **hyb_test_m},
                ]
            ),
            use_container_width=True,
            hide_index=True,
        )
