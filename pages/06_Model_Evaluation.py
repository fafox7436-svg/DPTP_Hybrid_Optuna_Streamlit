"""Trang 6 – Đánh giá mô hình (Walk-forward Validation/Final Test, 9 biểu đồ, Drift, Ablation Study, Xuất Excel 11 sheet)."""
from __future__ import annotations

import sys
from pathlib import Path

_ROOT = str(Path(__file__).resolve().parent.parent)
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)


import pandas as pd
import streamlit as st

from src.backtesting import compute_time_split_plan, prepare_indexed_history, run_ablation_study, run_walk_forward
from src.evaluation import METRIC_DEFINITIONS, PEAK_METRIC_DEFINITIONS, compute_peak_metrics
from src.explainability import compute_explainability
from src.exporter import export_full_excel_report, export_full_word_report
from src.hybrid_model import HybridLRXGBModel
from src.model_manager import save_trained_bundle
from src.ui_helpers import fmt_mkwh, fmt_pct, init_page, prettify_df
from src.visualization import (
    plot_ablation_wape,
    plot_acf_pacf,
    plot_actual_vs_predicted,
    plot_actual_vs_predicted_scatter,
    plot_conformal_forecast_interval,
    plot_forecast_error,
    plot_forecast_error_heatmap,
    plot_monthly_error_distribution,
    plot_residual_distribution,
    plot_residual_over_time,
    plot_rolling_wape,
)

store = init_page("06. Đánh giá mô hình", icon="✅")
st.title("✅ Trang 6 – Đánh giá mô hình & Ablation Study")

df = st.session_state.get("cleaned_df")
if df is None or df.empty or len(df) < 24:
    st.warning("Cần ít nhất 24 tháng dữ liệu tại trang **02 – Quản lý dữ liệu**.")
    st.stop()

prep = prepare_indexed_history(df, k_dict=st.session_state["k_dict"])
split_plan = compute_time_split_plan(len(prep))
summary_split = split_plan.summary_dict(prep.index)

st.subheader("1. Thiết kế kiểm định Walk-forward theo thời gian (Ngày phát hành 14)")
st.table(pd.DataFrame([{"Hạng mục": k, "Chi tiết": v} for k, v in summary_split.items()]))

c_run1, c_run2 = st.columns(2)
if c_run1.button("▶️ Chạy kiểm định Walk-forward (Validation + Final Test)", type="primary", use_container_width=True):
    with st.spinner("Đang chạy Expanding Window Walk-forward..."):
        detail_df, stage_metrics = run_walk_forward(
            prep,
            st.session_state["hybrid_config"],
            split_plan,
            stage="all",
            snapshots=st.session_state.get("snapshots_df"),
        )
        st.session_state["eval_detail_df"] = detail_df
        st.session_state["eval_stage_metrics"] = stage_metrics

if c_run2.button("💾 Huấn luyện & Lưu mô hình cuối (để dự báo tháng tiếp theo)", use_container_width=True):
    with st.spinner("Đang huấn luyện mô hình Hybrid trên toàn bộ dữ liệu đã chốt và lưu bền vững..."):
        from src.feature_engineering import add_safe_lag_features

        train_full = add_safe_lag_features(prep, prep, snapshots=st.session_state.get("snapshots_df"))
        model = HybridLRXGBModel(st.session_state["hybrid_config"]).fit(train_full)
        meta = save_trained_bundle(
            model=model,
            config=st.session_state["hybrid_config"],
            best_params=st.session_state.get("best_params") or st.session_state["hybrid_config"].xgb_params,
            dataset_version=(st.session_state.get("dataset_meta") or {}).get("version_tag", "local"),
            metrics_summary=st.session_state.get("eval_stage_metrics") or {},
            last_closed_period=str(prep.index[-1]),
            store=store,
        )
        st.session_state["trained_model"] = model
        st.session_state["run_metadata"] = meta
        st.success("Đã lưu thành công `model.joblib`, `best_params.json`, `config.json`, `run_metadata.json` vào kho lưu trữ bền vững!")

detail_df = st.session_state.get("eval_detail_df")
stage_metrics = st.session_state.get("eval_stage_metrics") or {}

if detail_df is not None and not detail_df.empty:
    st.subheader("2. Tổng hợp 7 chỉ số đánh giá bắt buộc")
    metrics_rows = [{"Giai đoạn": st_name, **vals} for st_name, vals in stage_metrics.items()]
    metrics_table = pd.DataFrame(metrics_rows)
    st.dataframe(prettify_df(metrics_table), use_container_width=True, hide_index=True)

    with st.expander("Công thức & ý nghĩa 7 chỉ số đánh giá"):
        st.dataframe(pd.DataFrame(METRIC_DEFINITIONS), use_container_width=True, hide_index=True)

    st.subheader("2b. Đánh giá phụ tải đỉnh (Peak Load Evaluation – Li et al., 2025)")
    peak_rows = []
    for st_name in ["Validation", "Final Test"]:
        sub_pk = detail_df[detail_df["Giai đoạn"] == st_name]
        if not sub_pk.empty:
            peak_rows.append({"Giai đoạn": st_name, **compute_peak_metrics(sub_pk)})
    non_buf_pk = detail_df[detail_df["Giai đoạn"] != "Tháng đệm"]
    if not non_buf_pk.empty and len(peak_rows) >= 2:
        peak_rows.append({"Giai đoạn": "Tổng (Val + Test)", **compute_peak_metrics(non_buf_pk)})
    if peak_rows:
        st.dataframe(prettify_df(pd.DataFrame(peak_rows)), use_container_width=True, hide_index=True)
    with st.expander("Ý nghĩa các chỉ số đánh giá phụ tải đỉnh (PMAPE, PTE theo tháng)"):
        st.dataframe(pd.DataFrame(PEAK_METRIC_DEFINITIONS), use_container_width=True, hide_index=True)

    st.subheader("3. Bảng kết quả chi tiết từng tháng")
    st.dataframe(prettify_df(detail_df), use_container_width=True, height=340, hide_index=True)

    st.subheader("4. Hệ thống 9 biểu đồ đánh giá dự báo & Giám sát mô hình")
    st.plotly_chart(plot_actual_vs_predicted(detail_df), use_container_width=True)
    g1, g2 = st.columns(2)
    with g1:
        st.plotly_chart(plot_forecast_error(detail_df), use_container_width=True)
        st.plotly_chart(plot_residual_distribution(detail_df), use_container_width=True)
        st.plotly_chart(plot_rolling_wape(detail_df, window=3), use_container_width=True)
    with g2:
        st.plotly_chart(plot_residual_over_time(detail_df), use_container_width=True)
        st.plotly_chart(plot_actual_vs_predicted_scatter(detail_df), use_container_width=True)
        st.plotly_chart(plot_monthly_error_distribution(detail_df), use_container_width=True)

    st.plotly_chart(plot_forecast_error_heatmap(detail_df), use_container_width=True)

    ci_fig = plot_conformal_forecast_interval(detail_df)
    if ci_fig is not None:
        st.plotly_chart(ci_fig, use_container_width=True)
    else:
        st.info("Khoảng dự báo hiệu chỉnh Conformal chỉ hiển thị khi có ít nhất 12 kỳ kiểm định ngoài mẫu.")

    if len(detail_df) >= 12:
        st.subheader("5. Giám sát phần dư & Drift (Residual ACF)")
        st.plotly_chart(plot_acf_pacf(detail_df["Sai số (%)"], kind="acf", nlags=10), use_container_width=True)

    st.subheader("6. Ablation Study & Mô hình đối chứng (NaiveSeasonal, Pure LR, Random Forest)")
    ab_stage = st.radio("Tập đánh giá Ablation", ["Final Test", "Validation"], horizontal=True)
    if st.button("🧪 Chạy Ablation Study"):
        with st.spinner("Đang chạy Ablation Study và 3 mô hình đối chứng (NaiveSeasonal, Pure LR, Random Forest)..."):
            ab_df = run_ablation_study(
                prep,
                st.session_state["hybrid_config"],
                split_plan,
                stage="test" if ab_stage == "Final Test" else "validation",
                snapshots=st.session_state.get("snapshots_df"),
            )
            st.session_state["ablation_df"] = ab_df

    ab_df = st.session_state.get("ablation_df")
    if ab_df is not None and not ab_df.empty:
        st.dataframe(ab_df, use_container_width=True, hide_index=True)
        st.plotly_chart(plot_ablation_wape(ab_df), use_container_width=True)

    st.subheader("7. Xuất báo cáo đầy đủ (Excel 11 Sheet & Word cho AI phân tích sâu)")
    shap_df = None
    exp_r = None
    try:
        from src.feature_engineering import add_safe_lag_features

        tf = add_safe_lag_features(prep, prep, snapshots=st.session_state.get("snapshots_df"))
        m_for_shap = st.session_state.get("trained_model")
        if m_for_shap is None:
            m_for_shap = HybridLRXGBModel(st.session_state["hybrid_config"]).fit(tf)
        exp_r = compute_explainability(m_for_shap, tf)
        shap_df = exp_r.shap_mean_abs_df
    except Exception:
        shap_df = None

    excel_bytes = export_full_excel_report(
        raw_data=st.session_state.get("raw_df"),
        cleaned_data=df,
        feature_data=prep.reset_index(drop=True),
        actual_predicted=detail_df[["Kỳ dự báo", "Giai đoạn", "Thực tế (kWh)", "Dự báo (kWh)"]],
        monthly_errors=detail_df,
        metrics_df=metrics_table,
        walk_forward=detail_df,
        optuna_trials=st.session_state.get("optuna_trials_df"),
        best_params=st.session_state.get("best_params") or st.session_state["hybrid_config"].xgb_params,
        ablation_results=ab_df,
        shap_results=shap_df,
    )
    word_bytes = export_full_word_report(
        cleaned_data=df,
        dataset_meta=st.session_state.get("dataset_meta"),
        hybrid_config=st.session_state["hybrid_config"].to_dict(),
        k_dict=st.session_state.get("k_dict"),
        metrics_df=metrics_table,
        walk_forward=detail_df,
        optuna_trials=st.session_state.get("optuna_trials_df"),
        best_params=st.session_state.get("best_params") or st.session_state["hybrid_config"].xgb_params,
        ablation_results=ab_df,
        shap_results=shap_df,
        shap_values=exp_r.shap_values if (exp_r and exp_r.shap_available) else None,
        shap_x_eval=exp_r.x_eval if (exp_r and exp_r.shap_available) else None,
        forecast_table=st.session_state.get("latest_forecast_table"),
        orange_comparison=st.session_state.get("orange_comparison_df"),
    )
    dl1, dl2 = st.columns(2)
    dl1.download_button(
        "📥 Tải báo cáo Excel đầy đủ 11 Sheet (.xlsx)",
        data=excel_bytes,
        file_name="Bao_cao_DPTP_TayNinh_Hybrid_Optuna.xlsx",
        mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
        type="primary",
        use_container_width=True,
    )
    dl2.download_button(
        "📝 Tải báo cáo Word tổng hợp cho AI phân tích sâu (.docx)",
        data=word_bytes,
        file_name="Bao_cao_Phan_tich_DPTP_TayNinh_AI.docx",
        mime="application/vnd.openxmlformats-officedocument.wordprocessingml.document",
        use_container_width=True,
    )
