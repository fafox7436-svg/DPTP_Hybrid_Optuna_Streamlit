"""Trang 8 – Dự báo 1 tháng tiếp theo (Quy trình phát hành ngày 14 nghiêm ngặt)."""
from __future__ import annotations

import sys
from pathlib import Path

_ROOT = str(Path(__file__).resolve().parent.parent)
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)


import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from src.backtesting import prepare_indexed_history, run_t1_revision_comparison
from src.config import COL_ENERGY, COL_EQ_DAYS, COL_HUMID, COL_MONTH, COL_RAIN, COL_TEMP, COL_YEAR, HybridConfig
from src.data_loader import clean_electricity_df, read_excel_sheet
from src.equivalent_days import build_month_calendar, summarize_month_calendar
from src.exporter import export_full_excel_report, export_full_word_report, export_single_table_excel
from src.feature_engineering import (
    add_calendar_and_season_features,
    add_safe_lag_features,
    issue_date_for,
    resolve_weather_for_target,
    simulate_weather_scenarios,
)
from src.hybrid_model import HybridLRXGBModel
from src.model_manager import load_trained_bundle
from src.ui_helpers import fmt_kwh, fmt_mkwh, init_page

store = init_page("08. Dự báo tháng tiếp theo", icon="🔮")
st.title("🔮 Trang 8 – Dự báo 1 tháng tiếp theo (Quy trình ngày 14)")
st.caption("Phiên bản này chỉ tập trung dự báo duy nhất 1 tháng tiếp theo theo đúng mốc phát hành ngày 14.")

df = st.session_state.get("cleaned_df")
if df is None or df.empty:
    st.warning("Chưa có dữ liệu lịch sử chốt. Vui lòng nạp tại trang **02 – Quản lý dữ liệu Excel**.")
    st.stop()

prep = prepare_indexed_history(df, k_dict=st.session_state["k_dict"])
last_period = prep.index[-1]
default_target = last_period + 1

st.subheader("Bước 1 & 2: Upload Excel kỳ dự báo (tùy chọn) & Chọn kỳ dự báo")
fcst_up = st.file_uploader("Upload file Excel kỳ cập nhật (ví dụ: ban so lieu du bao.xlsx)", type=["xlsx", "xls"])
fcst_file_df = None
if fcst_up is not None:
    raw_f, sheet_f = read_excel_sheet(fcst_up.getvalue())
    fcst_file_df = clean_electricity_df(raw_f)
    st.success(f"Đã đọc sheet `{sheet_f}` ({len(fcst_file_df)} dòng).")

c1, c2 = st.columns(2)
target_year = int(c1.number_input("Năm dự báo", 2023, 2035, int(default_target.year)))
target_month = int(c2.number_input("Tháng dự báo", 1, 12, int(default_target.month)))
target_period = pd.Period(year=target_year, month=target_month, freq="M")
issue_dt = issue_date_for(target_period)

# Nếu người dùng upload file kỳ cập nhật có sẵn số liệu thực tế chốt của tháng t-1 chưa có trong prep, tự động bổ sung vào bản sao tạm để rà soát
t_minus_1 = target_period - 1
if fcst_file_df is not None and t_minus_1 not in prep.index and COL_ENERGY in fcst_file_df.columns:
    m_t1 = fcst_file_df[
        (fcst_file_df[COL_YEAR] == t_minus_1.year)
        & (fcst_file_df[COL_MONTH] == t_minus_1.month)
        & fcst_file_df[COL_ENERGY].notna()
        & (pd.to_numeric(fcst_file_df[COL_ENERGY], errors="coerce") > 0)
    ]
    if not m_t1.empty:
        merged_tmp = pd.concat([df, m_t1.iloc[[0]]], ignore_index=True).drop_duplicates(subset=[COL_YEAR, COL_MONTH], keep="last")
        prep = prepare_indexed_history(merged_tmp, k_dict=st.session_state["k_dict"])
        st.info(f"Đã phát hiện số liệu thực tế chốt của tháng **{t_minus_1.strftime('%m/%Y')}** trong file upload và bổ sung tạm để hỗ trợ chế độ cập nhật t−1.")

has_t1_closed = t_minus_1 in prep.index
forecast_mode = st.radio(
    "Chế độ phát hành & chốt dữ liệu",
    [
        "Chế độ chuẩn – Phát hành ngày 14 (chốt đến t−2)",
        "Chế độ cập nhật đầu tháng – Đã chốt tháng t−1 (rà soát điều hành)",
    ],
    index=0,
    horizontal=False,
    help="Chế độ chuẩn (t−2) tuân thủ nghiêm ngặt mốc phát hành ngày 14 trong đồ án. Chế độ cập nhật (t−1) dùng để rà soát lại dự báo khi sang đầu tháng và đã có số liệu chốt đầy đủ của tháng liền trước.",
)
is_t1_mode = forecast_mode.startswith("Chế độ cập nhật")

if is_t1_mode and not has_t1_closed:
    st.warning(
        f"Chưa có số liệu chốt của tháng **{t_minus_1.strftime('%m/%Y')}** trong dữ liệu. "
        f"Vui lòng bổ sung tháng `{t_minus_1.strftime('%m/%Y')}` tại Trang 02 (hoặc upload file ở trên), hệ thống tạm thời sử dụng chế độ chuẩn ngày 14 (chốt đến `{(target_period - 2).strftime('%m/%Y')}`)."
    )
    is_t1_mode = False

cutoff_period = t_minus_1 if is_t1_mode else (target_period - 2)

if is_t1_mode:
    st.warning(
        f"**Chế độ cập nhật điều hành (đã chốt t−1):** Dự báo tháng **{target_period.strftime('%m/%Y')}** | "
        f"**Mốc số chốt sử dụng (t−1):** `{cutoff_period.strftime('%m/%Y')}` | "
        f"*(Lưu ý: Dùng để rà soát và đối chiếu với bản phát hành ngày 14, không gộp vào bảng kiểm định Walk-forward mốc ngày 14)*"
    )
else:
    st.info(
        f"**Kỳ dự báo:** Tháng **{target_period.strftime('%m/%Y')}** | "
        f"**Ngày phát hành giả định:** `{issue_dt.strftime('%d/%m/%Y')}` | "
        f"**Số chốt mới nhất được phép dùng (t−2):** `{cutoff_period.strftime('%m/%Y')}`"
    )

st.subheader("Bước 3, 4 & 5: Xác nhận dữ liệu có sẵn tại ngày 14 & Ngày tương đương")
# Lấy gợi ý thời tiết từ file dự báo (nếu có) hoặc trung bình cùng tháng lịch sử
hist_cutoff = prep.loc[prep.index <= cutoff_period].copy()
if len(hist_cutoff) < 12:
    st.error(f"Cần tối thiểu 12 tháng số chốt đến {cutoff_period} để dự báo tháng {target_period}.")
    st.stop()

same_m = hist_cutoff[hist_cutoff[COL_MONTH] == target_month]
def_temp = float(same_m[COL_TEMP].mean()) if (COL_TEMP in hist_cutoff.columns and not same_m.empty) else 27.0
def_humid = float(same_m[COL_HUMID].mean()) if (COL_HUMID in hist_cutoff.columns and not same_m.empty) else 80.0
def_rain = float(same_m[COL_RAIN].mean()) if (COL_RAIN in hist_cutoff.columns and not same_m.empty) else 0.2
weather_note = f"Trung bình cùng tháng lịch sử (≤ {cutoff_period.strftime('%m/%Y')})"

if fcst_file_df is not None:
    match = fcst_file_df[(fcst_file_df[COL_YEAR] == target_year) & (fcst_file_df[COL_MONTH] == target_month)]
    if not match.empty:
        if COL_TEMP in match.columns and pd.notna(match[COL_TEMP].iloc[0]):
            def_temp = float(match[COL_TEMP].iloc[0])
        if COL_HUMID in match.columns and pd.notna(match[COL_HUMID].iloc[0]):
            def_humid = float(match[COL_HUMID].iloc[0])
        if COL_RAIN in match.columns and pd.notna(match[COL_RAIN].iloc[0]):
            def_rain = float(match[COL_RAIN].iloc[0])
        weather_note = "Từ file Excel kỳ dự báo đã upload (xác nhận có tại ngày 14)"

wc1, wc2, wc3, wc4 = st.columns(4)
in_temp = wc1.number_input("Nhiệt độ dự báo (°C)", -10.0, 50.0, def_temp, format="%.2f")
in_humid = wc2.number_input("Độ ẩm dự báo (%)", 0.0, 100.0, def_humid, format="%.2f")
in_rain = wc3.number_input("Lượng mưa dự báo", 0.0, 50.0, def_rain, format="%.3f")
in_outage = int(wc4.number_input("Số ngày cắt điện kế hoạch", 0, 31, 0))

cal_target = build_month_calendar(target_year, target_month, outage_count=in_outage, k_dict=st.session_state["k_dict"])
summ_target = summarize_month_calendar(cal_target)
st.markdown(
    f"- **Nguồn thời tiết:** {weather_note}\n"
    f"- **Ngày tương đương $D_t$ tính được:** **{summ_target['Ngay_Tuong_Duong']:.3f} ngày** "
    f"(Lịch: {summ_target['So_Ngay_Lich']} ngày; Làm việc: {summ_target['So_Ngay_Lam_Viec']}; "
    f"Lễ: {summ_target['So_Ngay_Le_Nho']}; Tết: {summ_target['So_Ngay_Tet_Am']}; Cắt điện: {summ_target['So_Ngay_Cat_Dien']})"
)

confirm_14 = st.checkbox(
    f"Tôi xác nhận các thông tin đầu vào trên là thông tin hợp lệ có sẵn tại thời điểm phát hành {issue_dt.strftime('%d/%m/%Y')}.",
    value=True,
)

use_saved_model = st.checkbox("Nạp mô hình Hybrid đã huấn luyện sẵn từ kho lưu trữ (không huấn luyện lại)", value=True)

if st.button("🚀 Chạy dự báo 1 tháng tiếp theo", type="primary", disabled=not confirm_14):
    # Tạo dòng đặc trưng cho tháng đích
    target_df = pd.DataFrame(
        [
            {
                COL_YEAR: target_year,
                COL_MONTH: target_month,
                COL_TEMP: in_temp,
                COL_HUMID: in_humid,
                COL_RAIN: in_rain,
                "Số ngày cắt điện": in_outage,
            }
        ]
    )
    t1_rev = None
    if is_t1_mode:
        t1_rev = run_t1_revision_comparison(
            prepared_history=prep,
            target_period=target_period,
            target_raw_df=target_df,
            config=st.session_state["hybrid_config"],
            snapshots=st.session_state.get("snapshots_df"),
            k_dict=st.session_state["k_dict"],
        )
        model = t1_rev["model_t1"]
        target_feat = t1_rev["feat_t1"]
        detail = t1_rev["detail_t1"]
        model_source = f"Cập nhật đầu tháng – Huấn luyện trực tiếp đến {cutoff_period} ({t1_rev['train_t1_months']} tháng)"
    else:
        target_feat = add_calendar_and_season_features(target_df, k_dict=st.session_state["k_dict"])
        target_feat.index = pd.PeriodIndex([target_period], freq="M")
        target_feat = add_safe_lag_features(target_feat, hist_cutoff, snapshots=st.session_state.get("snapshots_df"))

        model = None
        model_source = ""
        if use_saved_model:
            saved_m, _, _, saved_meta = load_trained_bundle(store=store)
            if saved_m is not None:
                saved_last = str((saved_meta or {}).get("last_closed_period", "")).strip()
                if saved_last and pd.Period(saved_last, freq="M") > cutoff_period:
                    st.warning(
                        f"Chống rò rỉ ngày 14: Mô hình đã lưu (`model.joblib`) được huấn luyện đến tháng `{saved_last}` "
                        f"(mới hơn mốc chốt hợp lệ `{cutoff_period}`). Hệ thống tự động huấn luyện lại đúng đến `{cutoff_period}`."
                    )
                else:
                    model = saved_m
                    model_source = f"Mô hình đã lưu bền vững (model.joblib, chốt đến {saved_last or cutoff_period})"

        if model is None:
            train_feat = add_safe_lag_features(hist_cutoff, hist_cutoff, snapshots=st.session_state.get("snapshots_df"))
            model = HybridLRXGBModel(st.session_state["hybrid_config"]).fit(train_feat)
            model_source = f"Huấn luyện trực tiếp từ số chốt đến {cutoff_period} ({len(train_feat)} tháng)"

        detail = model.predict_detailed(target_feat)

    y_hat = float(detail.y_pred[0])
    d_val = float(detail.scale_days[0])
    trend_val = float(detail.trend_pred[0])
    resid_val = float(detail.residual_pred[0])

    st.subheader("Kết quả dự báo hoàn nguyên (kWh)")
    rc1, rc2, rc3, rc4 = st.columns(4)
    rc1.metric(f"Dự báo tháng {target_period.strftime('%m/%Y')}", fmt_mkwh(y_hat))
    rc2.metric("Đơn vị gốc (kWh)", fmt_kwh(y_hat))
    rc3.metric("Suất bình quân / ngày TĐ", fmt_mkwh(y_hat / d_val))
    rc4.metric("Ngày tương đương D_t", f"{d_val:.3f} ngày")

    st.caption(f"Nguồn mô hình: {model_source} | Xu hướng z_trend = {trend_val:.5f} | Phần dư XGBoost ê_t = {resid_val:+.5f}")

    if t1_rev is not None:
        st.subheader(f"Đối chiếu bản ngày 14 (chốt {target_period - 2}) vs. bản cập nhật (đã chốt {target_period - 1})")
        dc1, dc2, dc3 = st.columns(3)
        dc1.metric(f"Bản chuẩn ngày 14 (đến {target_period - 2})", fmt_mkwh(t1_rev["y_t2_kwh"]))
        dc2.metric(
            f"Bản cập nhật (đến {target_period - 1})",
            fmt_mkwh(t1_rev["y_t1_kwh"]),
            delta=f"{t1_rev['diff_kwh'] / 1e6:+.2f} tr.kWh ({t1_rev['diff_pct']:+.2f}%)",
        )
        if t1_rev["t1_check"] is not None:
            chk = t1_rev["t1_check"]
            dc3.metric(
                f"Kiểm chứng tháng {chk['period']} vừa chốt",
                fmt_mkwh(chk["actual_kwh"]),
                delta=f"Sai số dự báo ngày 14: {chk['error_pct']:+.2f}%",
                delta_color="inverse",
            )
        st.dataframe(t1_rev["comparison_df"], use_container_width=True, hide_index=True)

    # Biểu đồ 12 tháng gần nhất + điểm dự báo
    recent = hist_cutoff.tail(12)
    fig = go.Figure()
    fig.add_scatter(
        x=[str(p) for p in recent.index],
        y=recent[COL_ENERGY] / 1e6,
        mode="lines+markers",
        name="Thực tế chốt (triệu kWh)",
        line=dict(color="#1B365D", width=2.5),
    )
    fig.add_scatter(
        x=[str(target_period)],
        y=[y_hat / 1e6],
        mode="markers+text",
        name=f"Dự báo {target_period.strftime('%m/%Y')}",
        text=[f"{y_hat / 1e6:,.2f}"],
        textposition="top center",
        marker=dict(color="#008080", size=14, symbol="diamond"),
    )
    if t1_rev is not None:
        fig.add_scatter(
            x=[str(target_period)],
            y=[t1_rev["y_t2_kwh"] / 1e6],
            mode="markers",
            name=f"Bản ngày 14 (chốt {target_period - 2})",
            marker=dict(color="#E67E22", size=11, symbol="circle-open", line=dict(width=2.5)),
        )
    fig.update_layout(template="plotly_white", height=380, title="Đối chiếu 12 tháng chốt gần nhất và điểm dự báo", yaxis_title="Triệu kWh")
    st.plotly_chart(fig, use_container_width=True)

    result_table = pd.DataFrame(
        [
            {
                "Kỳ dự báo": str(target_period),
                "Ngày phát hành": issue_dt.date().isoformat(),
                "Chế độ dự báo": "Cập nhật đầu tháng (t-1)" if is_t1_mode else "Chuẩn ngày 14 (t-2)",
                "Tháng chốt cuối": str(cutoff_period),
                "Ngày tương đương D_t": round(d_val, 4),
                "Nhiệt độ (°C)": in_temp,
                "Độ ẩm (%)": in_humid,
                "Lượng mưa": in_rain,
                "Xu hướng z_trend": round(trend_val, 6),
                "Phần dư XGBoost": round(resid_val, 6),
                "Dự báo điện thương phẩm (kWh)": round(y_hat, 0),
                "Dự báo (triệu kWh)": round(y_hat / 1e6, 3),
                "Nguồn mô hình": model_source,
            }
        ]
    )
    st.session_state["latest_forecast_table"] = result_table
    st.dataframe(result_table, use_container_width=True, hide_index=True)

    # Phân tích độ nhạy & kịch bản bất định thời tiết (theo Li et al., 2025 – Mục 3.1.2)
    st.subheader("Phân tích độ nhạy & Kịch bản bất định thời tiết (Gaussian Scenarios)")
    scenarios_df, mc_summary = simulate_weather_scenarios(
        model=model,
        base_target_feat=target_feat,
        hist_cutoff=hist_cutoff,
        target_month=target_month,
        n_sim=100,
        seed=42,
    )
    st.caption(
        f"Mô phỏng 100 kịch bản nhiễu Gaussian quanh thời tiết dự báo "
        f"(σ_Nhiệt độ = ±{mc_summary['sigma_temp']:.2f} °C, σ_Độ ẩm = ±{mc_summary['sigma_humid']:.2f}% từ lịch sử tháng {target_month:02d})."
    )
    sc1, sc2, sc3 = st.columns(3)
    sc1.metric("Kịch bản thận trọng (P10)", fmt_mkwh(mc_summary["p10_kwh"]))
    sc2.metric("Trung vị mô phỏng (P50)", fmt_mkwh(mc_summary["p50_kwh"]))
    sc3.metric("Kịch bản cao điểm (P90)", fmt_mkwh(mc_summary["p90_kwh"]))
    st.dataframe(scenarios_df, use_container_width=True, hide_index=True)

    fig_sc = go.Figure(
        go.Bar(
            x=scenarios_df["Kịch bản thời tiết"],
            y=scenarios_df["Dự báo (triệu kWh)"],
            text=[f"{v:,.2f} tr.kWh ({d:+.2f}%)" for v, d in zip(scenarios_df["Dự báo (triệu kWh)"], scenarios_df["Chênh lệch vs Cơ sở (%)"])],
            textposition="outside",
            marker_color=["#2E86AB", "#1B365D", "#E67E22", "#C0392B"],
        )
    )
    fig_sc.update_layout(
        template="plotly_white",
        height=340,
        title="Biên độ sản lượng dự báo theo kịch bản biến động thời tiết",
        yaxis_title="Triệu kWh",
    )
    st.plotly_chart(fig_sc, use_container_width=True)
    st.download_button(
        f"📥 Xuất kết quả dự báo tháng {target_period.strftime('%m_%Y')} (.xlsx)",
        data=export_single_table_excel(result_table, sheet_name="Du_bao_thang_toi"),
        file_name=f"Du_bao_DPTP_TayNinh_{target_period.strftime('%Y_%m')}.xlsx",
        mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
        type="primary",
    )


st.divider()
st.subheader("📤 Xuất báo cáo tổng hợp cuối cùng (sau khi chạy đầy đủ toàn bộ quy trình)")
st.caption("Gom trọn toàn bộ kết quả: Dữ liệu, Cấu hình & Hệ số k, Optuna, Kiểm định, Ablation Study, SHAP, 6 biểu đồ PNG và Kết quả dự báo tháng tới vừa chạy.")

if st.session_state.get("latest_forecast_table") is not None:
    from src.backtesting import compute_time_split_plan, run_walk_forward
    from src.explainability import compute_explainability

    eval_detail = st.session_state.get("eval_detail_df")
    eval_metrics = st.session_state.get("eval_stage_metrics")
    if eval_detail is None and len(prep) >= 24:
        split_plan = compute_time_split_plan(len(prep))
        eval_detail, eval_metrics = run_walk_forward(
            prep,
            st.session_state["hybrid_config"],
            split_plan,
            stage="all",
            snapshots=st.session_state.get("snapshots_df"),
        )
        st.session_state["eval_detail_df"] = eval_detail
        st.session_state["eval_stage_metrics"] = eval_metrics

    metrics_tbl = (
        pd.DataFrame([{"Giai đoạn": k, **v} for k, v in (eval_metrics or {}).items()])
        if eval_metrics
        else None
    )
    exp_r = None
    shap_df = None
    try:
        tf_all = add_safe_lag_features(prep, prep, snapshots=st.session_state.get("snapshots_df"))
        m_shap = st.session_state.get("trained_model") or HybridLRXGBModel(st.session_state["hybrid_config"]).fit(tf_all)
        exp_r = compute_explainability(m_shap, tf_all)
        shap_df = exp_r.shap_mean_abs_df
    except Exception:
        pass

    full_xlsx = export_full_excel_report(
        raw_data=st.session_state.get("raw_df"),
        cleaned_data=df,
        feature_data=prep.reset_index(drop=True),
        actual_predicted=eval_detail[["Kỳ dự báo", "Giai đoạn", "Thực tế (kWh)", "Dự báo (kWh)"]] if eval_detail is not None else None,
        monthly_errors=eval_detail,
        metrics_df=metrics_tbl,
        walk_forward=eval_detail,
        optuna_trials=st.session_state.get("optuna_trials_df"),
        best_params=st.session_state.get("best_params") or st.session_state["hybrid_config"].xgb_params,
        ablation_results=st.session_state.get("ablation_df"),
        shap_results=shap_df,
    )
    full_docx = export_full_word_report(
        cleaned_data=df,
        dataset_meta=st.session_state.get("dataset_meta"),
        hybrid_config=st.session_state["hybrid_config"].to_dict(),
        k_dict=st.session_state.get("k_dict"),
        metrics_df=metrics_tbl,
        walk_forward=eval_detail,
        optuna_trials=st.session_state.get("optuna_trials_df"),
        best_params=st.session_state.get("best_params") or st.session_state["hybrid_config"].xgb_params,
        ablation_results=st.session_state.get("ablation_df"),
        shap_results=shap_df,
        shap_values=exp_r.shap_values if (exp_r and exp_r.shap_available) else None,
        shap_x_eval=exp_r.x_eval if (exp_r and exp_r.shap_available) else None,
        forecast_table=st.session_state.get("latest_forecast_table"),
        orange_comparison=st.session_state.get("orange_comparison_df"),
    )
    ex1, ex2 = st.columns(2)
    ex1.download_button(
        "📥 Tải trọn bộ Excel 11 Sheet (.xlsx)",
        data=full_xlsx,
        file_name="Bao_cao_Tong_hop_DPTP_TayNinh.xlsx",
        mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
        use_container_width=True,
    )
    ex2.download_button(
        "📝 Tải trọn bộ Word (Đủ 9 mục + 6 biểu đồ + Dự báo tháng tới) (.docx)",
        data=full_docx,
        file_name="Bao_cao_Tong_hop_DPTP_TayNinh_AI.docx",
        mime="application/vnd.openxmlformats-officedocument.wordprocessingml.document",
        type="primary",
        use_container_width=True,
    )
else:
    st.info("Hãy bấm nút **Chạy dự báo 1 tháng tiếp theo** ở phía trên để kích hoạt nút tải báo cáo tổng hợp đầy đủ cả 9 mục.")
