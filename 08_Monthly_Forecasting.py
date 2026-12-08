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

from src.backtesting import prepare_indexed_history
from src.config import COL_ENERGY, COL_EQ_DAYS, COL_HUMID, COL_MONTH, COL_RAIN, COL_TEMP, COL_YEAR, HybridConfig
from src.data_loader import clean_electricity_df, read_excel_sheet
from src.equivalent_days import build_month_calendar, summarize_month_calendar
from src.exporter import export_single_table_excel
from src.feature_engineering import (
    add_calendar_and_season_features,
    add_safe_lag_features,
    issue_date_for,
    resolve_weather_for_target,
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
cutoff_period = target_period - 2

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
weather_note = "Trung bình cùng tháng lịch sử (≤ t−2)"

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
    target_feat = add_calendar_and_season_features(target_df, k_dict=st.session_state["k_dict"])
    target_feat.index = pd.PeriodIndex([target_period], freq="M")
    target_feat = add_safe_lag_features(target_feat, hist_cutoff, snapshots=st.session_state.get("snapshots_df"))

    model = None
    model_source = ""
    if use_saved_model:
        model, _, _, _ = load_trained_bundle(store=store)
        if model is not None:
            model_source = "Mô hình đã lưu trong kho lưu trữ bền vững (model.joblib)"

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
    fig.update_layout(template="plotly_white", height=380, title="Đối chiếu 12 tháng chốt gần nhất và điểm dự báo", yaxis_title="Triệu kWh")
    st.plotly_chart(fig, use_container_width=True)

    result_table = pd.DataFrame(
        [
            {
                "Kỳ dự báo": str(target_period),
                "Ngày phát hành": issue_dt.date().isoformat(),
                "Tháng chốt cuối (t-2)": str(cutoff_period),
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
    st.download_button(
        f"📥 Xuất kết quả dự báo tháng {target_period.strftime('%m_%Y')} (.xlsx)",
        data=export_single_table_excel(result_table, sheet_name="Du_bao_thang_toi"),
        file_name=f"Du_bao_DPTP_TayNinh_{target_period.strftime('%Y_%m')}.xlsx",
        mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
        type="primary",
    )
