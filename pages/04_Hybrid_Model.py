"""Trang 4 – Cấu hình Hybrid LR-XGBoost & Quản lý Hệ số Ngày tương đương."""
from __future__ import annotations

import sys
from pathlib import Path

_ROOT = str(Path(__file__).resolve().parent.parent)
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)


import json

import pandas as pd
import plotly.express as px
import streamlit as st

from src.config import DEFAULT_K, DEFAULT_XGB_PARAMS, FEATURE_GROUP_LABELS, HybridConfig
from src.equivalent_days import build_month_calendar, sensitivity_analysis_k, summarize_month_calendar
from src.ui_helpers import init_page, prettify_df

store = init_page("04. Cấu hình Hybrid & Ngày TĐ", icon="🎛️")
st.title("🎛️ Trang 4 – Cấu hình mô hình Hybrid & Ngày tương đương")

tab_hybrid, tab_eq = st.tabs(["1. Cấu hình Hybrid LR–XGBoost", "2. Hệ số Ngày tương đương & Độ nhạy"])

with tab_hybrid:
    st.markdown(
        """
### Sơ đồ cấu trúc Hybrid Linear Regression – XGBoost (7 bước chống rò rỉ)
```
Y_t (kWh) ─► [1] r_t = Y_t / D_t ─► [2] z_t = ln(1 + r_t)
                                             │
                 ┌───────────────────────────┴───────────────────────────┐
                 ▼ (Chỉ fit trên tập Train ≤ t-2)                        ▼
     [3] Linear Regression: T_t = β0 + β1·t                 [4] Phần dư: e_t = z_t − T_t
                 │                                                       │
                 │                                          [5] XGBoost(X_t, θ) ─► ê_t
                 ▼                                                       │
     [6] Kết hợp: ẑ_t = T̂_t + ê_t ◄──────────────────────────────────────┘
                 │
                 ▼
     [7] Hoàn nguyên: Ŷ_t = max(0, D_t × [exp(ẑ_t) − 1])  (kWh)
```
"""
    )

    cfg: HybridConfig = st.session_state["hybrid_config"]
    best_params = st.session_state.get("best_params") or {}

    c1, c2, c3 = st.columns(3)
    use_eq = c1.checkbox("Chuẩn hóa theo Ngày tương đương (D_t)", value=cfg.use_equivalent_days)
    use_log = c2.checkbox("Biến đổi Logarithm z_t = ln(1 + r_t)", value=cfg.use_log_transform)
    use_trend = c3.checkbox("Tách xu hướng Linear Regression", value=cfg.use_linear_trend)
    fit_int = st.checkbox("Linear Regression có hệ số chặn (fit_intercept)", value=cfg.fit_intercept, disabled=not use_trend)

    st.subheader("Chế độ thời tiết khi kiểm định (Chống rò rỉ ngày 14)")
    w_mode_label = st.radio(
        "Nguồn thời tiết khi chưa có bản lưu ngày 14",
        [
            "Chống rò rỉ nghiêm ngặt (mặc định): dùng trung bình cùng tháng lịch sử ≤ t-2",
            "Giả lập đối chiếu (có cảnh báo): dùng thời tiết có sẵn trong file Excel",
        ],
        index=0 if cfg.weather_mode == "strict_historical_avg" else 1,
    )
    weather_mode = "strict_historical_avg" if "nghiêm ngặt" in w_mode_label else "simulated_file_weather"
    if weather_mode == "simulated_file_weather":
        st.warning("Chế độ giả lập dùng thời tiết thực đo trong file không phản ánh điều kiện vận hành thực tế tại ngày 14.")

    st.subheader("Lựa chọn nhóm đặc trưng đầu vào XGBoost")
    new_groups = {}
    g_cols = st.columns(2)
    for idx, (g_key, g_label) in enumerate(FEATURE_GROUP_LABELS.items()):
        new_groups[g_key] = g_cols[idx % 2].checkbox(g_label, value=cfg.feature_groups.get(g_key, False), key=f"fg_{g_key}")

    inc_rain = st.checkbox("Đưa thêm biến 'Lượng mưa' vào nhóm Thời tiết", value=cfg.include_rain, disabled=not new_groups["weather"])
    inc_sincos = st.checkbox("Dùng biến mùa vụ tuần hoàn Sin/Cos tháng", value=cfg.include_sin_cos, disabled=not new_groups["time"])

    st.subheader("Siêu tham số XGBoost")
    param_source = st.radio(
        "Nguồn siêu tham số",
        ["Dùng Best Parameters từ Optuna (nếu có)" if best_params else "Dùng tham số mặc định (chưa có Optuna)", "Tùy chỉnh thủ công"],
        horizontal=True,
    )
    base_p = {**DEFAULT_XGB_PARAMS, **(best_params if best_params else cfg.xgb_params)}
    if param_source == "Tùy chỉnh thủ công":
        pc1, pc2, pc3, pc4 = st.columns(4)
        base_p["n_estimators"] = int(pc1.number_input("n_estimators", 20, 500, int(base_p["n_estimators"])))
        base_p["max_depth"] = int(pc2.number_input("max_depth", 1, 6, int(base_p["max_depth"])))
        base_p["learning_rate"] = float(pc3.number_input("learning_rate", 0.005, 0.3, float(base_p["learning_rate"]), format="%.4f"))
        base_p["min_child_weight"] = float(pc4.number_input("min_child_weight", 1.0, 20.0, float(base_p["min_child_weight"])))

        pc5, pc6, pc7, pc8 = st.columns(4)
        base_p["subsample"] = float(pc5.number_input("subsample", 0.5, 1.0, float(base_p["subsample"]), format="%.2f"))
        base_p["colsample_bytree"] = float(pc6.number_input("colsample_bytree", 0.5, 1.0, float(base_p["colsample_bytree"]), format="%.2f"))
        base_p["reg_alpha"] = float(pc7.number_input("reg_alpha", 0.0, 20.0, float(base_p["reg_alpha"]), format="%.2f"))
        base_p["reg_lambda"] = float(pc8.number_input("reg_lambda", 0.1, 20.0, float(base_p["reg_lambda"]), format="%.2f"))

    if st.button("Lưu cấu hình Hybrid", type="primary"):
        updated = HybridConfig(
            use_equivalent_days=use_eq,
            use_log_transform=use_log,
            use_linear_trend=use_trend,
            fit_intercept=fit_int,
            feature_groups=new_groups,
            include_rain=inc_rain,
            include_sin_cos=inc_sincos,
            xgb_params=base_p,
            seed=42,
            weather_mode=weather_mode,
        )
        st.session_state["hybrid_config"] = updated
        st.session_state.pop("eval_detail_df", None)
        store.save_artifact("hybrid_config", json.dumps(updated.to_dict(), ensure_ascii=False).encode("utf-8"), mime_type="application/json")
        st.success("Đã lưu cấu hình Hybrid LR–XGBoost!")

with tab_eq:
    st.markdown(
        """
### Công thức tính Ngày tương đương ($D_t$) kế thừa từ v42
$$D_t = \\sum_{d \\in \\text{tháng } t} k_{\\text{loại ngày}}(d) \\times k_{\\text{cắt điện}}(d)$$
- **Lưu ý nghiệp vụ:** Các hệ số $k$ mặc định (`T2=0.95`, `T7=0.94`, `CN=0.79`, `Le=0.56`, `Tet=0.40`, `CatDien=0.50`, `T3–T6=1.00`)
  là **hệ số giả định đầu vào**, không tự coi là hệ số đã kiểm chứng bằng công tơ ranh giới nếu chưa hiệu chỉnh từ dữ liệu đo thực tế.
- Đã tự động cập nhật **Ngày Văn hóa Việt Nam (24/11)** từ năm 2026 theo Điều 2 Nghị quyết 28/2026/QH16.
"""
    )

    k_curr = dict(st.session_state["k_dict"])
    kc1, kc2, kc3 = st.columns(3)
    k_curr["Thuong"] = kc1.number_input("Ngày thường (T3–T6)", 0.5, 1.5, float(k_curr.get("Thuong", 1.0)), 0.01)
    k_curr["T2"] = kc2.number_input("Thứ 2 (T2)", 0.5, 1.5, float(k_curr.get("T2", 0.95)), 0.01)
    k_curr["T7"] = kc3.number_input("Thứ 7 (T7)", 0.3, 1.5, float(k_curr.get("T7", 0.94)), 0.01)

    kc4, kc5, kc6, kc7 = st.columns(4)
    k_curr["CN"] = kc4.number_input("Chủ Nhật (CN)", 0.2, 1.5, float(k_curr.get("CN", 0.79)), 0.01)
    k_curr["Le"] = kc5.number_input("Ngày Lễ (Le)", 0.1, 1.2, float(k_curr.get("Le", 0.56)), 0.01)
    k_curr["Tet"] = kc6.number_input("Tết Âm lịch (Tet)", 0.1, 1.2, float(k_curr.get("Tet", 0.40)), 0.01)
    k_curr["CatDien"] = kc7.number_input("Hệ số Cắt điện (CatDien)", 0.1, 1.0, float(k_curr.get("CatDien", 0.50)), 0.01)

    b1, b2 = st.columns(2)
    if b1.button("Lưu phiên bản hệ số k mới", type="primary"):
        st.session_state["k_dict"] = k_curr
        tag = store.save_artifact("k_config", json.dumps(k_curr, ensure_ascii=False).encode("utf-8"), mime_type="application/json")
        st.session_state.pop("eval_detail_df", None)
        st.success(f"Đã lưu phiên bản hệ số k: `{tag}`.")
    if b2.button("Khôi phục hệ số k mặc định (v42)"):
        st.session_state["k_dict"] = dict(DEFAULT_K)
        store.save_artifact("k_config", json.dumps(DEFAULT_K, ensure_ascii=False).encode("utf-8"), mime_type="application/json")
        st.rerun()

    st.subheader("Kiểm tra chi tiết tháng & Phân tích độ nhạy hệ số k")
    sc1, sc2 = st.columns(2)
    y_chk = int(sc1.number_input("Năm kiểm tra", 2023, 2030, 2026))
    m_chk = int(sc2.number_input("Tháng kiểm tra", 1, 12, 12))
    cal_df = build_month_calendar(y_chk, m_chk, k_dict=k_curr)
    summ = summarize_month_calendar(cal_df)
    st.info(
        f"**Tháng {m_chk:02d}/{y_chk}:** Tổng ngày lịch = **{summ['So_Ngay_Lich']}**, "
        f"Ngày làm việc = **{summ['So_Ngay_Lam_Viec']}**, Ngày nghỉ/lễ/Tết = **{summ['So_Ngay_Nghi']}** "
        f"(Lễ: {summ['So_Ngay_Le_Nho']}, Tết: {summ['So_Ngay_Tet_Am']}), "
        f"**Tổng ngày tương đương $D_t$ = {summ['Ngay_Tuong_Duong']:.3f}**."
    )
    with st.expander("Xem bảng chi tiết từng ngày trong tháng"):
        st.dataframe(prettify_df(cal_df[["Ngày", "Thứ", "Loại ngày", "k_Loai_Ngay", "k_Cat_Dien", "k_Cuoi", "Nguon_Phan_Loai"]]), use_container_width=True, hide_index=True)

    sens_df = sensitivity_analysis_k(y_chk, m_chk, base_k=k_curr)
    fig_sens = px.line(
        sens_df,
        x="Mức thay đổi",
        y="Thay đổi (%)",
        color="Hệ số",
        markers=True,
        title=f"Phân tích độ nhạy ngày tương đương tháng {m_chk:02d}/{y_chk} khi biến thiên từng hệ số k",
        template="plotly_white",
    )
    st.plotly_chart(fig_sens, use_container_width=True)
