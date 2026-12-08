"""Trang 4 – Cấu hình mô hình Hybrid, Hệ số Ngày tương đương & Tính hệ số k từ điện nhận/giao ngày."""
from __future__ import annotations

import sys
from pathlib import Path

_ROOT = str(Path(__file__).resolve().parent.parent)
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

import datetime as dt
import json

import pandas as pd
import plotly.express as px
import streamlit as st

from src.config import DEFAULT_K, DEFAULT_XGB_PARAMS, FEATURE_GROUP_LABELS, HybridConfig, default_exact_holiday_rows
from src.daily_k import (
    build_daily_frame,
    common_meter_ids,
    describe_scope,
    estimate_k,
    group_channel_candidates,
    read_daily_workbook,
    recommend_target_k,
    resolve_channel_groups,
)
from src.equivalent_days import build_month_calendar, sensitivity_analysis_k, summarize_month_calendar
from src.ui_helpers import init_page, invalidate_downstream_cache, prettify_df

store = init_page("04. Cấu hình & Ngày tương đương", icon="🎛️")
st.title("🎛️ Trang 4 – Cấu hình mô hình lai & Ngày tương đương")

tab_hybrid, tab_eq, tab_daily_k = st.tabs(
    [
        "1. Cấu hình mô hình lai (LR–XGBoost)",
        "2. Hệ số Ngày tương đương & Độ nhạy",
        "🧮 3. Tính hệ số k từ điện nhận/giao ngày",
    ]
)

with tab_hybrid:
    st.markdown(
        """
### Sơ đồ cấu trúc mô hình lai Hồi quy Tuyến tính – XGBoost (7 bước chống rò rỉ)
```
Sản lượng Y_t (kWh) ─► [1] r_t = Y_t / D_t ─► [2] z_t = ln(1 + r_t)
                                                      │
                      ┌───────────────────────────────┴───────────────────────────────┐
                      ▼ (Chỉ huấn luyện trên tập số chốt ≤ t−2)                       ▼
       [3] Xu hướng tuyến tính: T_t = β0 + β1·t                        [4] Phần dư: e_t = z_t − T_t
                      │                                                               │
                      │                                                [5] XGBoost(X_t, θ) ─► ê_t
                      ▼                                                               │
       [6] Kết hợp dự báo: ẑ_t = T̂_t + ê_t ◄──────────────────────────────────────────┘
                      │
                      ▼
       [7] Hoàn nguyên: Ŷ_t = max(0, D_t × [exp(ẑ_t) − 1])  (đơn vị kWh)
```
"""
    )

    cfg: HybridConfig = st.session_state["hybrid_config"]
    best_params = st.session_state.get("best_params") or {}

    c1, c2, c3 = st.columns(3)
    use_eq = c1.checkbox("Chuẩn hóa theo Ngày tương đương (D_t)", value=cfg.use_equivalent_days)
    use_log = c2.checkbox("Biến đổi Logarit z_t = ln(1 + r_t)", value=cfg.use_log_transform)
    use_trend = c3.checkbox("Tách xu hướng tuyến tính (Linear Regression)", value=cfg.use_linear_trend)
    fit_int = st.checkbox("Hồi quy tuyến tính có hệ số chặn (fit_intercept)", value=cfg.fit_intercept, disabled=not use_trend)

    st.subheader("Chế độ thời tiết khi kiểm định (Chống rò rỉ ngày 14)")
    w_mode_label = st.radio(
        "Nguồn thời tiết khi chưa có bản lưu ngày 14",
        [
            "Chống rò rỉ nghiêm ngặt (mặc định): dùng trung bình cùng tháng lịch sử ≤ t−2",
            "Giả lập đối chiếu (có cảnh báo): dùng thời tiết có sẵn trong file Excel",
        ],
        index=0 if cfg.weather_mode == "strict_historical_avg" else 1,
    )
    weather_mode = "strict_historical_avg" if "nghiêm ngặt" in w_mode_label else "simulated_file_weather"
    if weather_mode == "simulated_file_weather":
        st.warning("Chế độ giả lập dùng thời tiết thực đo trong file không phản ánh điều kiện vận hành thực tế tại ngày 14.")

    st.subheader("Lựa chọn nhóm đặc trưng đầu vào cho XGBoost")
    new_groups = {}
    g_cols = st.columns(2)
    for idx, (g_key, g_label) in enumerate(FEATURE_GROUP_LABELS.items()):
        new_groups[g_key] = g_cols[idx % 2].checkbox(g_label, value=cfg.feature_groups.get(g_key, False), key=f"fg_{g_key}")

    inc_rain = st.checkbox("Đưa thêm biến 'Lượng mưa' vào nhóm Thời tiết", value=cfg.include_rain, disabled=not new_groups["weather"])
    inc_sincos = st.checkbox("Dùng biến mùa vụ tuần hoàn Sin/Cos theo tháng", value=cfg.include_sin_cos, disabled=not new_groups["time"])

    st.subheader("Siêu tham số XGBoost")
    param_source = st.radio(
        "Nguồn siêu tham số",
        ["Dùng bộ tham số tối ưu từ Optuna (nếu có)" if best_params else "Dùng tham số mặc định (chưa chạy Optuna)", "Tùy chỉnh thủ công"],
        horizontal=True,
    )
    base_p = {**DEFAULT_XGB_PARAMS, **(best_params if best_params else cfg.xgb_params)}
    if param_source == "Tùy chỉnh thủ công":
        pc1, pc2, pc3, pc4 = st.columns(4)
        base_p["n_estimators"] = int(pc1.number_input("Số cây (n_estimators)", 20, 500, int(base_p["n_estimators"])))
        base_p["max_depth"] = int(pc2.number_input("Độ sâu tối đa (max_depth)", 1, 6, int(base_p["max_depth"])))
        base_p["learning_rate"] = float(pc3.number_input("Tốc độ học (learning_rate)", 0.005, 0.3, float(base_p["learning_rate"]), format="%.4f"))
        base_p["min_child_weight"] = float(pc4.number_input("Trọng số lá tối thiểu", 1.0, 20.0, float(base_p["min_child_weight"])))

        pc5, pc6, pc7, pc8 = st.columns(4)
        base_p["subsample"] = float(pc5.number_input("Tỷ lệ mẫu dòng (subsample)", 0.5, 1.0, float(base_p["subsample"]), format="%.2f"))
        base_p["colsample_bytree"] = float(pc6.number_input("Tỷ lệ mẫu cột (colsample_bytree)", 0.5, 1.0, float(base_p["colsample_bytree"]), format="%.2f"))
        base_p["reg_alpha"] = float(pc7.number_input("Hệ số phạt L1 (reg_alpha)", 0.0, 20.0, float(base_p["reg_alpha"]), format="%.2f"))
        base_p["reg_lambda"] = float(pc8.number_input("Hệ số phạt L2 (reg_lambda)", 0.1, 20.0, float(base_p["reg_lambda"]), format="%.2f"))

    if st.button("Lưu cấu hình mô hình lai", type="primary"):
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
        invalidate_downstream_cache()
        store.save_artifact("hybrid_config", json.dumps(updated.to_dict(), ensure_ascii=False).encode("utf-8"), mime_type="application/json")
        st.success("Đã lưu cấu hình mô hình lai!")

with tab_eq:
    st.markdown(
        """
### Công thức tính Ngày tương đương ($D_t$) kế thừa từ v42
$$D_t = \\sum_{d \\in \\text{tháng } t} k_{\\text{loại ngày}}(d) \\times k_{\\text{cắt điện}}(d)$$
- **Lưu ý nghiệp vụ:** Các hệ số $k$ mặc định (`T2=0.95`, `T7=0.94`, `CN=0.79`, `Le=0.56`, `Tet=0.40`, `CatDien=0.50`, `T3–T6=1.00`)
  là **hệ số giả định đầu vào**, không tự coi là hệ số kiểm chứng công tơ trừ khi bạn tính lại ở **Tab 3**.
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
        invalidate_downstream_cache()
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
        st.dataframe(
            prettify_df(cal_df[["Ngày", "Thứ", "Loại ngày", "k_Loai_Ngay", "k_Cat_Dien", "k_Cuoi", "Nguon_Phan_Loai"]]),
            use_container_width=True,
            hide_index=True,
        )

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

with tab_daily_k:
    st.markdown(
        """
### Tính lại hệ số ngày $k$ thực tế từ báo cáo điện nhận / điện giao theo ngày (kế thừa `daily_k.py` từ v42)
- **Nguyên tắc chống rò rỉ:** Khi phát hành dự báo ngày 14, chỉ lấy dữ liệu công tơ ngày **đến hết ngày 13** (chọn ở ô *Ngày chốt dữ liệu* bên dưới).
- **Lưu ý nghiệp vụ:** Điện nhận − điện giao là đại lượng đại diện theo ngày (chưa trừ tổn thất và không đồng nhất tuyệt đối với thương phẩm chốt), cần kiểm tra phạm vi điểm đo trước khi áp dụng.
"""
    )

    uploads = st.file_uploader(
        "Chọn một hoặc nhiều file Excel điện nhận / điện giao theo ngày (.xlsx)",
        type=["xlsx"],
        accept_multiple_files=True,
        key="daily_k_uploader",
    )

    dk1, dk2, dk3, dk4 = st.columns(4)
    as_of_date = dk1.date_input("Ngày phát hành (chỉ lấy dữ liệu trước ngày này)", value=dt.date.today().replace(day=14))
    target_y_k = int(dk2.number_input("Năm cần đề xuất hệ số k", 2023, 2035, 2026, key="dk_ty"))
    target_m_k = int(dk3.number_input("Tháng cần đề xuất hệ số k", 1, 12, 12, key="dk_tm"))
    calc_mode_label = dk4.selectbox("Công thức điện ngày", ["Điện nhận − Điện giao (net)", "Chỉ dùng Điện nhận (nhan)"])
    calc_mode = "net" if "net" in calc_mode_label else "nhan"

    only_common_meters = st.checkbox(
        "Chỉ tính trên các điểm đo chung xuất hiện ở tất cả các tháng (khuyên bật để tránh lệch ranh giới công tơ)",
        value=True,
    )

    if uploads:
        parsed_items = []
        read_errors = []
        for up in uploads:
            try:
                parsed_items.append(read_daily_workbook(up.getvalue(), up.name))
            except Exception as exc:
                read_errors.append(f"**{up.name}:** {exc}")

        for err in read_errors:
            st.error(err)

        if parsed_items:
            groups, problems = group_channel_candidates(parsed_items)
            for prob in problems:
                st.warning(str(prob.get("Vấn đề", prob)) if isinstance(prob, dict) else str(prob))

            channels, conflicts = resolve_channel_groups(groups)
            if conflicts:
                st.warning(f"Phát hiện {len(conflicts)} kỳ trùng có số liệu khác nhau — cần kiểm tra lại file nguồn.")

            if not channels:
                st.error("Không có dữ liệu hợp lệ nào sau khi ghép các file điện ngày.")
                st.stop()

            scope_df = describe_scope(channels)
            with st.expander(f"Kiểm tra phạm vi dữ liệu & điểm đo ({len(scope_df)} tháng)"):
                st.dataframe(scope_df, use_container_width=True, hide_index=True)

            recv_sel = common_meter_ids(channels, "nhan") if only_common_meters else None
            deliv_sel = common_meter_ids(channels, "giao") if only_common_meters else None

            years_seen = sorted({int(key[0]) for key in channels.keys()} | {target_y_k})
            hol_notes_df = pd.DataFrame(default_exact_holiday_rows(years_seen))

            daily_df = build_daily_frame(
                channels=channels,
                as_of=as_of_date,
                holidays=hol_notes_df,
                outages=set(),
                mode=calc_mode,
                selected_in=recv_sel if recv_sel else None,
                selected_out=deliv_sel if deliv_sel else None,
            )
            detail_days, overall_k = estimate_k(daily_df)
            target_cal = build_month_calendar(target_y_k, target_m_k, holiday_dates=hol_notes_df, k_dict=st.session_state["k_dict"])
            rec_df = recommend_target_k(
                detail=detail_days,
                target_calendar=target_cal,
                holiday_notes=hol_notes_df,
                overall=overall_k,
            )

            st.subheader(f"Bảng hệ số k đề xuất cho tháng {target_m_k:02d}/{target_y_k} (dữ liệu đến {as_of_date.strftime('%d/%m/%Y')})")
            k_active = st.session_state["k_dict"]
            rec_show = rec_df.copy()
            rec_show["k hiện hành"] = rec_show["Mã"].map(lambda m: float(k_active.get(m, 1.0)))
            cols_order = ["Mã", "Loại ngày", "k hiện hành", "k đề xuất", "Số ngày mẫu", "Số tháng mẫu", "Q25", "Q75", "Nguồn mẫu", "Lưu ý"]
            st.dataframe(rec_show[[c for c in cols_order if c in rec_show.columns]], use_container_width=True, hide_index=True)

            with st.expander("Xem bảng tổng hợp hệ số k toàn giai đoạn đã nạp"):
                st.dataframe(overall_k, use_container_width=True, hide_index=True)

            include_overall_holidays = st.checkbox(
                "Tự động lấy luôn hệ số Tết (Tet) và Lễ (Le) từ trung vị toàn giai đoạn đã đo nếu tháng đang chọn không có Tết/Lễ",
                value=True,
            )
            # Xây bộ hệ số mới từ các mã có k đề xuất hợp lệ
            proposed_k = dict(k_active)
            changed_keys = []
            for _, row in rec_df.iterrows():
                code = str(row["Mã"])
                val = row["k đề xuất"]
                if code in proposed_k and pd.notna(val) and 0.05 <= float(val) <= 1.50:
                    proposed_k[code] = round(float(val), 4)
                    changed_keys.append(f"{code}: {k_active.get(code):.3f} → {proposed_k[code]:.4f}")
            if include_overall_holidays and overall_k is not None and not overall_k.empty:
                for hol_code in ("Tet", "Le"):
                    if not any(s.startswith(f"{hol_code}:") for s in changed_keys):
                        match_ov = overall_k[overall_k["Mã"] == hol_code]
                        if not match_ov.empty and pd.notna(match_ov.iloc[0]["k trung vị"]):
                            ov_val = float(match_ov.iloc[0]["k trung vị"])
                            if 0.05 <= ov_val <= 1.50:
                                proposed_k[hol_code] = round(ov_val, 4)
                                changed_keys.append(f"{hol_code} (toàn kỳ): {k_active.get(hol_code):.3f} → {proposed_k[hol_code]:.4f}")

            if changed_keys:
                st.info("Các hệ số sẽ được cập nhật khi áp dụng: **" + " | ".join(changed_keys) + "**")
                if st.button("✅ Áp dụng hệ số k vừa tính vào mô hình & Lưu phiên bản", type="primary"):
                    st.session_state["k_dict"] = proposed_k
                    tag = store.save_artifact(
                        "k_config",
                        json.dumps(proposed_k, ensure_ascii=False).encode("utf-8"),
                        mime_type="application/json",
                        metadata={"source": "daily_k_boundary_meters", "as_of": as_of_date.isoformat()},
                    )
                    invalidate_downstream_cache()
                    st.success(f"Đã áp dụng hệ số k thực đo vào toàn bộ mô hình và lưu phiên bản `{tag}`!")
            else:
                st.warning("Chưa đủ ngày mẫu hợp lệ trước mốc chốt để đề xuất cập nhật hệ số k.")
    else:
        st.info("Tải lên các file báo cáo điện nhận / điện giao theo ngày (định dạng bảng có cột `Mã điểm đo` và các cột ngày `1`–`31` giống v42) để tính hệ số k thực tế.")
