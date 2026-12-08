"""Trang 5 – Tối ưu hóa siêu tham số Optuna TPE (RDBStorage bền vững, 7 biểu đồ Optuna, xuất Excel)."""
from __future__ import annotations

import sys
from pathlib import Path

_ROOT = str(Path(__file__).resolve().parent.parent)
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)


import json

import pandas as pd
import streamlit as st

from src.backtesting import compute_time_split_plan, prepare_indexed_history
from src.config import DEFAULT_OPTUNA_SPACE, HybridConfig
from src.exporter import export_single_table_excel
from src.optuna_optimizer import (
    build_study_dataframe,
    list_saved_studies,
    load_existing_study,
    run_optuna_optimization,
)
from src.ui_helpers import fmt_pct, init_page, invalidate_downstream_cache, prettify_df, pretty_label, render_cloud_storage_warning
from src.visualization import (
    plot_optuna_contour,
    plot_optuna_distribution,
    plot_optuna_history,
    plot_optuna_parallel,
    plot_optuna_param_importance,
    plot_optuna_slice,
    plot_optuna_top10,
)

store = init_page("05. Optuna Optimization", icon="🎯")
st.title("🎯 Trang 5 – Tối ưu siêu tham số Optuna TPE")
render_cloud_storage_warning(store)

df = st.session_state.get("cleaned_df")
if df is None or df.empty or len(df) < 24:
    st.warning("Cần ít nhất 24 tháng dữ liệu đã làm sạch tại trang **02 – Quản lý dữ liệu** để chạy Optuna Walk-forward.")
    st.stop()

prep = prepare_indexed_history(df, k_dict=st.session_state["k_dict"])
split_plan = compute_time_split_plan(len(prep))
st.info(
    f"**Thiết lập chống rò rỉ:** Optuna CHỈ tối ưu WAPE (kWh sau hoàn nguyên) trên tập **Validation** "
    f"({split_plan.summary_dict(prep.index)['Validation (Optuna)']}). "
    f"Tuyệt đối không dùng tập **Final Test** trong quá trình tối ưu."
)

# Quản lý Study đã lưu (không chạy lại khi người dùng chỉ muốn xem kết quả cũ)
saved_studies = list_saved_studies(store.database_url)
st.subheader("1. Tải Study đã lưu hoặc cấu hình Study mới")
col_st1, col_st2 = st.columns([2, 1])
existing_names = [s["study_name"] for s in saved_studies]
study_name = col_st1.text_input("Tên Study", value=existing_names[0] if existing_names else "dptp_tayninh_hybrid_v1")
if saved_studies:
    with st.expander(f"Danh sách {len(saved_studies)} Study đã lưu trong {store.backend_label()}"):
        st.dataframe(prettify_df(pd.DataFrame(saved_studies)), use_container_width=True, hide_index=True)

if col_st2.button("📂 Tải Study đã chạy (không tối ưu lại)", use_container_width=True):
    loaded = load_existing_study(study_name, store.database_url)
    if loaded is None or len(loaded.trials) == 0:
        st.error(f"Không tìm thấy Study `{study_name}` có dữ liệu Trial.")
    else:
        t_df = build_study_dataframe(loaded)
        st.session_state["optuna_study"] = loaded
        st.session_state["optuna_trials_df"] = t_df
        st.session_state["optuna_elapsed"] = 0.0
        st.success(f"Đã tải lại Study `{study_name}` ({len(loaded.trials)} Trial, Best WAPE = {loaded.best_value:.3f}%).")

# Thiết lập tham số chạy Optuna
st.subheader("2. Cấu hình không gian tìm kiếm & chạy tối ưu")
c1, c2, c3, c4 = st.columns(4)
n_trials = int(c1.number_input("Số Trial chạy thêm", min_value=5, max_value=300, value=50, step=5))
seed = int(c2.number_input("Seed (TPESampler)", min_value=0, max_value=9999, value=42))
reset_study = c3.checkbox("Xóa Study cũ chạy lại từ đầu", value=False)
c4.markdown("**Sampler:** `TPESampler`\n\n**Objective:** `WAPE (%) trên kWh`")

with st.expander("Chỉnh sửa không gian tìm kiếm (Search Space)"):
    space = {}
    for p_name, (lo, hi, p_type) in DEFAULT_OPTUNA_SPACE.items():
        sc1, sc2 = st.columns(2)
        if p_type == "int":
            v_lo = int(sc1.number_input(f"{p_name} (min)", value=int(lo), key=f"sp_lo_{p_name}"))
            v_hi = int(sc2.number_input(f"{p_name} (max)", value=int(hi), key=f"sp_hi_{p_name}"))
        else:
            v_lo = float(sc1.number_input(f"{p_name} (min)", value=float(lo), format="%.3f", key=f"sp_lo_{p_name}"))
            v_hi = float(sc2.number_input(f"{p_name} (max)", value=float(hi), format="%.3f", key=f"sp_hi_{p_name}"))
        space[p_name] = (min(v_lo, v_hi), max(v_lo, v_hi), p_type)

if st.button("🚀 Bắt đầu / Tiếp tục tối ưu Optuna", type="primary"):
    progress_bar = st.progress(0.0, text="Đang khởi tạo Optuna TPE...")
    status_box = st.empty()

    def _cb(done: int, total: int, wape: float, best_w: float) -> None:
        progress_bar.progress(done / max(total, 1), text=f"Trial {done}/{total} — WAPE: {wape:.3f}% | Best WAPE: {best_w:.3f}%")
        status_box.caption(f"Hoàn thành {done}/{total} Trial | WAPE hiện tại: **{wape:.3f}%** | Best WAPE: **{best_w:.3f}%**")

    res = run_optuna_optimization(
        prepared_history=prep,
        base_config=st.session_state["hybrid_config"],
        split_plan=split_plan,
        study_name=study_name,
        storage_url=store.database_url,
        n_trials=n_trials,
        seed=seed,
        search_space=space,
        snapshots=st.session_state.get("snapshots_df"),
        progress_callback=_cb,
        reset_study=reset_study,
    )
    st.session_state["optuna_study"] = res.study
    st.session_state["optuna_trials_df"] = res.trials_df
    st.session_state["optuna_elapsed"] = res.elapsed_seconds
    st.session_state["best_params"] = res.best_params
    store.save_artifact(
        "best_params",
        json.dumps(res.best_params, ensure_ascii=False).encode("utf-8"),
        mime_type="application/json",
        metadata={"study_name": study_name, "best_wape": res.best_wape},
    )
    st.success(f"Hoàn tất {res.n_trials_total} Trial trong {res.elapsed_seconds:.1f}s — **Best Validation WAPE = {res.best_wape:.3f}%**.")

# Hiển thị kết quả Study hiện tại
study = st.session_state.get("optuna_study")
trials_df = st.session_state.get("optuna_trials_df")

if study is not None and trials_df is not None and not trials_df.empty:
    st.subheader("3. Kết quả tối ưu & Best Parameters")
    m1, m2, m3 = st.columns(3)
    m1.metric("Best Validation WAPE", fmt_pct(float(study.best_value)))
    m2.metric("Tổng số Trial đã lưu", f"{len(trials_df)}")
    m3.metric("Thời gian chạy gần nhất", f"{st.session_state.get('optuna_elapsed', 0.0):.1f} giây")

    bp_df = pd.DataFrame([{"Siêu tham số": k, "Giá trị tối ưu": v} for k, v in study.best_params.items()])
    st.dataframe(prettify_df(bp_df), use_container_width=True, hide_index=True)

    b_lock, b_exp = st.columns(2)
    if b_lock.button("🔒 Áp dụng & Khóa Best Parameters cho Final Test", type="primary", use_container_width=True):
        cfg: HybridConfig = HybridConfig.from_dict(st.session_state["hybrid_config"].to_dict())
        cfg.xgb_params = {**cfg.xgb_params, **study.best_params}
        st.session_state["hybrid_config"] = cfg
        st.session_state["best_params"] = dict(study.best_params)
        invalidate_downstream_cache()
        store.save_artifact("hybrid_config", json.dumps(cfg.to_dict(), ensure_ascii=False).encode("utf-8"), mime_type="application/json")
        store.save_artifact("best_params", json.dumps(study.best_params, ensure_ascii=False).encode("utf-8"), mime_type="application/json")
        st.success("Đã khóa Best Parameters! Chuyển sang trang **06 – Đánh giá mô hình** để chạy Final Test.")

    b_exp.download_button(
        "📥 Xuất toàn bộ Trial History (.xlsx)",
        data=export_single_table_excel(trials_df, sheet_name="Optuna_Trials"),
        file_name=f"Optuna_Trials_{study_name}.xlsx",
        mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
        use_container_width=True,
    )

    top10_df = trials_df.sort_values("WAPE (%)", ascending=True).head(10).reset_index(drop=True)
    st.subheader("4. Top 10 Trial tốt nhất & Bảng toàn bộ Trial")
    st.dataframe(prettify_df(top10_df), use_container_width=True, hide_index=True)
    with st.expander("Xem toàn bộ Trial History"):
        st.dataframe(prettify_df(trials_df), use_container_width=True, hide_index=True)

    st.subheader("5. Hệ thống 7 biểu đồ phân tích Optuna")
    st.plotly_chart(plot_optuna_history(trials_df), use_container_width=True)
    p1, p2 = st.columns(2)
    with p1:
        st.plotly_chart(plot_optuna_param_importance(study), use_container_width=True)
    with p2:
        st.plotly_chart(plot_optuna_distribution(trials_df), use_container_width=True)

    st.plotly_chart(plot_optuna_top10(top10_df), use_container_width=True)

    param_cols = [c for c in DEFAULT_OPTUNA_SPACE.keys() if c in trials_df.columns]
    if len(param_cols) >= 2:
        sel_slice = st.selectbox("Chọn siêu tham số để xem biểu đồ phân tán", param_cols, index=0, format_func=pretty_label)
        st.plotly_chart(plot_optuna_slice(trials_df, sel_slice), use_container_width=True)

        cc1, cc2 = st.columns(2)
        px_col = cc1.selectbox("Siêu tham số trục ngang (X)", param_cols, index=0, format_func=pretty_label)
        py_col = cc2.selectbox("Siêu tham số trục dọc (Y)", param_cols, index=min(1, len(param_cols) - 1), format_func=pretty_label)
        st.plotly_chart(plot_optuna_contour(trials_df, px_col, py_col), use_container_width=True)

        st.plotly_chart(plot_optuna_parallel(trials_df, param_cols), use_container_width=True)
