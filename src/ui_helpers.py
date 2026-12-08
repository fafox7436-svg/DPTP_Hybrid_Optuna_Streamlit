"""Hàm hỗ trợ giao diện dùng chung giữa 9 trang Streamlit (khởi tạo state, định dạng số, sidebar)."""
from __future__ import annotations

import json
from typing import Any

import pandas as pd
import streamlit as st

from .auth import require_authentication
from .config import DEFAULT_K, HybridConfig
from .data_loader import parse_snapshots_df
from .model_manager import load_trained_bundle
from .storage import PersistentStore


@st.cache_resource
def get_store() -> PersistentStore:
    return PersistentStore()


def init_page(title: str, icon: str = "⚡") -> PersistentStore:
    """Thiết lập cấu hình trang, kiểm tra bảo mật và nạp trạng thái bền vững từ Storage."""
    st.set_page_config(page_title=f"{title} | DPTP Tây Ninh", page_icon=icon, layout="wide")
    require_authentication()
    store = get_store()

    # Nạp dữ liệu đã lưu gần nhất nếu session chưa có
    if "cleaned_df" not in st.session_state:
        df, meta = store.load_dataset_version("cleaned")
        st.session_state["cleaned_df"] = df
        st.session_state["dataset_meta"] = meta
        raw_df, _ = store.load_dataset_version("raw")
        st.session_state["raw_df"] = raw_df
        snap_raw, _ = store.load_dataset_version("snapshots")
        if snap_raw is not None and not snap_raw.empty:
            try:
                st.session_state["snapshots_df"] = parse_snapshots_df(snap_raw)
            except Exception:
                st.session_state["snapshots_df"] = parse_snapshots_df(None)
        else:
            st.session_state["snapshots_df"] = parse_snapshots_df(None)

    if "k_dict" not in st.session_state:
        k_bytes, _ = store.load_latest_artifact("k_config")
        st.session_state["k_dict"] = json.loads(k_bytes.decode("utf-8")) if k_bytes else dict(DEFAULT_K)

    if "hybrid_config" not in st.session_state:
        model, cfg, best_params, run_meta = load_trained_bundle(store=store)
        st.session_state["hybrid_config"] = cfg if cfg is not None else HybridConfig()
        st.session_state["trained_model"] = model
        st.session_state["best_params"] = best_params
        st.session_state["run_metadata"] = run_meta

    render_sidebar_status(store)
    return store


def render_sidebar_status(store: PersistentStore) -> None:
    with st.sidebar:
        st.markdown("### ⚡ DPTP Tây Ninh")
        st.caption("Hybrid LR–XGBoost + Optuna TPE")
        st.markdown(f"**Lưu trữ:** {store.backend_label()}")
        df = st.session_state.get("cleaned_df")
        if df is not None and not df.empty:
            meta = st.session_state.get("dataset_meta") or {}
            st.success(f"Dữ liệu: **{len(df)} tháng** ({meta.get('date_range', '')})")
        else:
            st.warning("Chưa nạp dữ liệu Excel. Vào trang **02 – Quản lý dữ liệu**.")
        bp = st.session_state.get("best_params") or {}
        if bp:
            st.info(f"Đã có Best Parameters ({len(bp)} tham số)")
        try:
            st.page_link("pages/10_Guide_And_Glossary.py", label="📘 Giải thích đồ thị & File đầu vào")
        except Exception:
            pass
        if st.session_state.get("_authenticated"):
            if st.button("Đăng xuất", use_container_width=True):
                st.session_state["_authenticated"] = False
                st.rerun()


def fmt_kwh(val: float | None) -> str:
    if val is None or pd.isna(val):
        return "—"
    return f"{val:,.0f} kWh"


def fmt_mkwh(val: float | None) -> str:
    if val is None or pd.isna(val):
        return "—"
    return f"{val / 1e6:,.2f} triệu kWh"


def fmt_pct(val: float | None, digits: int = 3) -> str:
    if val is None or pd.isna(val):
        return "—"
    return f"{val:.{digits}f}%"
