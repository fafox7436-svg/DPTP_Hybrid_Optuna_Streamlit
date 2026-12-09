"""Tiện ích giao diện dùng chung: khởi tạo trạng thái, thanh bên và chuẩn hóa nhãn tiếng Việt."""
from __future__ import annotations

import json

import pandas as pd
import streamlit as st

from .auth import require_authentication
from .config import DEFAULT_K, HybridConfig
from .data_loader import parse_snapshots_df
from .model_manager import load_trained_bundle
from .storage import PersistentStore, is_cloud_postgres

# Bản đồ chuyển tên cột/tham số kỹ thuật sang tiếng Việt chuẩn, có dấu, không có dấu gạch dưới
DISPLAY_LABELS: dict[str, str] = {
    "Ngay_Tuong_Duong": "Ngày tương đương",
    "So_Ngay_Lich": "Số ngày lịch",
    "So_Ngay_Thuong": "Số ngày thường (T3–T6)",
    "So_Ngay_T2": "Số ngày Thứ 2",
    "So_Ngay_T7": "Số ngày Thứ 7",
    "So_Ngay_CN": "Số ngày Chủ Nhật",
    "So_Ngay_Lam_Viec": "Số ngày làm việc",
    "So_Ngay_Nghi": "Số ngày nghỉ",
    "So_Ngay_Le_Nho": "Số ngày lễ",
    "So_Ngay_Tet_Am": "Số ngày Tết Âm lịch",
    "So_Ngay_Cat_Dien": "Số ngày cắt điện",
    "Mua_Nong": "Mùa nóng (Tháng 3–5)",
    "Mua_Mua": "Mùa mưa (Tháng 6–11)",
    "Month_Sin": "Chu kỳ tháng (Sin)",
    "Month_Cos": "Chu kỳ tháng (Cos)",
    "Time_Index": "Chỉ số thời gian",
    "k_Loai_Ngay": "Hệ số loại ngày",
    "k_Cat_Dien": "Hệ số cắt điện",
    "k_Cuoi": "Hệ số cuối cùng",
    "Nguon_Phan_Loai": "Nguồn phân loại",
    "Nguon_Cat_Dien": "Nguồn cắt điện",
    "Cat_Dien": "Có cắt điện",
    "n_estimators": "Số cây quyết định (n_estimators)",
    "max_depth": "Độ sâu tối đa (max_depth)",
    "learning_rate": "Tốc độ học (learning_rate)",
    "min_child_weight": "Trọng số lá tối thiểu (min_child_weight)",
    "subsample": "Tỷ lệ lấy mẫu dòng (subsample)",
    "colsample_bytree": "Tỷ lệ lấy mẫu cột (colsample_bytree)",
    "reg_alpha": "Hệ số phạt L1 (reg_alpha)",
    "reg_lambda": "Hệ số phạt L2 (reg_lambda)",
    "Trial": "Lần thử",
    "Best WAPE tích lũy (%)": "WAPE tốt nhất tích lũy (%)",
    "Validation": "Tập kiểm chứng",
    "Final Test": "Tập kiểm tra cuối",
    "Xu hướng (z_trend)": "Thành phần xu hướng",
    "Phần dư XGB (e_hat)": "Phần dư XGBoost",
    "study_name": "Tên phiên tối ưu",
    "n_trials": "Số lần thử",
    "best_wape": "WAPE tốt nhất (%)",
    "datetime_start": "Thời điểm bắt đầu",
    "version_tag": "Mã phiên bản",
    "kind": "Loại dữ liệu",
    "filename": "Tên tệp",
    "n_rows": "Số dòng",
    "date_range": "Khoảng thời gian",
    "note": "Ghi chú",
    "created_at": "Thời điểm lưu",
}


def pretty_label(name: str) -> str:
    """Chuyển tên cột/biến kỹ thuật sang nhãn tiếng Việt dễ đọc."""
    return DISPLAY_LABELS.get(str(name), str(name))


def prettify_df(df: pd.DataFrame) -> pd.DataFrame:
    """Đổi tên các cột kỹ thuật sang tiếng Việt sạch để hiển thị trên bảng giao diện."""
    if df is None or df.empty:
        return df
    out = df.copy()
    out = out.rename(columns={c: pretty_label(c) for c in out.columns})
    for col in ("Đặc trưng", "Siêu tham số", "Tham số", "Giai đoạn"):
        if col in out.columns:
            out[col] = out[col].map(lambda v: pretty_label(str(v)))
    return out


@st.cache_resource
def get_store() -> PersistentStore:
    return PersistentStore()



def inject_vietnamese_font() -> None:
    """Nạp font chữ hỗ trợ đầy đủ dấu tiếng Việt và cân đối kích cỡ chữ đồng đều trên toàn ứng dụng."""
    st.markdown(
        """
        <style>
        @import url('https://fonts.googleapis.com/css2?family=Be+Vietnam+Pro:wght@400;500;600;700&display=swap');
        html, body, [class*="css"], .stApp, .stMarkdown, .stDataFrame, button, input, select, textarea {
            font-family: "Be Vietnam Pro", "Segoe UI", Roboto, Arial, sans-serif !important;
        }
        .stApp { font-size: 15px; line-height: 1.55; }
        .stApp h1 { font-size: 1.7rem !important; font-weight: 700 !important; line-height: 1.3 !important; margin-bottom: 0.6rem !important; }
        .stApp h2 { font-size: 1.3rem !important; font-weight: 600 !important; line-height: 1.35 !important; }
        .stApp h3 { font-size: 1.1rem !important; font-weight: 600 !important; line-height: 1.4 !important; }
        .stApp p, .stApp li, .stApp label { font-size: 0.95rem !important; }
        .stApp .stCaption, .stApp small { font-size: 0.88rem !important; color: #4A5568 !important; }
        [data-testid="stMetricValue"] { font-size: 1.45rem !important; font-weight: 700 !important; }
        [data-testid="stMetricLabel"] { font-size: 0.9rem !important; }
        [data-testid="stSidebar"] * { font-size: 0.92rem !important; }
        button[data-baseweb="tab"] p { font-size: 0.95rem !important; font-weight: 500 !important; }
        </style>
        """,
        unsafe_allow_html=True,
    )


def init_page(title: str, icon: str = "⚡") -> PersistentStore:
    """Khởi tạo trang, kiểm tra mật khẩu và nạp trạng thái bền vững từ kho lưu trữ."""
    try:
        st.set_page_config(page_title=f"{title} | Điện thương phẩm Tây Ninh", page_icon=icon, layout="wide")
    except Exception:
        pass
    inject_vietnamese_font()
    require_authentication()
    store = get_store()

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
        st.markdown("### ⚡ Điện thương phẩm Tây Ninh")
        st.caption("Mô hình lai Tuyến tính – XGBoost & Tối ưu Optuna")
        st.markdown(f"**Kho lưu trữ:** {store.backend_label()}")
        df = st.session_state.get("cleaned_df")
        if df is not None and not df.empty:
            meta = st.session_state.get("dataset_meta") or {}
            st.success(f"Dữ liệu: **{len(df)} tháng** ({meta.get('date_range', '')})")
        else:
            st.warning("Chưa nạp dữ liệu Excel. Vào mục **02. Quản lý dữ liệu Excel**.")
        bp = st.session_state.get("best_params") or {}
        if bp:
            st.info(f"Đã có bộ tham số tối ưu ({len(bp)} tham số)")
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


def invalidate_downstream_cache() -> None:
    """Xóa đồng bộ toàn bộ kết quả cũ (kiểm định, Ablation, dự báo, Orange) khi đổi dữ liệu/cấu hình/hệ số k."""
    for key in (
        "eval_detail_df",
        "eval_stage_metrics",
        "ablation_df",
        "latest_forecast_table",
        "orange_comparison_df",
    ):
        st.session_state.pop(key, None)


def render_cloud_storage_warning(store: PersistentStore) -> None:
    """Cảnh báo rõ nếu đang chạy SQLite cục bộ (dữ liệu & Optuna Study sẽ bị xóa khi Streamlit Cloud ngủ đông)."""
    if not is_cloud_postgres(store.database_url):
        st.warning(
            "**Lưu ý lưu trữ Cloud:** Ứng dụng hiện đang dùng **SQLite cục bộ** (chưa gắn `DATABASE_URL` từ Neon PostgreSQL trong Secrets). "
            "Nếu chạy trên Streamlit Community Cloud, dữ liệu đã nạp và các phiên Optuna sẽ bị xóa khi web khởi động lại — "
            "hãy cấu hình `DATABASE_URL` trong Secrets hoặc tải **Bản sao lưu JSON** định kỳ ở Trang 02."
        )
def invalidate_downstream_cache() -> None:
    """Xóa đồng bộ toàn bộ kết quả cũ (kiểm định, Ablation, dự báo, Orange) khi đổi dữ liệu/cấu hình/hệ số k."""
    for key in (
        "eval_detail_df",
        "eval_stage_metrics",
        "ablation_df",
        "latest_forecast_table",
        "orange_comparison_df",
    ):
        st.session_state.pop(key, None)
