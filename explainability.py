"""Giải thích mô hình XGBoost trong kiến trúc Hybrid (Feature Importance & SHAP).

Lưu ý khoa học: SHAP phản ánh đóng góp dự báo của đặc trưng trong mô hình (correlation/attribution),
KHÔNG diễn giải thành quan hệ nhân quả trực tiếp.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd

from .hybrid_model import HybridLRXGBModel


@dataclass
class ExplainabilityResult:
    feature_importance_df: pd.DataFrame
    shap_values: np.ndarray | None
    shap_base_value: float | None
    shap_mean_abs_df: pd.DataFrame
    x_eval: pd.DataFrame
    shap_available: bool
    shap_message: str


def compute_explainability(
    model: HybridLRXGBModel,
    x_data: pd.DataFrame,
) -> ExplainabilityResult:
    """Tính XGBoost Feature Importance và giá trị SHAP (TreeExplainer) an toàn."""
    if not model.is_fitted_ or model.xgb_model is None:
        raise RuntimeError("Mô hình chưa được huấn luyện.")

    cols = list(model.feature_cols_)
    x_eval = x_data.reindex(columns=cols).astype(float).copy()

    # 1. XGBoost Gain / Weight Feature Importance
    importances = model.xgb_model.feature_importances_
    fi_df = (
        pd.DataFrame({"Đặc trưng": cols, "Độ quan trọng (XGBoost)": importances})
        .sort_values("Độ quan trọng (XGBoost)", ascending=False)
        .reset_index(drop=True)
    )

    # 2. SHAP TreeExplainer
    shap_vals = None
    base_val = None
    shap_df = pd.DataFrame(columns=["Đặc trưng", "SHAP |mean|"])
    shap_ok = False
    msg = ""
    try:
        import shap

        explainer = shap.TreeExplainer(model.xgb_model)
        sv = explainer.shap_values(x_eval)
        sv = np.asarray(sv, dtype=float)
        if sv.ndim == 2 and sv.shape[1] == len(cols):
            shap_vals = sv
            ev = explainer.expected_value
            base_val = float(ev[0]) if isinstance(ev, (list, np.ndarray)) else float(ev)
            mean_abs = np.mean(np.abs(sv), axis=0)
            shap_df = (
                pd.DataFrame({"Đặc trưng": cols, "SHAP |mean|": mean_abs})
                .sort_values("SHAP |mean|", ascending=False)
                .reset_index(drop=True)
            )
            shap_ok = True
            msg = "Đã tính thành công giá trị SHAP bằng TreeExplainer (trên phần dư e_t)."
        else:
            msg = f"Kích thước ma trận SHAP không khớp ({sv.shape})."
    except Exception as exc:
        msg = f"Không thể tính SHAP trong môi trường hiện tại: {exc}"

    return ExplainabilityResult(
        feature_importance_df=fi_df,
        shap_values=shap_vals,
        shap_base_value=base_val,
        shap_mean_abs_df=shap_df,
        x_eval=x_eval,
        shap_available=shap_ok,
        shap_message=msg,
    )


def analyze_group_contributions(shap_mean_abs_df: pd.DataFrame) -> pd.DataFrame:
    """Tổng hợp tỷ trọng đóng góp SHAP theo nhóm biến (Thời tiết, Độ trễ, Thời gian, Ngày tương đương)."""
    if shap_mean_abs_df.empty:
        return pd.DataFrame(columns=["Nhóm đặc trưng", "Tổng SHAP |mean|", "Tỷ trọng (%)"])

    def _group(feat: str) -> str:
        if feat in ("Nhiệt độ TB", "Độ ẩm", "Lượng mưa"):
            return "Thời tiết"
        if "Suất" in feat or "Độ lệch" in feat or "t-2" in feat or "t-12" in feat:
            return "Biến độ trễ (Lag/Rolling)"
        if "ước 14" in feat:
            return "Số ước ngày 14"
        if "Ngay" in feat or "So_Ngay" in feat:
            return "Ngày tương đương"
        return "Thời gian & Mùa vụ"

    tmp = shap_mean_abs_df.copy()
    tmp["Nhóm đặc trưng"] = tmp["Đặc trưng"].map(_group)
    grp = tmp.groupby("Nhóm đặc trưng", as_index=False)["SHAP |mean|"].sum()
    grp = grp.rename(columns={"SHAP |mean|": "Tổng SHAP |mean|"})
    total = grp["Tổng SHAP |mean|"].sum()
    grp["Tỷ trọng (%)"] = (grp["Tổng SHAP |mean|"] / total * 100.0) if total > 0 else 0.0
    return grp.sort_values("Tỷ trọng (%)", ascending=False).reset_index(drop=True)


def analyze_worst_error_months(detail_df: pd.DataFrame, top_n: int = 5) -> pd.DataFrame:
    """Phân tích các tháng có sai số dự báo lớn nhất."""
    if detail_df.empty or "APE (%)" not in detail_df.columns:
        return pd.DataFrame()
    cols = [
        c
        for c in [
            "Kỳ dự báo",
            "Giai đoạn",
            "Thực tế (kWh)",
            "Dự báo (kWh)",
            "Sai số (kWh)",
            "Sai số (%)",
            "APE (%)",
            "Ngày tương đương",
            "Nguồn thời tiết",
        ]
        if c in detail_df.columns
    ]
    return detail_df.sort_values("APE (%)", ascending=False).head(top_n)[cols].reset_index(drop=True)
