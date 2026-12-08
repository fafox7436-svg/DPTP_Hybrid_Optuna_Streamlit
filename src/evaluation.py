"""Tính toán 7 chỉ số đánh giá dự báo bắt buộc và bảng sai số chi tiết từng tháng."""
from __future__ import annotations

import numpy as np
import pandas as pd

METRIC_DEFINITIONS: list[dict[str, str]] = [
    {
        "Chỉ số": "WAPE (%)",
        "Công thức": "Σ|Y_thực - Y_dự_báo| / Σ|Y_thực| × 100%",
        "Ý nghĩa": "Chỉ số CHÍNH để chọn mô hình và tối ưu Optuna; đo sai số tuyệt đối có trọng số trên tổng sản lượng (kWh).",
    },
    {
        "Chỉ số": "MAE (kWh)",
        "Công thức": "(1/n) Σ|Y_thực - Y_dự_báo|",
        "Ý nghĩa": "Sai số tuyệt đối trung bình mỗi tháng theo đúng đơn vị kWh.",
    },
    {
        "Chỉ số": "RMSE (kWh)",
        "Công thức": "√[(1/n) Σ(Y_thực - Y_dự_báo)²]",
        "Ý nghĩa": "Phạt nặng các tháng sai lệch lớn; dùng để phát hiện tháng bất thường.",
    },
    {
        "Chỉ số": "MAPE (%)",
        "Công thức": "(1/n_nz) Σ(|Y_thực - Y_dự_báo| / |Y_thực|) × 100% (lọc Y_thực ≠ 0)",
        "Ý nghĩa": "Sai số phần trăm tuyệt đối trung bình, có xử lý an toàn trường hợp thực tế bằng 0.",
    },
    {
        "Chỉ số": "sMAPE (%)",
        "Công thức": "(200/n) Σ(|Y_thực - Y_dự_báo| / (|Y_thực| + |Y_dự_báo|))",
        "Ý nghĩa": "Sai số phần trăm đối xứng, giảm thiên lệch khi giá trị thực nhỏ.",
    },
    {
        "Chỉ số": "Bias (kWh)",
        "Công thức": "(1/n) Σ(Y_dự_báo - Y_thực)",
        "Ý nghĩa": "Đo độ thiên lệch hệ thống: > 0 là dự báo cao hơn thực tế, < 0 là dự báo thấp hơn thực tế.",
    },
    {
        "Chỉ số": "R²",
        "Công thức": "1 - Σ(Y_thực - Y_dự_báo)² / Σ(Y_thực - Ȳ_thực)²",
        "Ý nghĩa": "Tỷ lệ phương sai giải thích được (chỉ tham khảo bổ trợ, không dùng làm tiêu chí duy nhất).",
    },
]


def compute_metrics(actual: np.ndarray | pd.Series, predicted: np.ndarray | pd.Series) -> dict[str, float]:
    """Tính đầy đủ 7 chỉ số đánh giá trên sản lượng thực tế (kWh) sau hoàn nguyên."""
    y_true = np.asarray(actual, dtype=float)
    y_pred = np.asarray(predicted, dtype=float)
    mask = np.isfinite(y_true) & np.isfinite(y_pred)
    y_true = y_true[mask]
    y_pred = y_pred[mask]

    n = len(y_true)
    if n == 0:
        return {
            "Số kỳ": 0,
            "WAPE (%)": np.nan,
            "MAE (kWh)": np.nan,
            "RMSE (kWh)": np.nan,
            "MAPE (%)": np.nan,
            "Số kỳ MAPE": 0,
            "sMAPE (%)": np.nan,
            "Bias (kWh)": np.nan,
            "Bias (%)": np.nan,
            "R²": np.nan,
        }

    errors = y_pred - y_true
    abs_err = np.abs(errors)
    total_actual = np.abs(y_true).sum()

    wape = float(100.0 * abs_err.sum() / total_actual) if total_actual > 0 else np.nan
    mae = float(abs_err.mean())
    rmse = float(np.sqrt(np.mean(errors ** 2)))

    nonzero = y_true != 0
    mape = float(100.0 * np.mean(abs_err[nonzero] / np.abs(y_true[nonzero]))) if nonzero.any() else np.nan

    denom = np.abs(y_true) + np.abs(y_pred)
    smape_terms = np.divide(abs_err, denom, out=np.zeros_like(abs_err), where=denom > 0)
    smape = float(200.0 * np.mean(smape_terms))

    bias = float(errors.mean())
    bias_pct = float(100.0 * errors.sum() / total_actual) if total_actual > 0 else np.nan

    ss_tot = float(np.sum((y_true - y_true.mean()) ** 2))
    r2 = float(1.0 - np.sum(errors ** 2) / ss_tot) if ss_tot > 0 else np.nan

    return {
        "Số kỳ": int(n),
        "WAPE (%)": wape,
        "MAE (kWh)": mae,
        "RMSE (kWh)": rmse,
        "MAPE (%)": mape,
        "Số kỳ MAPE": int(nonzero.sum()),
        "sMAPE (%)": smape,
        "Bias (kWh)": bias,
        "Bias (%)": bias_pct,
        "R²": r2,
    }


def compute_monthly_errors(detail_df: pd.DataFrame) -> pd.DataFrame:
    """Tạo bảng sai số chi tiết từng tháng từ kết quả kiểm định."""
    out = detail_df.copy()
    actual = out["Thực tế (kWh)"].astype(float)
    pred = out["Dự báo (kWh)"].astype(float)
    out["Sai số (kWh)"] = pred - actual
    out["Sai số tuyệt đối (kWh)"] = (pred - actual).abs()
    out["Sai số (%)"] = np.where(actual != 0, (pred - actual) / actual * 100.0, np.nan)
    out["APE (%)"] = np.where(actual != 0, (pred - actual).abs() / actual.abs() * 100.0, np.nan)
    return out
