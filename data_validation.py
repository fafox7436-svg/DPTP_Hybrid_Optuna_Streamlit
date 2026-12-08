"""Kiểm tra chất lượng dữ liệu Excel đầu vào (thiếu, trùng, gián đoạn, đơn vị, ngoại lệ)."""
from __future__ import annotations

import calendar
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from .config import COL_DAYS, COL_ENERGY, COL_HUMID, COL_MONTH, COL_RAIN, COL_TEMP, COL_YEAR


@dataclass
class ValidationReport:
    is_valid: bool
    errors: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    missing_summary: dict[str, int] = field(default_factory=dict)
    duplicate_months: list[str] = field(default_factory=list)
    missing_months: list[str] = field(default_factory=list)
    outliers: list[dict[str, object]] = field(default_factory=list)
    unit_assessment: str = ""
    total_rows: int = 0
    date_range: str = ""


def validate_electricity_data(
    df: pd.DataFrame,
    require_target: bool = True,
    target_col: str = COL_ENERGY,
) -> ValidationReport:
    """Kiểm định toàn diện chất lượng bộ dữ liệu điện thương phẩm theo tháng."""
    report = ValidationReport(is_valid=True, total_rows=len(df) if df is not None else 0)
    if df is None or df.empty:
        report.is_valid = False
        report.errors.append("Bảng dữ liệu rỗng, không có dòng nào.")
        return report

    required_cols = [COL_YEAR, COL_MONTH]
    if require_target:
        required_cols.append(target_col)
    for col in required_cols:
        if col not in df.columns:
            report.errors.append(f"Thiếu cột bắt buộc: '{col}'.")
    if report.errors:
        report.is_valid = False
        return report

    # Kiểm tra giá trị thiếu trên các cột hiện có
    check_cols = [c for c in [COL_YEAR, COL_MONTH, target_col, COL_DAYS, COL_TEMP, COL_HUMID, COL_RAIN] if c in df.columns]
    for col in check_cols:
        n_null = int(df[col].isna().sum())
        if n_null > 0:
            report.missing_summary[col] = n_null
            if col in [COL_YEAR, COL_MONTH, target_col]:
                report.errors.append(f"Cột '{col}' có {n_null} ô trống hoặc không hợp lệ.")
            else:
                report.warnings.append(f"Cột '{col}' có {n_null} ô trống (cần kiểm tra trước khi huấn luyện).")

    # Kiểm tra định dạng số
    for col in check_cols:
        num = pd.to_numeric(df[col], errors="coerce")
        bad = int((df[col].notna() & num.isna()).sum())
        if bad > 0:
            report.errors.append(f"Cột '{col}' có {bad} giá trị sai định dạng số.")
        if np.isinf(num.dropna().to_numpy(dtype=float)).any():
            report.errors.append(f"Cột '{col}' chứa giá trị vô cực (Inf).")

    if report.errors:
        report.is_valid = False
        return report

    years = pd.to_numeric(df[COL_YEAR], errors="coerce").astype(int)
    months = pd.to_numeric(df[COL_MONTH], errors="coerce").astype(int)

    if not months.between(1, 12).all():
        report.errors.append("Cột 'Tháng' chứa giá trị ngoài khoảng 1–12.")
    if not years.between(1990, 2100).all():
        report.errors.append("Cột 'Năm' chứa giá trị ngoài khoảng hợp lý (1990–2100).")
    if report.errors:
        report.is_valid = False
        return report

    # Kiểm tra tháng trùng & tháng bị thiếu
    periods = pd.PeriodIndex.from_fields(year=years, month=months, freq="M")
    if periods.has_duplicates:
        dups = sorted({str(p) for p in periods[periods.duplicated()]})
        report.duplicate_months = dups
        report.errors.append(f"Phát hiện tháng bị trùng: {', '.join(dups)}.")

    ordered_periods = periods.sort_values()
    report.date_range = f"{ordered_periods[0]} → {ordered_periods[-1]}"
    full_range = pd.period_range(ordered_periods.min(), ordered_periods.max(), freq="M")
    gaps = full_range.difference(ordered_periods)
    if len(gaps) > 0:
        report.missing_months = [str(g) for g in gaps]
        report.errors.append(f"Phát hiện tháng bị thiếu (không liên tục): {', '.join(report.missing_months)}.")

    # Kiểm tra cột Số ngày khớp lịch dương
    if COL_DAYS in df.columns:
        days_num = pd.to_numeric(df[COL_DAYS], errors="coerce")
        for idx, (y, m, d) in enumerate(zip(years, months, days_num)):
            if pd.notna(d):
                expected = calendar.monthrange(int(y), int(m))[1]
                if int(d) != expected:
                    report.errors.append(
                        f"Dòng {idx + 1} ({m:02d}/{y}): Số ngày là {int(d)}, không khớp lịch dương ({expected} ngày)."
                    )

    # Kiểm tra đơn vị & giá trị âm của sản lượng
    if require_target and target_col in df.columns:
        y_vals = pd.to_numeric(df[target_col], errors="coerce").dropna()
        if (y_vals < 0).any():
            report.errors.append(f"Cột '{target_col}' có giá trị âm (không hợp lệ).")
        if (y_vals == 0).any():
            report.warnings.append(f"Cột '{target_col}' có {(y_vals == 0).sum()} tháng bằng 0 (cần lưu ý khi tính MAPE).")
        med = float(y_vals.median()) if len(y_vals) else 0.0
        if med >= 1e7:
            report.unit_assessment = "kWh (phù hợp chuẩn EVNSPC Tây Ninh, quy mô hàng trăm triệu kWh/tháng)"
        elif 1e4 <= med < 1e7:
            report.unit_assessment = "Cảnh báo: Quy mô trung vị ở mức MWh (10⁴–10⁷) — cần xác nhận lại đơn vị kWh!"
            report.warnings.append(report.unit_assessment)
        elif 0 < med < 1e4:
            report.unit_assessment = "Cảnh báo: Quy mô trung vị ở mức triệu kWh (< 10⁴) — có thể lệch đơn vị kWh!"
            report.warnings.append(report.unit_assessment)

        # Phát hiện ngoại lệ bằng IQR trên sản lượng bình quân ngày
        if len(y_vals) >= 12:
            days_arr = np.array([calendar.monthrange(int(y), int(m))[1] for y, m in zip(years, months)], dtype=float)
            daily_rate = pd.to_numeric(df[target_col], errors="coerce").to_numpy(dtype=float) / days_arr
            q1, q3 = np.nanpercentile(daily_rate, [25, 75])
            iqr = q3 - q1
            low, high = q1 - 1.5 * iqr, q3 + 1.5 * iqr
            for p, val, rate in zip(periods, pd.to_numeric(df[target_col], errors="coerce"), daily_rate):
                if rate < low or rate > high:
                    report.outliers.append(
                        {
                            "Kỳ": str(p),
                            "Sản lượng": float(val),
                            "Bình quân ngày": float(rate),
                            "Loại": "Thấp bất thường" if rate < low else "Cao bất thường",
                        }
                    )
            if report.outliers:
                report.warnings.append(
                    f"Phát hiện {len(report.outliers)} tháng có sản lượng bình quân ngày nằm ngoài ngưỡng IQR (có thể do tháng Tết)."
                )

    # Kiểm tra miền giá trị thời tiết
    if COL_TEMP in df.columns:
        t = pd.to_numeric(df[COL_TEMP], errors="coerce").dropna()
        if not t.empty and not t.between(-20, 55).all():
            report.errors.append("Cột 'Nhiệt độ TB' có giá trị ngoài khoảng hợp lý (−20°C đến 55°C).")
    if COL_HUMID in df.columns:
        h = pd.to_numeric(df[COL_HUMID], errors="coerce").dropna()
        if not h.empty and not h.between(0, 100).all():
            report.errors.append("Cột 'Độ ẩm' có giá trị ngoài khoảng 0–100%.")
    if COL_RAIN in df.columns:
        r = pd.to_numeric(df[COL_RAIN], errors="coerce").dropna()
        if not r.empty and (r < 0).any():
            report.errors.append("Cột 'Lượng mưa' có giá trị âm.")

    report.is_valid = len(report.errors) == 0
    return report
