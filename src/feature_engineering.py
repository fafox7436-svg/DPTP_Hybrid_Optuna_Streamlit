"""Xây dựng đặc trưng đầu vào chống rò rỉ dữ liệu tại ngày phát hành 14.

Nguyên tắc cốt lõi:
- Khi dự báo tháng t vào ngày 14 tháng t-1, số chốt gần nhất đã biết là tháng t-2.
- Mọi biến lag & rolling CHỈ được tính từ tập số chốt <= t-2 (không dùng t-1 chưa chốt và tuyệt đối không dùng t).
- Biến thời tiết của tháng đích t:
    1) Ưu tiên bản lưu thời tiết dự báo tại ngày 14 (nếu có).
    2) Chế độ chống rò rỉ nghiêm ngặt (mặc định): dùng trung bình cùng tháng trong lịch sử <= t-2.
    3) Chế độ giả lập (chỉ khi người dùng bật rõ): dùng giá trị thời tiết trong file và gắn nhãn cảnh báo.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .config import (
    COL_ENERGY,
    COL_EQ_DAYS,
    COL_ESTIMATE_14,
    COL_HUMID,
    COL_HUMID_FCST,
    COL_MONTH,
    COL_PLAN_EQ_DAYS,
    COL_RAIN,
    COL_RAIN_FCST,
    COL_TEMP,
    COL_TEMP_FCST,
    COL_YEAR,
    FEATURE_GROUPS,
    HybridConfig,
)
from .equivalent_days import compute_equivalent_days_df


def to_period_index(df: pd.DataFrame) -> pd.PeriodIndex:
    return pd.PeriodIndex.from_fields(
        year=df[COL_YEAR].astype(int),
        month=df[COL_MONTH].astype(int),
        freq="M",
    )


def issue_date_for(target: pd.Period) -> pd.Timestamp:
    """Ngày phát hành dự báo tháng t là ngày 14 tháng t-1."""
    return (target - 1).start_time + pd.Timedelta(days=13)


def add_calendar_and_season_features(
    df: pd.DataFrame,
    holidays_map: dict | None = None,
    holiday_dates: pd.DataFrame | None = None,
    outage_dates_map: dict | None = None,
    k_dict: dict[str, float] | None = None,
) -> pd.DataFrame:
    """Tạo biến thời gian, mùa vụ và cơ cấu ngày tương đương."""
    out = compute_equivalent_days_df(
        df,
        holidays_map=holidays_map,
        holiday_dates=holiday_dates,
        outage_dates_map=outage_dates_map,
        k_dict=k_dict,
    )
    out["Time_Index"] = out[COL_YEAR].astype(int) * 12 + out[COL_MONTH].astype(int)
    out["Mua_Nong"] = out[COL_MONTH].isin([3, 4, 5]).astype(int)
    out["Mua_Mua"] = out[COL_MONTH].isin([6, 7, 8, 9, 10, 11]).astype(int)
    angle = 2.0 * np.pi * out[COL_MONTH].astype(float) / 12.0
    out["Month_Sin"] = np.sin(angle)
    out["Month_Cos"] = np.cos(angle)
    return out


def add_safe_lag_features(
    grid: pd.DataFrame,
    closed_history: pd.DataFrame,
    snapshots: pd.DataFrame | None = None,
    target_col: str = COL_ENERGY,
) -> pd.DataFrame:
    """Tạo các biến lag và tín hiệu ước ngày 14 chỉ từ closed_history (không rò rỉ tương lai).

    `grid` và `closed_history` phải có index là `pd.PeriodIndex(freq='M')`.
    """
    out = grid.copy()
    rates = closed_history[target_col].astype(float) / closed_history.index.days_in_month.astype(float)

    def _lag_rate(lag: int) -> np.ndarray:
        return rates.reindex(out.index - lag).to_numpy(dtype=float)

    r_t2 = _lag_rate(2)
    r_t3 = _lag_rate(3)
    r_t4 = _lag_rate(4)
    r_t12 = _lag_rate(12)

    out["Suất tháng t-2"] = r_t2
    out["Suất cùng kỳ t-12"] = r_t12
    stack3 = np.vstack([r_t2, r_t3, r_t4])
    valid_cnt = np.sum(np.isfinite(stack3), axis=0)
    mean3 = np.full(len(out), np.nan, dtype=float)
    std3 = np.full(len(out), np.nan, dtype=float)
    ok = valid_cnt > 0
    if ok.any():
        mean3[ok] = np.nanmean(stack3[:, ok], axis=0)
        std3[ok] = np.nanstd(stack3[:, ok], axis=0)
    out["Suất TB 3 tháng chốt"] = mean3
    out["Độ lệch chuẩn 3 tháng chốt"] = std3

    if snapshots is not None and not snapshots.empty and COL_ESTIMATE_14 in snapshots.columns:
        issues = pd.DatetimeIndex([issue_date_for(p) for p in out.index])
        est = snapshots[COL_ESTIMATE_14].reindex(issues).to_numpy(dtype=float)
        prev_days = (out.index - 1).days_in_month.to_numpy(dtype=float)
        with np.errstate(all="ignore"):
            out["Tăng trưởng từ số ước 14"] = np.log1p(est / prev_days) - np.log1p(r_t2)
    else:
        out["Tăng trưởng từ số ước 14"] = np.nan
    return out


def resolve_weather_for_target(
    target_row: pd.DataFrame,
    train_history: pd.DataFrame,
    target_period: pd.Period,
    snapshots: pd.DataFrame | None = None,
    weather_mode: str = "strict_historical_avg",
) -> tuple[pd.DataFrame, str]:
    """Xử lý biến thời tiết của tháng đích theo đúng quy tắc chống rò rỉ ngày 14."""
    row = target_row.copy()
    issue = issue_date_for(target_period)
    snap = snapshots.reindex([issue]).iloc[0] if (snapshots is not None and not snapshots.empty) else None

    pairs = [
        (COL_TEMP, COL_TEMP_FCST),
        (COL_HUMID, COL_HUMID_FCST),
        (COL_RAIN, COL_RAIN_FCST),
    ]
    sources: list[str] = []
    for col_name, fcst_col in pairs:
        if col_name not in train_history.columns:
            continue
        snap_val = snap[fcst_col] if (snap is not None and fcst_col in snap.index) else np.nan
        if pd.notna(snap_val):
            row[col_name] = float(snap_val)
            sources.append(f"{col_name}: bản lưu ngày 14")
        elif weather_mode == "simulated_file_weather" and col_name in row.columns and pd.notna(row[col_name].iloc[0]):
            row[col_name] = float(row[col_name].iloc[0])
            sources.append(f"{col_name}: giả lập từ file (chưa xác minh ngày 14)")
        else:
            same_month = train_history.loc[train_history[COL_MONTH] == target_period.month, col_name].dropna()
            if not same_month.empty:
                row[col_name] = float(same_month.mean())
                sources.append(f"{col_name}: TB cùng tháng lịch sử (chống rò rỉ)")
            else:
                overall = train_history[col_name].dropna()
                row[col_name] = float(overall.mean()) if not overall.empty else np.nan
                sources.append(f"{col_name}: TB lịch sử (chống rò rỉ)")

    if snap is not None and COL_PLAN_EQ_DAYS in snap.index and pd.notna(snap[COL_PLAN_EQ_DAYS]):
        row[COL_EQ_DAYS] = float(snap[COL_PLAN_EQ_DAYS])

    return row, "; ".join(sources) if sources else "Không dùng thời tiết"


def get_active_feature_columns(config: HybridConfig, available_cols: list[str]) -> list[str]:
    """Lấy danh sách cột đặc trưng đầu vào cho XGBoost dựa trên cấu hình."""
    if config.selected_features:
        return [c for c in config.selected_features if c in available_cols]

    cols: list[str] = []
    for group_key, enabled in config.feature_groups.items():
        if not enabled:
            continue
        for c in FEATURE_GROUPS.get(group_key, []):
            if c == COL_RAIN and not config.include_rain:
                continue
            if c in ("Month_Sin", "Month_Cos") and not config.include_sin_cos:
                continue
            if c in available_cols and c not in cols:
                cols.append(c)
    return cols
