"""Kiểm định Walk-forward (Expanding Window) mô phỏng ngày phát hành 14 & Ablation Study.

Thiết kế phân chia theo thời gian (tuyệt đối không chia ngẫu nhiên):
- Khi đủ 60 tháng (chuẩn mục tiêu):
    Tháng 1–35 : Lịch sử ban đầu (Initial Train)
    Tháng 36–47: Validation & Tối ưu Optuna (12 tháng)
    Tháng 48   : Tháng đệm chuyển tiếp (1 tháng, chống rò rỉ t-1 chưa chốt)
    Tháng 49–60: Final Test (12 tháng, khóa tham số trước khi chạy)
- Khi dữ liệu hiện có < 60 tháng (ví dụ 47 tháng từ 01/2023–11/2026):
    Tự động áp dụng phân chia tương xứng: 12 tháng Final Test, 1 tháng đệm, tối đa 12 tháng Validation
    (với 47 tháng: 1–24 lịch sử ban đầu, 25–34 Validation [10 tháng], 35 đệm, 36–47 Final Test [12 tháng]).

Trong MỖI fold dự báo tháng t vào ngày 14 tháng t-1:
- Tập huấn luyện CHỈ gồm số chốt đến hết tháng t-2.
- Linear Regression tách xu hướng được fit LẠI hoàn toàn trên tập huấn luyện <= t-2.
- Phần dư và XGBoost chỉ học từ tập huấn luyện <= t-2.
- Biến lag & thời tiết tháng đích được tính đúng theo thời điểm phát hành ngày 14.
"""
from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd

from .config import COL_ENERGY, COL_EQ_DAYS, COL_MONTH, COL_YEAR, HybridConfig
from .evaluation import compute_metrics, compute_monthly_errors, compute_peak_metrics
from .feature_engineering import (
    add_calendar_and_season_features,
    add_safe_lag_features,
    issue_date_for,
    resolve_weather_for_target,
    get_active_feature_columns,
    to_period_index,
)
from .hybrid_model import HybridLRXGBModel


@dataclass
class TimeSplitPlan:
    total_months: int
    train_init_end_idx: int      # 0-based inclusive index
    val_start_idx: int           # 0-based inclusive
    val_end_idx: int             # 0-based inclusive
    buffer_idx: int              # 0-based index of the 1 transition month
    test_start_idx: int          # 0-based inclusive
    test_end_idx: int            # 0-based inclusive
    is_standard_60m: bool

    def summary_dict(self, periods: pd.PeriodIndex) -> dict[str, str]:
        return {
            "Chế độ chia": "Chuẩn 60 tháng (1–35 / 36–47 / 48 / 49–60)" if self.is_standard_60m else f"Thích ứng ({self.total_months} tháng)",
            "Lịch sử ban đầu": f"Tháng 1–{self.train_init_end_idx + 1} ({periods[0]} → {periods[self.train_init_end_idx]})",
            "Validation (Optuna)": f"Tháng {self.val_start_idx + 1}–{self.val_end_idx + 1} ({periods[self.val_start_idx]} → {periods[self.val_end_idx]}) — {self.val_end_idx - self.val_start_idx + 1} tháng",
            "Tháng đệm": f"Tháng {self.buffer_idx + 1} ({periods[self.buffer_idx]})",
            "Final Test (khóa tham số)": f"Tháng {self.test_start_idx + 1}–{self.test_end_idx + 1} ({periods[self.test_start_idx]} → {periods[self.test_end_idx]}) — {self.test_end_idx - self.test_start_idx + 1} tháng",
        }


def compute_time_split_plan(
    total_months: int,
    val_months: int | None = None,
    test_months: int | None = None,
) -> TimeSplitPlan:
    """Tính kế hoạch phân chia theo thời gian (đúng chuẩn 60 tháng hoặc thích ứng khi < 60 tháng)."""
    if total_months < 24:
        raise ValueError(f"Cần tối thiểu 24 tháng dữ liệu để chia Train/Validation/Đệm/Test (hiện có {total_months}).")

    if total_months == 60 and val_months is None and test_months is None:
        return TimeSplitPlan(
            total_months=60,
            train_init_end_idx=34,   # tháng 1..35
            val_start_idx=35,        # tháng 36..47 (12 tháng)
            val_end_idx=46,
            buffer_idx=47,           # tháng 48
            test_start_idx=48,       # tháng 49..60 (12 tháng)
            test_end_idx=59,
            is_standard_60m=True,
        )

    if total_months > 60 and val_months is None and test_months is None:
        t_m = 12
        v_m = 12
    else:
        t_m = test_months if test_months is not None else min(12, max(6, total_months // 4))
        v_m = val_months if val_months is not None else min(12, max(6, (total_months - t_m - 1) // 3))

    # Đảm bảo tập lịch sử ban đầu có ít nhất 14 tháng (để tính lag t-12 khi dự báo t với train <= t-2)
    min_init = 14
    if total_months - t_m - v_m - 1 < min_init:
        avail = total_months - min_init - 1
        t_m = max(3, avail // 2)
        v_m = max(3, avail - t_m)

    test_end = total_months - 1
    test_start = test_end - t_m + 1
    buffer_idx = test_start - 1
    val_end = buffer_idx - 1
    val_start = val_end - v_m + 1
    train_init_end = val_start - 1

    return TimeSplitPlan(
        total_months=total_months,
        train_init_end_idx=train_init_end,
        val_start_idx=val_start,
        val_end_idx=val_end,
        buffer_idx=buffer_idx,
        test_start_idx=test_start,
        test_end_idx=test_end,
        is_standard_60m=(total_months >= 60 and v_m == 12 and t_m == 12),
    )


def prepare_indexed_history(
    df: pd.DataFrame,
    holidays_map: dict | None = None,
    holiday_dates: pd.DataFrame | None = None,
    outage_dates_map: dict | None = None,
    k_dict: dict[str, float] | None = None,
) -> pd.DataFrame:
    """Chuẩn hóa lịch sử theo PeriodIndex tháng và tính đầy đủ cơ cấu ngày tương đương."""
    ordered = df.sort_values([COL_YEAR, COL_MONTH]).reset_index(drop=True).copy()
    feat_df = add_calendar_and_season_features(
        ordered,
        holidays_map=holidays_map,
        holiday_dates=holiday_dates,
        outage_dates_map=outage_dates_map,
        k_dict=k_dict,
    )
    feat_df.index = to_period_index(feat_df)
    return feat_df


def forecast_single_fold(
    prepared_history: pd.DataFrame,
    target_period: pd.Period,
    config: HybridConfig,
    snapshots: pd.DataFrame | None = None,
    target_row_override: pd.DataFrame | None = None,
    target_col: str = COL_ENERGY,
) -> tuple[dict[str, Any], HybridLRXGBModel, pd.DataFrame, pd.DataFrame]:
    """Chạy đúng 1 fold phát hành ngày 14 tháng (target-1) dự báo tháng target.

    Chống rò rỉ tuyệt đối:
    - Chỉ cắt train_raw = prepared_history[index <= target - 2].
    - Lag tính CHỈ từ train_raw.
    - LR trend & XGBoost fit CHỈ trên train_raw.
    """
    issue_dt = issue_date_for(target_period)
    cutoff = target_period - 2
    train_raw = prepared_history.loc[prepared_history.index <= cutoff].copy()
    if cutoff not in train_raw.index or len(train_raw) < 12:
        raise ValueError(
            f"Kỳ {target_period}: cần tối thiểu 12 tháng chốt và phải có tháng {cutoff} tại ngày phát hành {issue_dt.date()}."
        )

    train_feat = add_safe_lag_features(train_raw, train_raw, snapshots=snapshots, target_col=target_col)

    if target_row_override is not None:
        future_raw = target_row_override.copy()
        future_raw.index = pd.PeriodIndex([target_period], freq="M")
    else:
        future_raw = prepared_history.loc[[target_period]].copy()

    future_feat = add_safe_lag_features(future_raw, train_raw, snapshots=snapshots, target_col=target_col)
    future_feat, weather_source = resolve_weather_for_target(
        future_feat,
        train_raw,
        target_period,
        snapshots=snapshots,
        weather_mode=config.weather_mode,
    )

    # Nếu nhánh estimate_14 được bật nhưng không đủ 12 kỳ lịch sử có tín hiệu ước hoặc kỳ hiện tại thiếu ước -> tắt an toàn
    eff_config = HybridConfig.from_dict(config.to_dict())
    if eff_config.feature_groups.get("estimate_14", False):
        sig_col = "Tăng trưởng từ số ước 14"
        if train_feat[sig_col].notna().sum() < 12 or future_feat[sig_col].isna().any():
            eff_config.feature_groups["estimate_14"] = False

    model = HybridLRXGBModel(eff_config)
    model.fit(train_feat, target_col=target_col)
    detail = model.predict_detailed(future_feat)
    coeffs = model.trend_coefficients()

    actual_val = float(prepared_history.at[target_period, target_col]) if (
        target_period in prepared_history.index and pd.notna(prepared_history.at[target_period, target_col])
    ) else np.nan

    row = {
        "Kỳ dự báo": str(target_period),
        COL_YEAR: int(target_period.year),
        COL_MONTH: int(target_period.month),
        "Ngày phát hành": issue_dt.date().isoformat(),
        "Tháng chốt cuối": str(cutoff),
        "Số tháng học": int(len(train_feat)),
        "Ngày tương đương": float(detail.scale_days[0]),
        "Xu hướng (z_trend)": float(detail.trend_pred[0]),
        "Phần dư XGB (e_hat)": float(detail.residual_pred[0]),
        "Hệ số β0": coeffs["beta0"],
        "Hệ số β1": coeffs["beta1"],
        "Thực tế (kWh)": actual_val,
        "Dự báo (kWh)": float(detail.y_pred[0]),
        "Nguồn thời tiết": weather_source,
        "Chế độ kiểm định": (
            "Tái lập chống rò rỉ (ngày 14)"
            if "giả lập" not in weather_source.lower()
            else "Giả lập (dùng thời tiết từ file — chưa xác minh ngày 14)"
        ),
    }
    return row, model, train_feat, future_feat


def run_walk_forward(
    prepared_history: pd.DataFrame,
    config: HybridConfig,
    split_plan: TimeSplitPlan,
    stage: str = "all",  # 'validation' | 'test' | 'all'
    snapshots: pd.DataFrame | None = None,
    target_col: str = COL_ENERGY,
) -> tuple[pd.DataFrame, dict[str, dict[str, float]]]:
    """Chạy kiểm định Expanding Window Walk-forward trên Validation, Final Test hoặc cả hai."""
    periods = prepared_history.index
    indices: list[tuple[int, str]] = []
    if stage in ("validation", "all"):
        indices.extend((i, "Validation") for i in range(split_plan.val_start_idx, split_plan.val_end_idx + 1))
    if stage == "all":
        indices.append((split_plan.buffer_idx, "Tháng đệm"))
    if stage in ("test", "all"):
        indices.extend((i, "Final Test") for i in range(split_plan.test_start_idx, split_plan.test_end_idx + 1))

    rows = []
    for idx, stage_label in indices:
        target = periods[idx]
        row, _, _, _ = forecast_single_fold(
            prepared_history, target, config, snapshots=snapshots, target_col=target_col
        )
        row["Giai đoạn"] = stage_label
        rows.append(row)

    detail_df = compute_monthly_errors(pd.DataFrame(rows))
    stage_metrics: dict[str, dict[str, float]] = {}
    for st_name in ["Validation", "Final Test"]:
        sub = detail_df[detail_df["Giai đoạn"] == st_name]
        if not sub.empty:
            stage_metrics[st_name] = compute_metrics(sub["Thực tế (kWh)"], sub["Dự báo (kWh)"])
    non_buf = detail_df[detail_df["Giai đoạn"] != "Tháng đệm"]
    if not non_buf.empty and stage == "all":
        stage_metrics["Tổng (Val + Test)"] = compute_metrics(non_buf["Thực tế (kWh)"], non_buf["Dự báo (kWh)"])
    return detail_df, stage_metrics


def run_baseline_walk_forward(
    prepared_history: pd.DataFrame,
    base_config: HybridConfig,
    split_plan: TimeSplitPlan,
    baseline_type: str,  # "naive_seasonal" | "pure_lr" | "random_forest"
    stage: str = "test",
    snapshots: pd.DataFrame | None = None,
    target_col: str = COL_ENERGY,
) -> tuple[pd.DataFrame, dict[str, float], dict[str, object]]:
    """Chạy mô hình đối chứng ngoài (NaiveSeasonal, Pure LR, Random Forest – Li et al., 2025) trên cùng lịch Walk-forward."""
    from sklearn.ensemble import RandomForestRegressor
    from sklearn.linear_model import LinearRegression

    periods = prepared_history.index
    indices: list[tuple[int, str]] = []
    if stage in ("validation", "all"):
        indices.extend((i, "Validation") for i in range(split_plan.val_start_idx, split_plan.val_end_idx + 1))
    if stage in ("test", "all"):
        indices.extend((i, "Final Test") for i in range(split_plan.test_start_idx, split_plan.test_end_idx + 1))

    rows = []
    for idx, stage_label in indices:
        target = periods[idx]
        cutoff = target - 2
        train_raw = prepared_history.loc[prepared_history.index <= cutoff].copy()
        actual_val = float(prepared_history.loc[target, target_col])
        d_target = float(prepared_history.loc[target, COL_EQ_DAYS]) if COL_EQ_DAYS in prepared_history.columns else 1.0

        if baseline_type == "naive_seasonal":
            prev_yr = target - 12
            if prev_yr in train_raw.index:
                y_prev = float(train_raw.loc[prev_yr, target_col])
                if base_config.use_equivalent_days and COL_EQ_DAYS in train_raw.columns:
                    d_prev = float(train_raw.loc[prev_yr, COL_EQ_DAYS])
                    y_pred = (y_prev / d_prev) * d_target if d_prev > 0 else y_prev
                else:
                    y_pred = y_prev
            else:
                y_pred = float(train_raw[target_col].iloc[-1])

        elif baseline_type == "pure_lr":
            tmp_model = HybridLRXGBModel(base_config)
            d_train = tmp_model._scale_days(train_raw)
            z_train = tmp_model.transform_target(train_raw[target_col].to_numpy(dtype=float), d_train)
            t_train = tmp_model._time_vector(train_raw)
            lr = LinearRegression().fit(t_train, z_train)
            t_fut = tmp_model._time_vector(prepared_history.loc[[target]])
            z_hat = lr.predict(t_fut)
            d_fut = tmp_model._scale_days(prepared_history.loc[[target]])
            y_pred = float(tmp_model.inverse_transform(z_hat, d_fut)[0])

        elif baseline_type == "random_forest":
            train_feat = add_safe_lag_features(train_raw, train_raw, snapshots=snapshots, target_col=target_col)
            future_raw = prepared_history.loc[[target]].copy()
            future_raw, _ = resolve_weather_for_target(future_raw, train_raw, target, snapshots=snapshots, weather_mode=base_config.weather_mode)
            future_feat = add_safe_lag_features(future_raw, train_raw, snapshots=snapshots, target_col=target_col)
            feat_cols = get_active_feature_columns(base_config, list(train_feat.columns))
            X_tr = train_feat[feat_cols].apply(pd.to_numeric, errors="coerce")
            med = X_tr.median().fillna(0.0)
            X_tr = X_tr.fillna(med)
            y_tr = train_feat[target_col].to_numpy(dtype=float)
            X_fut = future_feat[feat_cols].apply(pd.to_numeric, errors="coerce").fillna(med)
            rf = RandomForestRegressor(n_estimators=80, max_depth=6, random_state=42, n_jobs=1)
            rf.fit(X_tr, y_tr)
            y_pred = max(0.0, float(rf.predict(X_fut)[0]))
        else:
            raise ValueError(f"baseline_type không hợp lệ: {baseline_type}")

        rows.append(
            {
                "Kỳ dự báo": str(target),
                "Giai đoạn": stage_label,
                "Thực tế (kWh)": actual_val,
                "Dự báo (kWh)": y_pred,
            }
        )

    detail_df = compute_monthly_errors(pd.DataFrame(rows))
    metrics = compute_metrics(detail_df["Thực tế (kWh)"], detail_df["Dự báo (kWh)"])
    peak = compute_peak_metrics(detail_df)
    return detail_df, metrics, peak


def run_ablation_study(
    prepared_history: pd.DataFrame,
    base_config: HybridConfig,
    split_plan: TimeSplitPlan,
    stage: str = "test",
    snapshots: pd.DataFrame | None = None,
    target_col: str = COL_ENERGY,
) -> pd.DataFrame:
    """Chạy Ablation Study và các mô hình đối chứng (NaiveSeasonal, Pure LR, Random Forest – Li et al., 2025) trên CÙNG tập kiểm tra."""
    variants: list[tuple[str, dict[str, Any]]] = [
        ("1. Full Hybrid (Chuẩn hóa D + Log + Trend + Lag + Thời tiết)", {}),
        ("2. Không chuẩn hóa Ngày tương đương (D_t = 1)", {"use_equivalent_days": False}),
        ("3. Không biến đổi Logarithm", {"use_log_transform": False}),
        ("4. Không tách xu hướng Linear Regression (Pure XGBoost)", {"use_linear_trend": False}),
        ("5. Không dùng biến Lag quá khứ", {"drop_group": "lags"}),
        ("6. Không dùng biến Thời tiết", {"drop_group": "weather"}),
    ]
    if base_config.include_rain:
        variants.append(("7. Loại bỏ Lượng mưa", {"include_rain": False}))
    else:
        variants.append(("7. Bổ sung thêm biến Lượng mưa", {"include_rain": True}))

    if snapshots is not None and not snapshots.empty:
        variants.append(("8. Bổ sung tín hiệu Số ước ngày 14", {"add_group": "estimate_14"}))

    m_key = "Final Test" if stage == "test" else "Validation"
    results = []
    for label, mod in variants:
        cfg = HybridConfig.from_dict(base_config.to_dict())
        cfg.selected_features = None
        if "use_equivalent_days" in mod:
            cfg.use_equivalent_days = mod["use_equivalent_days"]
        if "use_log_transform" in mod:
            cfg.use_log_transform = mod["use_log_transform"]
        if "use_linear_trend" in mod:
            cfg.use_linear_trend = mod["use_linear_trend"]
        if "include_rain" in mod:
            cfg.include_rain = mod["include_rain"]
        if "drop_group" in mod:
            cfg.feature_groups[mod["drop_group"]] = False
        if "add_group" in mod:
            cfg.feature_groups[mod["add_group"]] = True

        t0 = time.perf_counter()
        d_sub, st_metrics = run_walk_forward(
            prepared_history, cfg, split_plan, stage=stage, snapshots=snapshots, target_col=target_col
        )
        elapsed = time.perf_counter() - t0
        m = st_metrics[m_key]
        pk = compute_peak_metrics(d_sub)
        results.append(
            {
                "Cấu hình thử nghiệm": label,
                "Tập đánh giá": m_key,
                "WAPE (%)": m["WAPE (%)"],
                "Peak MAPE (%)": pk["Peak MAPE (%)"],
                "MAE (kWh)": m["MAE (kWh)"],
                "RMSE (kWh)": m["RMSE (kWh)"],
                "MAPE (%)": m["MAPE (%)"],
                "Bias (kWh)": m["Bias (kWh)"],
                "R²": m["R²"],
                "Thời gian (s)": round(elapsed, 3),
            }
        )

    # Mô hình đối chứng ngoài (tham chiếu Li et al., 2025 – Energy & Buildings)
    baselines = [
        ("Đối chứng A: NaiveSeasonal (Cùng tháng năm trước)", "naive_seasonal"),
        ("Đối chứng B: Linear Regression thuần (Chỉ xu hướng)", "pure_lr"),
        ("Đối chứng C: Random Forest (n=80, depth=6)", "random_forest"),
    ]
    for b_label, b_type in baselines:
        t0 = time.perf_counter()
        _, bm, bpk = run_baseline_walk_forward(
            prepared_history,
            base_config,
            split_plan,
            baseline_type=b_type,
            stage=stage,
            snapshots=snapshots,
            target_col=target_col,
        )
        elapsed = time.perf_counter() - t0
        results.append(
            {
                "Cấu hình thử nghiệm": b_label,
                "Tập đánh giá": m_key,
                "WAPE (%)": bm["WAPE (%)"],
                "Peak MAPE (%)": bpk["Peak MAPE (%)"],
                "MAE (kWh)": bm["MAE (kWh)"],
                "RMSE (kWh)": bm["RMSE (kWh)"],
                "MAPE (%)": bm["MAPE (%)"],
                "Bias (kWh)": bm["Bias (kWh)"],
                "R²": bm["R²"],
                "Thời gian (s)": round(elapsed, 3),
            }
        )

    df_res = pd.DataFrame(results)
    if not df_res.empty:
        base_wape = df_res.iloc[0]["WAPE (%)"]
        df_res["Chênh lệch WAPE vs Full (%)"] = df_res["WAPE (%)"] - base_wape
    return df_res


def run_t1_revision_comparison(
    prepared_history: pd.DataFrame,
    target_period: pd.Period,
    target_raw_df: pd.DataFrame,
    config: HybridConfig,
    snapshots: pd.DataFrame | None = None,
    k_dict: dict[str, float] | None = None,
    target_col: str = COL_ENERGY,
) -> dict[str, Any]:
    """Đối chiếu bản dự báo chuẩn ngày 14 (chốt t-2) với bản cập nhật đầu tháng (đã chốt t-1) và kiểm chứng sai số tháng t-1.

    Lưu ý chống rò rỉ:
    - Bản chuẩn ngày 14 CHỈ huấn luyện trên dữ liệu <= t-2.
    - Bản cập nhật đầu tháng mở rộng huấn luyện đến <= t-1 (chỉ dùng cho rà soát điều hành, tách biệt khỏi kiểm định ngày 14).
    - Kiểm chứng tháng t-1 dùng đúng mô hình ngày 14 (huấn luyện <= t-3) đối chiếu với thực tế vừa chốt của t-1.
    """
    t_minus_2 = target_period - 2
    t_minus_1 = target_period - 1

    if t_minus_1 not in prepared_history.index:
        raise ValueError(f"Chưa có số liệu thực tế chốt của tháng {t_minus_1} trong dữ liệu lịch sử.")

    hist_t2 = prepared_history.loc[prepared_history.index <= t_minus_2].copy()
    hist_t1 = prepared_history.loc[prepared_history.index <= t_minus_1].copy()
    if len(hist_t2) < 12:
        raise ValueError(f"Cần tối thiểu 12 tháng số chốt đến {t_minus_2} để chạy đối chiếu.")

    # 1. Dự báo chuẩn ngày 14 (chốt t-2)
    feat_t2_target = add_calendar_and_season_features(target_raw_df, k_dict=k_dict)
    feat_t2_target.index = pd.PeriodIndex([target_period], freq="M")
    feat_t2_target = add_safe_lag_features(feat_t2_target, hist_t2, snapshots=snapshots, target_col=target_col)
    train_t2 = add_safe_lag_features(hist_t2, hist_t2, snapshots=snapshots, target_col=target_col)
    model_t2 = HybridLRXGBModel(config).fit(train_t2)
    det_t2 = model_t2.predict_detailed(feat_t2_target)
    y_t2 = float(det_t2.y_pred[0])

    # 2. Dự báo cập nhật đầu tháng (đã chốt t-1)
    feat_t1_target = add_calendar_and_season_features(target_raw_df, k_dict=k_dict)
    feat_t1_target.index = pd.PeriodIndex([target_period], freq="M")
    feat_t1_target = add_safe_lag_features(feat_t1_target, hist_t1, snapshots=snapshots, target_col=target_col)
    train_t1 = add_safe_lag_features(hist_t1, hist_t1, snapshots=snapshots, target_col=target_col)
    model_t1 = HybridLRXGBModel(config).fit(train_t1)
    det_t1 = model_t1.predict_detailed(feat_t1_target)
    y_t1 = float(det_t1.y_pred[0])

    diff_kwh = y_t1 - y_t2
    diff_pct = (diff_kwh / y_t2 * 100.0) if y_t2 > 0 else 0.0

    # 3. Kiểm chứng sai số thực tế tháng t-1 vừa chốt (dùng mốc ngày 14 của tháng t-1, tức huấn luyện <= t-3)
    t1_check: dict[str, Any] | None = None
    hist_t3 = prepared_history.loc[prepared_history.index <= (target_period - 3)]
    if len(hist_t3) >= 12:
        row_t1, _, _, _ = forecast_single_fold(
            prepared_history,
            t_minus_1,
            config,
            snapshots=snapshots,
            target_col=target_col,
        )
        act_t1 = float(row_t1["Thực tế (kWh)"])
        pred_t1 = float(row_t1["Dự báo (kWh)"])
        err_t1_kwh = pred_t1 - act_t1
        err_t1_pct = (err_t1_kwh / act_t1 * 100.0) if act_t1 != 0 else np.nan
        t1_check = {
            "period": str(t_minus_1),
            "actual_kwh": act_t1,
            "pred_day14_kwh": pred_t1,
            "error_kwh": err_t1_kwh,
            "error_pct": err_t1_pct,
        }

    comp_df = pd.DataFrame(
        [
            {
                "Chế độ dự báo": f"Chuẩn ngày 14 (chốt đến {t_minus_2})",
                "Số tháng huấn luyện": len(train_t2),
                "Xu hướng z_trend": round(float(det_t2.trend_pred[0]), 6),
                "Phần dư XGBoost": round(float(det_t2.residual_pred[0]), 6),
                "Dự báo (kWh)": round(y_t2, 0),
                "Dự báo (triệu kWh)": round(y_t2 / 1e6, 3),
            },
            {
                "Chế độ dự báo": f"Cập nhật đầu tháng (đã chốt {t_minus_1})",
                "Số tháng huấn luyện": len(train_t1),
                "Xu hướng z_trend": round(float(det_t1.trend_pred[0]), 6),
                "Phần dư XGBoost": round(float(det_t1.residual_pred[0]), 6),
                "Dự báo (kWh)": round(y_t1, 0),
                "Dự báo (triệu kWh)": round(y_t1 / 1e6, 3),
            },
        ]
    )

    return {
        "model_t1": model_t1,
        "detail_t1": det_t1,
        "feat_t1": feat_t1_target,
        "y_t2_kwh": y_t2,
        "y_t1_kwh": y_t1,
        "diff_kwh": diff_kwh,
        "diff_pct": diff_pct,
        "comparison_df": comp_df,
        "t1_check": t1_check,
        "train_t1_months": len(train_t1),
    }
