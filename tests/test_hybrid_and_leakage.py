"""Kiểm thử toàn diện lõi Hybrid LR-XGBoost, chống rò rỉ dữ liệu, Optuna, lưu trữ và xuất Excel."""
from __future__ import annotations

import io
from pathlib import Path

import numpy as np
import openpyxl
import pandas as pd
import pytest

from src.auth import verify_password
from src.backtesting import (
    compute_time_split_plan,
    forecast_single_fold,
    prepare_indexed_history,
    run_ablation_study,
    run_walk_forward,
)
from src.config import COL_ENERGY, COL_MONTH, COL_TEMP, COL_YEAR, DEFAULT_K, HybridConfig
from src.data_loader import clean_electricity_df, merge_monthly_update, read_excel_sheet
from src.data_validation import validate_electricity_data
from src.equivalent_days import build_month_calendar, sensitivity_analysis_k
from src.evaluation import compute_metrics
from src.explainability import compute_explainability
from src.exporter import export_full_excel_report, export_full_word_report
from src.hybrid_model import HybridLRXGBModel
from src.model_manager import load_trained_bundle, save_trained_bundle
from src.optuna_optimizer import load_existing_study, run_optuna_optimization
from src.storage import PersistentStore


def _make_synthetic_60m(seed: int = 42) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    periods = pd.period_range("2021-01", periods=60, freq="M")
    t = np.arange(60, dtype=float)
    temp = 27.0 + 1.8 * np.sin(2 * np.pi * (periods.month - 2) / 12.0) + rng.normal(0, 0.3, 60)
    humid = 80.0 + 7.0 * np.sin(2 * np.pi * (periods.month - 6) / 12.0) + rng.normal(0, 1.0, 60)
    rain = np.maximum(0.0, 0.25 + 0.2 * np.sin(2 * np.pi * (periods.month - 6) / 12.0) + rng.normal(0, 0.05, 60))
    energy = (5.0e8 + 4.5e6 * t + 3.0e7 * np.sin(2 * np.pi * periods.month / 12.0) + rng.normal(0, 8e6, 60))
    return pd.DataFrame(
        {
            COL_YEAR: periods.year,
            COL_MONTH: periods.month,
            COL_ENERGY: energy,
            "Số ngày": periods.days_in_month,
            COL_TEMP: temp,
            "Độ ẩm": humid,
            "Lượng mưa": rain,
        }
    )


def test_1_2_hybrid_formula_and_inverse_non_negative():
    """Kiểm tra đúng 7 bước Hybrid (Y/D -> log1p -> LR -> residual -> XGB -> sum -> expm1*D, >= 0)."""
    cfg = HybridConfig(use_equivalent_days=True, use_log_transform=True, use_linear_trend=True)
    model = HybridLRXGBModel(cfg)
    y = np.array([6.0e8, 7.5e8, 8.2e8])
    d = np.array([28.5, 29.2, 30.1])
    z = model.transform_target(y, d)
    assert np.allclose(z, np.log1p(y / d), rtol=1e-12)
    y_back = model.inverse_transform(z, d)
    assert np.allclose(y_back, y, rtol=1e-10)
    # Không cho phép sản lượng âm ngay cả khi z_hat âm
    y_neg = model.inverse_transform(np.array([-5.0, -0.5]), np.array([28.0, 29.0]))
    assert (y_neg >= 0.0).all()


def test_3_4_5_6_data_validation_missing_dup_gap_unit():
    """Kiểm tra phát hiện dữ liệu thiếu, tháng trùng, tháng gián đoạn và cảnh báo sai đơn vị."""
    df = _make_synthetic_60m().iloc[:24].copy()
    assert validate_electricity_data(df).is_valid

    # Thiếu giá trị mục tiêu
    df_miss = df.copy()
    df_miss.loc[2, COL_ENERGY] = np.nan
    r_miss = validate_electricity_data(df_miss)
    assert not r_miss.is_valid
    assert COL_ENERGY in r_miss.missing_summary

    # Tháng trùng
    df_dup = pd.concat([df, df.iloc[[0]]], ignore_index=True)
    r_dup = validate_electricity_data(df_dup)
    assert not r_dup.is_valid
    assert len(r_dup.duplicate_months) == 1

    # Tháng không liên tục
    df_gap = df.drop(index=5).reset_index(drop=True)
    r_gap = validate_electricity_data(df_gap)
    assert not r_gap.is_valid
    assert len(r_gap.missing_months) == 1

    # Sai đơn vị (MWh thay vì kWh -> cảnh báo)
    df_unit = df.copy()
    df_unit[COL_ENERGY] = df_unit[COL_ENERGY] / 1000.0
    r_unit = validate_electricity_data(df_unit)
    assert any("đơn vị" in w.lower() or "mwh" in w.lower() for w in r_unit.warnings)


def test_7_8_strict_anti_leakage_and_safe_lags():
    """Kiểm tra CHỐNG RÒ RỈ TUYỆT ĐỐI: thay đổi dữ liệu tháng t-1 và tháng t không làm đổi dự báo tháng t."""
    df = _make_synthetic_60m()
    prep_a = prepare_indexed_history(df)
    target = pd.Period("2025-06", freq="M")
    cfg = HybridConfig(weather_mode="strict_historical_avg", seed=42)

    row_a, model_a, train_a, future_a = forecast_single_fold(prep_a, target, cfg)

    # Biến đổi cực mạnh dữ liệu tháng t-1 (2025-05) và tháng t (2025-06) cũng như các tháng sau đó
    df_mut = df.copy()
    mask_future = (df_mut[COL_YEAR] == 2025) & (df_mut[COL_MONTH] >= 5)
    df_mut.loc[mask_future, COL_ENERGY] = df_mut.loc[mask_future, COL_ENERGY] * 3.5
    df_mut.loc[mask_future, COL_TEMP] = 45.0
    prep_b = prepare_indexed_history(df_mut)

    row_b, model_b, train_b, future_b = forecast_single_fold(prep_b, target, cfg)

    assert row_a["Tháng chốt cuối"] == "2025-04"
    assert np.isclose(row_a["Dự báo (kWh)"], row_b["Dự báo (kWh)"], rtol=0.0, atol=1e-9)
    assert np.isclose(row_a["Hệ số β1"], row_b["Hệ số β1"], rtol=0.0, atol=1e-12)
    assert future_a["Suất tháng t-2"].iloc[0] == future_b["Suất tháng t-2"].iloc[0]


def test_9_10_11_walk_forward_60m_optuna_and_final_test(tmp_path: Path):
    """Kiểm tra phân chia chuẩn 60 tháng (1-35 / 36-47 / 48 / 49-60), Optuna RDBStorage và Final Test."""
    df = _make_synthetic_60m()
    prep = prepare_indexed_history(df)
    plan = compute_time_split_plan(len(prep))
    assert plan.is_standard_60m
    assert (plan.train_init_end_idx, plan.val_start_idx, plan.val_end_idx, plan.buffer_idx, plan.test_start_idx, plan.test_end_idx) == (
        34, 35, 46, 47, 48, 59
    )

    db_url = f"sqlite:///{(tmp_path / 'test_optuna.db').as_posix()}"
    cfg = HybridConfig(weather_mode="strict_historical_avg", seed=42)

    opt_res = run_optuna_optimization(
        prep, cfg, plan, study_name="unit_test_study", storage_url=db_url, n_trials=4, seed=42, reset_study=True
    )
    assert opt_res.n_trials_total == 4
    assert np.isfinite(opt_res.best_wape) and opt_res.best_wape > 0

    # Nạp lại Study đã lưu mà không chạy lại
    loaded_study = load_existing_study("unit_test_study", db_url)
    assert loaded_study is not None
    assert len(loaded_study.trials) == 4
    assert np.isclose(loaded_study.best_value, opt_res.best_wape)

    # Khóa Best Parameters trước khi chạy Final Test
    locked_cfg = HybridConfig.from_dict(cfg.to_dict())
    locked_cfg.xgb_params = {**locked_cfg.xgb_params, **opt_res.best_params}
    detail_df, stage_metrics = run_walk_forward(prep, locked_cfg, plan, stage="all")
    assert len(detail_df) == 25  # 12 Val + 1 Buffer + 12 Final Test
    assert "Final Test" in stage_metrics
    assert stage_metrics["Final Test"]["Số kỳ"] == 12
    assert np.isfinite(stage_metrics["Final Test"]["WAPE (%)"])


def test_12_13_14_15_16_persistence_export_and_security(tmp_path: Path):
    """Kiểm tra lưu/nạp mô hình sau khởi động lại, xuất Excel 11 sheet, phiên bản dữ liệu và bảo mật."""
    db_url = f"sqlite:///{(tmp_path / 'cloud_sim.db').as_posix()}"
    store1 = PersistentStore(database_url=db_url)
    df = _make_synthetic_60m().iloc[:47].copy()
    tag = store1.save_dataset_version(df, kind="cleaned", filename="test.xlsx", note="Khởi tạo")
    assert tag

    prep = prepare_indexed_history(df)
    cfg = HybridConfig(seed=42)
    model = HybridLRXGBModel(cfg).fit(prep)
    save_trained_bundle(model, cfg, cfg.xgb_params, dataset_version=tag, store=store1, output_dir=tmp_path / "models")

    # Mô phỏng ứng dụng Cloud khởi động lại (tạo PersistentStore mới hoàn toàn từ cùng DB URL)
    store2 = PersistentStore(database_url=db_url)
    df_reloaded, meta = store2.load_dataset_version("cleaned")
    assert df_reloaded is not None and len(df_reloaded) == 47
    m_reloaded, cfg_reloaded, bp_reloaded, run_meta = load_trained_bundle(store=store2, input_dir=tmp_path / "empty")
    assert m_reloaded is not None
    assert np.allclose(model.predict(prep.tail(3)), m_reloaded.predict(prep.tail(3)), rtol=1e-10)
    assert "xgboost" in run_meta.get("library_versions", {})

    # Kiểm tra xuất Excel đủ 11 sheet
    xlsx_bytes = export_full_excel_report(
        raw_data=df, cleaned_data=df, feature_data=prep.reset_index(drop=True), best_params=bp_reloaded
    )
    wb = openpyxl.load_workbook(io.BytesIO(xlsx_bytes))
    expected_sheets = {
        "Raw_Data", "Cleaned_Data", "Feature_Data", "Actual_Predicted", "Monthly_Errors",
        "Metrics", "Walk_Forward", "Optuna_Trials", "Best_Parameters", "Ablation_Results", "SHAP_Results",
    }
    assert expected_sheets.issubset(set(wb.sheetnames))
    # Kiểm tra xuất báo cáo Word (.docx) cho AI phân tích sâu
    docx_bytes = export_full_word_report(cleaned_data=df, hybrid_config=cfg.to_dict(), best_params=bp_reloaded)
    assert len(docx_bytes) > 5000

    # Kiểm tra bảo mật mật khẩu
    assert verify_password("secret123", "secret123")
    assert not verify_password("wrong", "secret123")

    # Kiểm tra ngày Văn hóa VN 24/11 từ năm 2026 (NQ 28/2026/QH16) và phân tích độ nhạy k
    cal_2026_11 = build_month_calendar(2026, 11)
    row_24 = cal_2026_11[cal_2026_11["Ngày"].dt.day == 24].iloc[0]
    assert row_24["Category"] == "Le"
    sens = sensitivity_analysis_k(2026, 11, DEFAULT_K)
    assert not sens.empty

    # Kiểm tra SHAP
    exp = compute_explainability(model, prep)
    assert not exp.feature_importance_df.empty
    assert exp.shap_available

    # Kiểm tra metrics với actual = 0 (MAPE xử lý an toàn)
    m0 = compute_metrics(np.array([0.0, 100.0, 200.0]), np.array([10.0, 110.0, 190.0]))
    assert m0["Số kỳ MAPE"] == 2
    assert np.isfinite(m0["MAPE (%)"])


def test_18_daily_k_inherited_from_v42():
    from datetime import date
    from src.daily_k import infer_period, estimate_k
    assert infer_period("Dien_nhan_T11_2026.xlsx") == (2026, 11)
    days = pd.DataFrame(
        [
            {"Ngày": pd.Timestamp(2026, 10, 1), "Năm": 2026, "Tháng": 10, "Loại": "Thuong", "Cắt điện xác nhận": False, "Giá trị phân tích": 25_000_000.0, "Hợp lệ": True, "Lý do loại": ""},
            {"Ngày": pd.Timestamp(2026, 10, 2), "Năm": 2026, "Tháng": 10, "Loại": "Thuong", "Cắt điện xác nhận": False, "Giá trị phân tích": 25_000_000.0, "Hợp lệ": True, "Lý do loại": ""},
            {"Ngày": pd.Timestamp(2026, 10, 3), "Năm": 2026, "Tháng": 10, "Loại": "T7", "Cắt điện xác nhận": False, "Giá trị phân tích": 23_500_000.0, "Hợp lệ": True, "Lý do loại": ""},
            {"Ngày": pd.Timestamp(2026, 10, 4), "Năm": 2026, "Tháng": 10, "Loại": "CN", "Cắt điện xác nhận": False, "Giá trị phân tích": 19_750_000.0, "Hợp lệ": True, "Lý do loại": ""},
        ]
    )
    detail, overall = estimate_k(days)
    t7_k = float(overall.loc[overall["Mã"] == "T7", "k trung vị"].iloc[0])
    cn_k = float(overall.loc[overall["Mã"] == "CN", "k trung vị"].iloc[0])
    assert abs(t7_k - 0.94) < 1e-6
    assert abs(cn_k - 0.79) < 1e-6


def test_19_daily_k_end_to_end_workbook():
    import io
    from datetime import date
    from openpyxl import Workbook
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
    from src.equivalent_days import build_month_calendar

    wb = Workbook()
    ws_in = wb.active
    ws_in.title = "Dien nhan"
    ws_in.append(["Mã điểm đo", "Tên điểm đo"] + list(range(1, 32)))
    ws_in.append(["M01", "Trạm 110kV Tây Ninh"] + [30_000_000.0] * 31)
    ws_out = wb.create_sheet("Dien giao")
    ws_out.append(["Mã điểm đo", "Tên điểm đo"] + list(range(1, 32)))
    ws_out.append(["G01", "Đường dây giao"] + [5_000_000.0] * 31)
    buf = io.BytesIO()
    wb.save(buf)

    parsed = [read_daily_workbook(buf.getvalue(), "Bao_cao_T10_2026.xlsx")]
    groups, problems = group_channel_candidates(parsed)
    channels, conflicts = resolve_channel_groups(groups)
    assert not conflicts
    assert not describe_scope(channels).empty

    years_seen = sorted({int(key[0]) for key in channels.keys()} | {2026})
    assert years_seen == [2026]
    from src.config import culture_day_rows
    assert len(culture_day_rows([2025, 2026, 2027])) == 2
    recv_sel = common_meter_ids(channels, "nhan")
    deliv_sel = common_meter_ids(channels, "giao")
    daily_df = build_daily_frame(
        channels=channels,
        as_of=date(2026, 10, 14),
        holidays=pd.DataFrame(),
        outages=set(),
        mode="net",
        selected_in=recv_sel,
        selected_out=deliv_sel,
    )
    assert len(daily_df) == 13  # Ngày 1..13 (chống rò rỉ trước ngày 14)
    detail_days, overall_k = estimate_k(daily_df)
    target_cal = build_month_calendar(2026, 11)
    rec_df = recommend_target_k(detail=detail_days, target_calendar=target_cal, holiday_notes=pd.DataFrame(), overall=overall_k)
    assert not rec_df.empty


def test_9_li2025_baselines_peak_metrics_and_weather_scenarios():
    """Kiểm tra 3 cải tiến từ Li et al. (2025): Baselines (NaiveSeasonal/Pure LR/RF), Peak Metrics (PMAPE/PTE), và Gaussian Weather Scenarios."""
    from src.evaluation import compute_peak_metrics
    from src.feature_engineering import add_safe_lag_features, simulate_weather_scenarios

    raw = _make_synthetic_60m(seed=101)
    prep = prepare_indexed_history(raw, k_dict=DEFAULT_K)
    split = compute_time_split_plan(len(prep))
    cfg = HybridConfig()

    # 1. Peak metrics
    detail_df, _ = run_walk_forward(prep, cfg, split, stage="test")
    pk = compute_peak_metrics(detail_df)
    assert np.isfinite(pk["Peak MAPE (%)"]) and pk["Peak MAPE (%)"] >= 0.0
    assert isinstance(pk["Độ lệch tháng đỉnh (tháng)"], int)
    assert pk["Tháng đỉnh thực tế"] != "—"

    # 2. Ablation + External Baselines + timing
    ab_df = run_ablation_study(prep, cfg, split, stage="test")
    labels = ab_df["Cấu hình thử nghiệm"].tolist()
    assert any("NaiveSeasonal" in lb for lb in labels)
    assert any("Linear Regression thuần" in lb for lb in labels)
    assert any("Random Forest" in lb for lb in labels)
    assert "Peak MAPE (%)" in ab_df.columns
    assert "Thời gian (s)" in ab_df.columns

    # 3. Gaussian weather scenarios
    train_feat = add_safe_lag_features(prep.iloc[:-1], prep.iloc[:-1])
    model = HybridLRXGBModel(cfg).fit(train_feat)
    target_feat = add_safe_lag_features(prep.iloc[[-1]], prep.iloc[:-1])
    sc_df, mc = simulate_weather_scenarios(model, target_feat, prep.iloc[:-1], int(prep.index[-1].month), n_sim=50, seed=42)
    assert len(sc_df) == 4
    assert mc["p10_kwh"] <= mc["p50_kwh"] <= mc["p90_kwh"]
    assert mc["min_kwh"] <= mc["p10_kwh"] and mc["p90_kwh"] <= mc["max_kwh"]


def test_10_t1_revision_mode_and_verification():
    """Kiểm tra chế độ cập nhật đầu tháng (đã chốt t-1) đối chiếu với bản chuẩn ngày 14 (t-2) và kiểm chứng tháng t-1."""
    from src.backtesting import run_t1_revision_comparison

    raw = _make_synthetic_60m(seed=77)
    prep = prepare_indexed_history(raw, k_dict=DEFAULT_K)
    # Giả lập đã có số chốt đến tháng 59 (index -2), dự báo tháng 60 (index -1)
    hist_with_t1 = prep.iloc[:-1].copy()
    target_period = prep.index[-1]
    target_row = pd.DataFrame(
        [
            {
                COL_YEAR: target_period.year,
                COL_MONTH: target_period.month,
                COL_TEMP: float(prep.loc[target_period, COL_TEMP]),
                "Độ ẩm": float(prep.loc[target_period, "Độ ẩm"]),
                "Lượng mưa": float(prep.loc[target_period, "Lượng mưa"]),
                "Số ngày cắt điện": 0,
            }
        ]
    )
    res = run_t1_revision_comparison(
        prepared_history=hist_with_t1,
        target_period=target_period,
        target_raw_df=target_row,
        config=HybridConfig(),
        k_dict=DEFAULT_K,
    )
    assert res["y_t2_kwh"] > 0 and res["y_t1_kwh"] > 0
    assert len(res["comparison_df"]) == 2
    assert res["t1_check"] is not None
    assert res["t1_check"]["period"] == str(target_period - 1)
    assert np.isfinite(res["t1_check"]["error_pct"])
