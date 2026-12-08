"""Tối ưu siêu tham số XGBoost trong mô hình Hybrid bằng Optuna TPE.

Quy tắc bắt buộc:
- Sampler: TPESampler(seed=42).
- Objective: WAPE (%) tính trên sản lượng kWh SAU KHI HOÀN NGUYÊN (không tối ưu trên phần dư hay miền log).
- Validation: Expanding Window Walk-forward CHỈ trên tập Validation (tuyệt đối không chạm Final Test).
- Lưu trữ bền vững: PostgreSQL (Neon/RDBStorage) khi chạy Cloud hoặc SQLite khi chạy cục bộ.
"""
from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Any, Callable

import optuna
import pandas as pd

from .backtesting import TimeSplitPlan, run_walk_forward
from .config import COL_ENERGY, DEFAULT_OPTUNA_SPACE, HybridConfig

optuna.logging.set_verbosity(optuna.logging.WARNING)


@dataclass
class OptunaRunResult:
    study_name: str
    storage_url: str
    best_wape: float
    best_params: dict[str, Any]
    n_trials_total: int
    elapsed_seconds: float
    trials_df: pd.DataFrame
    top10_df: pd.DataFrame
    study: optuna.Study


def build_study_dataframe(study: optuna.Study) -> pd.DataFrame:
    """Chuyển toàn bộ Trial History của Optuna thành DataFrame sạch."""
    rows = []
    for t in study.trials:
        if t.value is None:
            continue
        row: dict[str, Any] = {
            "Trial": int(t.number),
            "WAPE (%)": float(t.value),
            "Trạng thái": t.state.name,
            "Thời lượng (s)": (t.datetime_complete - t.datetime_start).total_seconds()
            if (t.datetime_complete and t.datetime_start)
            else None,
        }
        for k, v in t.params.items():
            row[k] = v
        rows.append(row)
    df = pd.DataFrame(rows)
    if not df.empty:
        df["Best WAPE tích lũy (%)"] = df["WAPE (%)"].cummin()
    return df


def load_existing_study(study_name: str, storage_url: str) -> optuna.Study | None:
    """Tải lại Study đã lưu từ RDBStorage (không cần chạy lại Optuna)."""
    try:
        return optuna.load_study(study_name=study_name, storage=storage_url)
    except Exception:
        return None


def list_saved_studies(storage_url: str) -> list[dict[str, Any]]:
    """Liệt kê tất cả các Optuna Study đã lưu trong cơ sở dữ liệu."""
    try:
        summaries = optuna.study.get_all_study_summaries(storage=storage_url)
        out = []
        for s in summaries:
            out.append(
                {
                    "study_name": s.study_name,
                    "n_trials": s.n_trials,
                    "best_wape": float(s.best_trial.value) if s.best_trial and s.best_trial.value is not None else None,
                    "datetime_start": s.datetime_start.isoformat() if s.datetime_start else "",
                }
            )
        return out
    except Exception:
        return []


def run_optuna_optimization(
    prepared_history: pd.DataFrame,
    base_config: HybridConfig,
    split_plan: TimeSplitPlan,
    study_name: str,
    storage_url: str,
    n_trials: int = 50,
    seed: int = 42,
    search_space: dict[str, tuple[float, float, str]] | None = None,
    snapshots: pd.DataFrame | None = None,
    target_col: str = COL_ENERGY,
    progress_callback: Callable[[int, int, float, float], None] | None = None,
    reset_study: bool = False,
) -> OptunaRunResult:
    """Chạy hoặc tiếp tục tối ưu Optuna TPE trên tập Validation (mục tiêu WAPE kWh)."""
    space = search_space or DEFAULT_OPTUNA_SPACE
    if reset_study:
        try:
            optuna.delete_study(study_name=study_name, storage=storage_url)
        except Exception:
            pass

    sampler = optuna.samplers.TPESampler(seed=int(seed))
    study = optuna.create_study(
        study_name=study_name,
        storage=storage_url,
        direction="minimize",
        sampler=sampler,
        load_if_exists=True,
    )

    t0 = time.perf_counter()
    completed_this_run = 0

    def _objective(trial: optuna.Trial) -> float:
        nonlocal completed_this_run
        params: dict[str, Any] = {}
        for p_name, (low, high, p_type) in space.items():
            if p_type == "int":
                params[p_name] = trial.suggest_int(p_name, int(low), int(high))
            elif p_type == "float_log":
                params[p_name] = trial.suggest_float(p_name, float(low), float(high), log=True)
            else:
                params[p_name] = trial.suggest_float(p_name, float(low), float(high))

        cfg = HybridConfig.from_dict(base_config.to_dict())
        cfg.xgb_params = {**cfg.xgb_params, **params, "random_state": int(seed), "n_jobs": 1}
        cfg.seed = int(seed)

        _, stage_metrics = run_walk_forward(
            prepared_history,
            cfg,
            split_plan,
            stage="validation",
            snapshots=snapshots,
            target_col=target_col,
        )
        wape = float(stage_metrics["Validation"]["WAPE (%)"])
        completed_this_run += 1
        if progress_callback is not None:
            best_so_far = min(wape, float(study.best_value)) if len(study.trials) > 1 and study.best_trial else wape
            progress_callback(completed_this_run, n_trials, wape, best_so_far)
        return wape

    study.optimize(_objective, n_trials=int(n_trials), show_progress_bar=False)
    elapsed = time.perf_counter() - t0

    trials_df = build_study_dataframe(study)
    top10_df = trials_df.sort_values("WAPE (%)", ascending=True).head(10).reset_index(drop=True)

    return OptunaRunResult(
        study_name=study_name,
        storage_url=storage_url,
        best_wape=float(study.best_value),
        best_params=dict(study.best_params),
        n_trials_total=len(study.trials),
        elapsed_seconds=float(elapsed),
        trials_df=trials_df,
        top10_df=top10_df,
        study=study,
    )
