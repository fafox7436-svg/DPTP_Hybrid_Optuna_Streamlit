"""Lõi mô hình Hybrid Linear Regression – XGBoost (7 bước chuẩn hóa, chống rò rỉ dữ liệu).

Cấu trúc chuẩn:
    Bước 1: r_t = Y_t / D_t                  (chuẩn hóa theo ngày tương đương, nếu bật)
    Bước 2: z_t = ln(1 + r_t)                (biến đổi Logarithm, nếu bật)
    Bước 3: T_t = β0 + β1 * t                (Linear Regression tách xu hướng CHỈ trên tập Train)
    Bước 4: e_t = z_t - T_t                  (phần dư CHỈ tính trên tập Train)
    Bước 5: e_hat_t = XGBoost(X_t, θ)        (XGBoost học thành phần phi tuyến của phần dư)
    Bước 6: z_hat_t = T_hat_t + e_hat_t      (kết hợp dự báo)
    Bước 7: Y_hat_t = max(0, D_t * [exp(z_hat_t) - 1])  (hoàn nguyên về kWh, không cho âm)
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression
from xgboost import XGBRegressor

from .config import COL_DAYS, COL_ENERGY, COL_EQ_DAYS, COL_MONTH, COL_YEAR, DEFAULT_XGB_PARAMS, HybridConfig
from .feature_engineering import get_active_feature_columns


@dataclass
class HybridPredictionDetail:
    y_pred: np.ndarray
    z_pred: np.ndarray
    trend_pred: np.ndarray
    residual_pred: np.ndarray
    scale_days: np.ndarray


class HybridLRXGBModel:
    """Mô hình lai Linear Regression (xu hướng) + XGBoost (phần dư phi tuyến)."""

    def __init__(self, config: HybridConfig | None = None):
        self.config = config or HybridConfig()
        self.trend_model: LinearRegression | None = None
        self.xgb_model: XGBRegressor | None = None
        self.feature_cols_: list[str] = []
        self.train_trend_: np.ndarray | None = None
        self.train_z_: np.ndarray | None = None
        self.train_residual_: np.ndarray | None = None
        self.is_fitted_: bool = False

    @staticmethod
    def _time_vector(df: pd.DataFrame) -> np.ndarray:
        if "Time_Index" in df.columns:
            t = df["Time_Index"].to_numpy(dtype=float)
        else:
            t = (df[COL_YEAR].to_numpy(dtype=float) * 12.0) + df[COL_MONTH].to_numpy(dtype=float)
        return t.reshape(-1, 1)

    def _scale_days(self, df: pd.DataFrame) -> np.ndarray:
        if self.config.use_equivalent_days:
            if COL_EQ_DAYS not in df.columns:
                raise ValueError(f"Thiếu cột '{COL_EQ_DAYS}' khi bật chuẩn hóa ngày tương đương.")
            d = df[COL_EQ_DAYS].to_numpy(dtype=float)
        else:
            if COL_DAYS in df.columns:
                d = np.ones(len(df), dtype=float)
            else:
                d = np.ones(len(df), dtype=float)
        if not np.isfinite(d).all() or (d <= 0).any():
            raise ValueError("Số ngày tương đương D_t phải hữu hạn và dương.")
        return d

    def transform_target(self, y: np.ndarray, d: np.ndarray) -> np.ndarray:
        """Bước 1 & 2: Chuẩn hóa theo D_t và biến đổi Logarithm."""
        y_arr = np.asarray(y, dtype=float)
        if not np.isfinite(y_arr).all() or (y_arr < 0).any():
            raise ValueError("Sản lượng Y_t phải hữu hạn và không âm.")
        r = y_arr / d if self.config.use_equivalent_days else y_arr
        return np.log1p(r) if self.config.use_log_transform else r

    def inverse_transform(self, z_hat: np.ndarray, d: np.ndarray) -> np.ndarray:
        """Bước 7: Hoàn nguyên sản lượng về đơn vị gốc (kWh), đảm bảo không âm."""
        z_arr = np.asarray(z_hat, dtype=float)
        if self.config.use_log_transform:
            # Giới hạn tránh tràn số exp()
            z_safe = np.clip(z_arr, -50.0, 50.0)
            r_hat = np.expm1(z_safe)
        else:
            r_hat = z_arr
        y_hat = r_hat * d if self.config.use_equivalent_days else r_hat
        if not np.isfinite(y_hat).all():
            raise ValueError("Giá trị hoàn nguyên sản lượng không hữu hạn.")
        return np.maximum(y_hat, 0.0)

    def fit(self, train_df: pd.DataFrame, target_col: str = COL_ENERGY) -> "HybridLRXGBModel":
        """Huấn luyện Linear Regression và XGBoost chỉ trên tập train_df."""
        if len(train_df) < 6:
            raise ValueError("Tập huấn luyện cần ít nhất 6 tháng dữ liệu.")

        d_train = self._scale_days(train_df)
        y_train = train_df[target_col].to_numpy(dtype=float)
        z_train = self.transform_target(y_train, d_train)

        # Bước 3 & 4: Tách xu hướng tuyến tính CHỈ trên tập Train
        t_train = self._time_vector(train_df)
        if self.config.use_linear_trend:
            self.trend_model = LinearRegression(fit_intercept=self.config.fit_intercept)
            self.trend_model.fit(t_train, z_train)
            trend_train = self.trend_model.predict(t_train)
        else:
            self.trend_model = None
            trend_train = np.zeros_like(z_train)

        residual_train = z_train - trend_train

        # Chọn đặc trưng hợp lệ cho XGBoost
        candidate_cols = get_active_feature_columns(self.config, list(train_df.columns))
        # Loại cột toàn NaN trên tập train (ví dụ tín hiệu ước khi chưa có bản lưu)
        valid_cols = [c for c in candidate_cols if train_df[c].notna().sum() >= 3]
        if not valid_cols:
            valid_cols = [c for c in [COL_MONTH, COL_YEAR] if c in train_df.columns]
        self.feature_cols_ = valid_cols

        x_train = train_df[self.feature_cols_].astype(float)

        # Bước 5: Huấn luyện XGBoost trên phần dư của tập Train
        params: dict[str, Any] = {**DEFAULT_XGB_PARAMS, **(self.config.xgb_params or {})}
        params["random_state"] = int(self.config.seed)
        params["n_jobs"] = 1
        params["objective"] = "reg:squarederror"

        self.xgb_model = XGBRegressor(**params)
        self.xgb_model.fit(x_train, residual_train)

        self.train_z_ = z_train
        self.train_trend_ = trend_train
        self.train_residual_ = residual_train
        self.is_fitted_ = True
        return self

    def predict_detailed(self, future_df: pd.DataFrame) -> HybridPredictionDetail:
        """Dự báo và trả về đầy đủ thành phần xu hướng, phần dư và sản lượng hoàn nguyên."""
        if not self.is_fitted_ or self.xgb_model is None:
            raise RuntimeError("Mô hình chưa được huấn luyện. Hãy gọi fit() trước.")

        d_future = self._scale_days(future_df)
        t_future = self._time_vector(future_df)
        if self.config.use_linear_trend and self.trend_model is not None:
            trend_pred = self.trend_model.predict(t_future)
        else:
            trend_pred = np.zeros(len(future_df), dtype=float)

        x_future = future_df.reindex(columns=self.feature_cols_).astype(float)
        residual_pred = self.xgb_model.predict(x_future)

        # Bước 6 & 7
        z_pred = trend_pred + residual_pred
        y_pred = self.inverse_transform(z_pred, d_future)
        return HybridPredictionDetail(
            y_pred=y_pred,
            z_pred=z_pred,
            trend_pred=trend_pred,
            residual_pred=residual_pred,
            scale_days=d_future,
        )

    def predict(self, future_df: pd.DataFrame) -> np.ndarray:
        return self.predict_detailed(future_df).y_pred

    def trend_coefficients(self) -> dict[str, float]:
        if self.trend_model is None:
            return {"beta0": 0.0, "beta1": 0.0}
        return {
            "beta0": float(self.trend_model.intercept_),
            "beta1": float(self.trend_model.coef_[0]),
        }
