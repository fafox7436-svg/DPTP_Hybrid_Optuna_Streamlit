"""Toàn bộ hệ thống đồ thị Plotly bằng dữ liệu thật (Optuna, Đánh giá, EDA, SHAP, Ablation, Drift, Orange)."""
from __future__ import annotations

import numpy as np
import optuna
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from statsmodels.tsa.stattools import acf, adfuller, kpss, pacf

from .config import COL_ENERGY, COL_EQ_DAYS, COL_HUMID, COL_MONTH, COL_RAIN, COL_TEMP, COL_YEAR

PALETTE = {
    "actual": "#1B365D",
    "hybrid": "#008080",
    "orange": "#D95F02",
    "error_pos": "#D62728",
    "error_neg": "#1F77B4",
    "trend": "#E67E22",
    "muted": "#7F8C8D",
}


def _apply_layout(fig: go.Figure, title: str, x_title: str = "", y_title: str = "", height: int = 420) -> go.Figure:
    fig.update_layout(
        title=title,
        template="plotly_white",
        height=height,
        hovermode="x unified",
        margin=dict(l=20, r=20, t=48, b=30),
        xaxis_title=x_title,
        yaxis_title=y_title,
        legend=dict(orientation="h", yanchor="bottom", y=-0.25, x=0),
    )
    return fig


# =============================================================================
# A. ĐỒ THỊ OPTUNA (7 đồ thị bắt buộc)
# =============================================================================
def plot_optuna_history(trials_df: pd.DataFrame) -> go.Figure:
    fig = go.Figure()
    if trials_df.empty:
        return _apply_layout(fig, "Lịch sử tối ưu Optuna (chưa có dữ liệu)")
    fig.add_scatter(
        x=trials_df["Trial"],
        y=trials_df["WAPE (%)"],
        mode="markers",
        name="WAPE từng Trial (%)",
        marker=dict(color="#4C78A8", size=7, opacity=0.75),
    )
    fig.add_scatter(
        x=trials_df["Trial"],
        y=trials_df["Best WAPE tích lũy (%)"],
        mode="lines",
        name="Best WAPE tích lũy (%)",
        line=dict(color=PALETTE["error_pos"], width=2.5),
    )
    return _apply_layout(fig, "1. Lịch sử tối ưu hóa (Optimization History)", "Trial", "WAPE (%)")


def plot_optuna_param_importance(study: optuna.Study) -> go.Figure:
    fig = go.Figure()
    completed = [t for t in study.trials if t.value is not None]
    if len(completed) < 4:
        return _apply_layout(fig, "2. Độ quan trọng siêu tham số (cần ≥ 4 Trial hoàn thành)")
    try:
        imp = optuna.importance.get_param_importances(study)
        df_imp = pd.DataFrame({"Tham số": list(imp.keys()), "Độ quan trọng": list(imp.values())}).sort_values(
            "Độ quan trọng", ascending=True
        )
        fig.add_bar(x=df_imp["Độ quan trọng"], y=df_imp["Tham số"], orientation="h", marker_color=PALETTE["hybrid"])
    except Exception:
        pass
    return _apply_layout(fig, "2. Độ quan trọng siêu tham số (Hyperparameter Importance)", "Tỷ trọng", "Siêu tham số")


def plot_optuna_slice(trials_df: pd.DataFrame, param_name: str) -> go.Figure:
    fig = go.Figure()
    if trials_df.empty or param_name not in trials_df.columns:
        return _apply_layout(fig, f"3. Slice Plot — {param_name}")
    fig.add_scatter(
        x=trials_df[param_name],
        y=trials_df["WAPE (%)"],
        mode="markers",
        marker=dict(color=trials_df["Trial"], colorscale="Viridis", showscale=True, colorbar=dict(title="Trial"), size=8),
        name=param_name,
    )
    return _apply_layout(fig, f"3. Slice Plot: {param_name} vs WAPE (%)", param_name, "WAPE (%)")


def plot_optuna_contour(trials_df: pd.DataFrame, param_x: str, param_y: str) -> go.Figure:
    fig = go.Figure()
    if trials_df.empty or param_x not in trials_df.columns or param_y not in trials_df.columns:
        return _apply_layout(fig, "4. Contour Plot")
    fig.add_trace(
        go.Contour(
            x=trials_df[param_x],
            y=trials_df[param_y],
            z=trials_df["WAPE (%)"],
            colorscale="Teal_r",
            colorbar=dict(title="WAPE (%)"),
            contours=dict(coloring="heatmap"),
        )
    )
    fig.add_scatter(
        x=trials_df[param_x],
        y=trials_df[param_y],
        mode="markers",
        marker=dict(color="#111111", size=5, opacity=0.6),
        name="Trial",
    )
    return _apply_layout(fig, f"4. Contour Plot: {param_x} × {param_y}", param_x, param_y)


def plot_optuna_parallel(trials_df: pd.DataFrame, param_cols: list[str]) -> go.Figure:
    valid = [c for c in param_cols if c in trials_df.columns]
    if trials_df.empty or not valid:
        return _apply_layout(go.Figure(), "5. Parallel Coordinate Plot")
    dims = [dict(label=c, values=trials_df[c]) for c in valid]
    dims.append(dict(label="WAPE (%)", values=trials_df["WAPE (%)"]))
    fig = go.Figure(
        data=go.Parcoords(
            line=dict(color=trials_df["WAPE (%)"], colorscale="Teal_r", showscale=True, colorbar=dict(title="WAPE (%)")),
            dimensions=dims,
        )
    )
    fig.update_layout(title="5. Parallel Coordinate Plot", height=440, margin=dict(l=40, r=40, t=55, b=20))
    return fig


def plot_optuna_distribution(trials_df: pd.DataFrame) -> go.Figure:
    fig = go.Figure()
    if trials_df.empty:
        return _apply_layout(fig, "6. Phân bố hiệu năng các Trial")
    fig.add_histogram(x=trials_df["WAPE (%)"], nbinsx=20, marker_color=PALETTE["hybrid"], opacity=0.85, name="Số Trial")
    best_v = float(trials_df["WAPE (%)"].min())
    fig.add_vline(x=best_v, line_dash="dash", line_color=PALETTE["error_pos"], annotation_text=f"Best: {best_v:.3f}%")
    return _apply_layout(fig, "6. Phân bố WAPE giữa các Trial (Trial Performance Distribution)", "WAPE (%)", "Số lượng Trial")


def plot_optuna_top10(top10_df: pd.DataFrame) -> go.Figure:
    fig = go.Figure()
    if top10_df.empty:
        return _apply_layout(fig, "7. Top 10 Trial tốt nhất")
    df_s = top10_df.sort_values("WAPE (%)", ascending=False)
    labels = [f"Trial #{int(t)}" for t in df_s["Trial"]]
    fig.add_bar(
        x=df_s["WAPE (%)"],
        y=labels,
        orientation="h",
        marker_color=PALETTE["actual"],
        text=[f"{v:.3f}%" for v in df_s["WAPE (%)"]],
        textposition="outside",
    )
    return _apply_layout(fig, "7. Top 10 Trial có WAPE thấp nhất", "WAPE (%)", "Trial")


# =============================================================================
# B. ĐỒ THỊ ĐÁNH GIÁ DỰ BÁO (9 đồ thị bắt buộc)
# =============================================================================
def plot_actual_vs_predicted(detail_df: pd.DataFrame) -> go.Figure:
    fig = go.Figure()
    if detail_df.empty:
        return _apply_layout(fig, "Thực tế vs Dự báo")
    fig.add_scatter(
        x=detail_df["Kỳ dự báo"],
        y=detail_df["Thực tế (kWh)"] / 1e6,
        mode="lines+markers",
        name="Thực tế chốt (triệu kWh)",
        line=dict(color=PALETTE["actual"], width=3),
    )
    fig.add_scatter(
        x=detail_df["Kỳ dự báo"],
        y=detail_df["Dự báo (kWh)"] / 1e6,
        mode="lines+markers",
        name="Hybrid LR-XGBoost (triệu kWh)",
        line=dict(color=PALETTE["hybrid"], width=2.5, dash="solid"),
        marker=dict(symbol="diamond", size=8),
    )
    return _apply_layout(fig, "1. Thực tế vs Dự báo (Actual vs Predicted)", "Tháng", "Sản lượng (triệu kWh)")


def plot_forecast_error(detail_df: pd.DataFrame) -> go.Figure:
    fig = go.Figure()
    if detail_df.empty:
        return _apply_layout(fig, "2. Sai số dự báo theo tháng")
    errs = detail_df["Sai số (kWh)"] / 1e6
    colors = [PALETTE["error_pos"] if v > 0 else PALETTE["error_neg"] for v in errs]
    fig.add_bar(x=detail_df["Kỳ dự báo"], y=errs, marker_color=colors, name="Sai số (Dự báo − Thực tế)")
    fig.add_hline(y=0, line_color="#111111", line_width=1)
    return _apply_layout(fig, "2. Sai số dự báo từng tháng (Forecast Error)", "Tháng", "Sai lệch (triệu kWh)")


def plot_residual_over_time(detail_df: pd.DataFrame) -> go.Figure:
    fig = go.Figure()
    if detail_df.empty:
        return _apply_layout(fig, "3. Residual Plot theo thời gian")
    fig.add_scatter(
        x=detail_df["Kỳ dự báo"],
        y=detail_df["Sai số (%)"],
        mode="lines+markers",
        name="Sai số tương đối (%)",
        line=dict(color=PALETTE["trend"], width=2),
    )
    fig.add_hline(y=0, line_color="#111111", line_dash="dash")
    return _apply_layout(fig, "3. Biểu đồ phần dư sai số tương đối (Residual Plot)", "Tháng", "Sai số (%)")


def plot_residual_distribution(detail_df: pd.DataFrame) -> go.Figure:
    fig = go.Figure()
    if detail_df.empty:
        return _apply_layout(fig, "4. Phân bố sai số")
    fig.add_histogram(x=detail_df["Sai số (%)"], nbinsx=15, marker_color=PALETTE["actual"], opacity=0.8)
    fig.add_vline(x=0, line_color=PALETTE["error_pos"], line_dash="dash")
    return _apply_layout(fig, "4. Phân bố phần dư (Residual Distribution)", "Sai số (%)", "Tần suất")


def plot_actual_vs_predicted_scatter(detail_df: pd.DataFrame) -> go.Figure:
    fig = go.Figure()
    if detail_df.empty:
        return _apply_layout(fig, "5. Scatter Thực tế vs Dự báo")
    x = detail_df["Thực tế (kWh)"] / 1e6
    y = detail_df["Dự báo (kWh)"] / 1e6
    lo, hi = float(min(x.min(), y.min())), float(max(x.max(), y.max()))
    fig.add_scatter(
        x=x,
        y=y,
        mode="markers",
        text=detail_df["Kỳ dự báo"],
        name="Các tháng",
        marker=dict(color=PALETTE["hybrid"], size=9),
    )
    fig.add_scatter(x=[lo, hi], y=[lo, hi], mode="lines", name="Đường chuẩn y = x", line=dict(color="#555", dash="dash"))
    return _apply_layout(
        fig, "5. Biểu đồ phân tán Thực tế vs Dự báo", "Thực tế (triệu kWh)", "Dự báo (triệu kWh)"
    )


def plot_rolling_wape(detail_df: pd.DataFrame, window: int = 3) -> go.Figure:
    fig = go.Figure()
    if len(detail_df) < window:
        return _apply_layout(fig, f"6. Rolling WAPE ({window} tháng — chưa đủ dữ liệu)")
    ae = detail_df["Sai số tuyệt đối (kWh)"].rolling(window).sum()
    act = detail_df["Thực tế (kWh)"].abs().rolling(window).sum()
    rwape = (ae / act) * 100.0
    fig.add_scatter(
        x=detail_df["Kỳ dự báo"],
        y=rwape,
        mode="lines+markers",
        name=f"Rolling WAPE {window} tháng (%)",
        line=dict(color=PALETTE["error_pos"], width=2.5),
    )
    return _apply_layout(fig, f"6. Rolling WAPE trượt ({window} tháng)", "Tháng", "WAPE (%)")


def plot_monthly_error_distribution(detail_df: pd.DataFrame) -> go.Figure:
    fig = go.Figure()
    if detail_df.empty:
        return _apply_layout(fig, "7. Phân bố sai số theo tháng trong năm")
    fig = px.box(
        detail_df,
        x=COL_MONTH,
        y="APE (%)",
        points="all",
        title="7. Phân bố sai số tuyệt đối APE (%) theo tháng trong năm",
        template="plotly_white",
    )
    fig.update_layout(height=400, xaxis_title="Tháng trong năm", yaxis_title="APE (%)")
    return fig


def plot_forecast_error_heatmap(detail_df: pd.DataFrame) -> go.Figure:
    if detail_df.empty:
        return _apply_layout(go.Figure(), "8. Heatmap sai số dự báo")
    piv = detail_df.pivot_table(index=COL_YEAR, columns=COL_MONTH, values="Sai số (%)", aggfunc="mean").reindex(
        columns=range(1, 13)
    )
    fig = go.Figure(
        go.Heatmap(
            x=list(piv.columns),
            y=[str(y) for y in piv.index],
            z=piv.to_numpy(),
            colorscale="RdBu_r",
            zmid=0,
            colorbar=dict(title="Sai số (%)"),
        )
    )
    return _apply_layout(fig, "8. Heatmap sai số dự báo theo Năm × Tháng (%)", "Tháng", "Năm", height=320)


def plot_conformal_forecast_interval(detail_df: pd.DataFrame, alpha: float = 0.2) -> go.Figure | None:
    """Khoảng dự báo hiệu chỉnh (Conformal) chỉ hiển thị khi có ≥ 12 kỳ kiểm định ngoài mẫu."""
    non_buf = detail_df[detail_df["Giai đoạn"] != "Tháng đệm"] if "Giai đoạn" in detail_df.columns else detail_df
    if len(non_buf) < 12:
        return None
    val_part = non_buf[non_buf["Giai đoạn"] == "Validation"] if "Giai đoạn" in non_buf.columns else non_buf
    ref = val_part if len(val_part) >= 6 else non_buf
    q = float(np.quantile(ref["Sai số tuyệt đối (kWh)"].dropna(), 1.0 - alpha))
    upper = (non_buf["Dự báo (kWh)"] + q) / 1e6
    lower = np.maximum(non_buf["Dự báo (kWh)"] - q, 0.0) / 1e6

    fig = go.Figure()
    fig.add_scatter(
        x=non_buf["Kỳ dự báo"],
        y=upper,
        mode="lines",
        line=dict(width=0),
        showlegend=False,
    )
    fig.add_scatter(
        x=non_buf["Kỳ dự báo"],
        y=lower,
        mode="lines",
        line=dict(width=0),
        fill="tonexty",
        fillcolor="rgba(0, 128, 128, 0.18)",
        name=f"Khoảng tin cậy Conformal {int((1 - alpha) * 100)}%",
    )
    fig.add_scatter(
        x=non_buf["Kỳ dự báo"],
        y=non_buf["Thực tế (kWh)"] / 1e6,
        mode="lines+markers",
        name="Thực tế (triệu kWh)",
        line=dict(color=PALETTE["actual"], width=2.5),
    )
    fig.add_scatter(
        x=non_buf["Kỳ dự báo"],
        y=non_buf["Dự báo (kWh)"] / 1e6,
        mode="lines+markers",
        name="Dự báo (triệu kWh)",
        line=dict(color=PALETTE["hybrid"], width=2),
    )
    return _apply_layout(fig, "9. Khoảng dự báo hiệu chỉnh Conformal (80%)", "Tháng", "Sản lượng (triệu kWh)")


# =============================================================================
# C. ĐỒ THỊ PHÂN TÍCH DỮ LIỆU (EDA — 7 đồ thị + kiểm định ADF/KPSS)
# =============================================================================
def run_stationarity_tests(series: pd.Series) -> pd.DataFrame:
    s = pd.to_numeric(series, errors="coerce").dropna()
    rows = []
    if len(s) >= 12:
        try:
            adf_stat, adf_p, _, _, _, _ = adfuller(s, autolag="AIC")
            rows.append(
                {
                    "Kiểm định": "ADF (Augmented Dickey-Fuller)",
                    "Thống kê": round(float(adf_stat), 4),
                    "p-value": round(float(adf_p), 4),
                    "Kết luận (α=0.05)": "Chuỗi dừng (bác bỏ H0)" if adf_p < 0.05 else "Không dừng (có xu hướng/mùa vụ)",
                }
            )
        except Exception as exc:
            rows.append({"Kiểm định": "ADF", "Thống kê": np.nan, "p-value": np.nan, "Kết luận (α=0.05)": str(exc)})
        try:
            kpss_stat, kpss_p, _, _ = kpss(s, regression="c", nlags="auto")
            rows.append(
                {
                    "Kiểm định": "KPSS (Kwiatkowski-Phillips-Schmidt-Shin)",
                    "Thống kê": round(float(kpss_stat), 4),
                    "p-value": round(float(kpss_p), 4),
                    "Kết luận (α=0.05)": "Không dừng mức (bác bỏ H0)" if kpss_p < 0.05 else "Chuỗi dừng mức",
                }
            )
        except Exception as exc:
            rows.append({"Kiểm định": "KPSS", "Thống kê": np.nan, "p-value": np.nan, "Kết luận (α=0.05)": str(exc)})
    return pd.DataFrame(rows)


def plot_monthly_energy(df: pd.DataFrame) -> go.Figure:
    labels = [f"{int(y)}-{int(m):02d}" for y, m in zip(df[COL_YEAR], df[COL_MONTH])]
    fig = go.Figure()
    fig.add_scatter(
        x=labels,
        y=df[COL_ENERGY] / 1e6,
        mode="lines+markers",
        name="Điện thương phẩm (triệu kWh)",
        line=dict(color=PALETTE["actual"], width=2.5),
    )
    return _apply_layout(fig, "1. Diễn biến sản lượng điện thương phẩm theo tháng", "Tháng", "Triệu kWh")


def plot_year_month_heatmap(df: pd.DataFrame) -> go.Figure:
    piv = df.pivot_table(index=COL_YEAR, columns=COL_MONTH, values=COL_ENERGY, aggfunc="mean").reindex(columns=range(1, 13))
    fig = go.Figure(
        go.Heatmap(
            x=list(piv.columns),
            y=[str(y) for y in piv.index],
            z=piv.to_numpy() / 1e6,
            colorscale="Teal",
            colorbar=dict(title="Triệu kWh"),
        )
    )
    return _apply_layout(fig, "2. Heatmap sản lượng theo Năm × Tháng", "Tháng", "Năm", height=320)


def plot_correlation_heatmap(df: pd.DataFrame) -> go.Figure:
    cand = [c for c in [COL_ENERGY, COL_EQ_DAYS, COL_TEMP, COL_HUMID, COL_RAIN, COL_MONTH, COL_YEAR] if c in df.columns]
    corr = df[cand].corr(method="pearson")
    fig = go.Figure(
        go.Heatmap(
            x=list(corr.columns),
            y=list(corr.index),
            z=corr.to_numpy(),
            colorscale="RdBu_r",
            zmin=-1,
            zmax=1,
            text=np.round(corr.to_numpy(), 2),
            texttemplate="%{text}",
            colorbar=dict(title="Pearson r"),
        )
    )
    return _apply_layout(fig, "3. Heatmap tương quan Pearson giữa các biến", height=440)


def plot_acf_pacf(series: pd.Series, kind: str = "acf", nlags: int = 18) -> go.Figure:
    s = pd.to_numeric(series, errors="coerce").dropna()
    max_lag = min(nlags, max(2, len(s) // 2 - 1))
    vals = acf(s, nlags=max_lag) if kind == "acf" else pacf(s, nlags=max_lag, method="ywm")
    conf = 1.96 / np.sqrt(len(s)) if len(s) > 0 else 0.0
    fig = go.Figure()
    fig.add_bar(x=list(range(len(vals))), y=vals, marker_color=PALETTE["hybrid"], name=kind.upper())
    fig.add_hline(y=conf, line_dash="dash", line_color=PALETTE["error_pos"])
    fig.add_hline(y=-conf, line_dash="dash", line_color=PALETTE["error_pos"])
    title = "4. Tự tương quan (ACF)" if kind == "acf" else "5. Tự tương quan riêng phần (PACF)"
    return _apply_layout(fig, title, "Độ trễ (Lag tháng)", kind.upper(), height=360)


def plot_linear_trend_and_residual(df: pd.DataFrame) -> tuple[go.Figure, go.Figure]:
    """Đồ thị 6 (Linear Trend trên miền z_t) và Đồ thị 7 (Phần dư sau tách xu hướng)."""
    from sklearn.linear_model import LinearRegression

    d = df[COL_EQ_DAYS].to_numpy(dtype=float) if COL_EQ_DAYS in df.columns else np.ones(len(df))
    z = np.log1p(df[COL_ENERGY].to_numpy(dtype=float) / d)
    t = (df[COL_YEAR].to_numpy(dtype=float) * 12.0 + df[COL_MONTH].to_numpy(dtype=float)).reshape(-1, 1)
    lr = LinearRegression().fit(t, z)
    trend = lr.predict(t)
    resid = z - trend
    labels = [f"{int(y)}-{int(m):02d}" for y, m in zip(df[COL_YEAR], df[COL_MONTH])]

    fig_trend = go.Figure()
    fig_trend.add_scatter(x=labels, y=z, mode="lines+markers", name="z_t = ln(1 + Y_t/D_t)", line=dict(color=PALETTE["actual"]))
    fig_trend.add_scatter(x=labels, y=trend, mode="lines", name="Xu hướng tuyến tính T_t", line=dict(color=PALETTE["trend"], width=2.5, dash="dash"))
    _apply_layout(fig_trend, "6. Xu hướng tuyến tính trong miền Logarithm (Linear Trend)", "Tháng", "z_t")

    fig_res = go.Figure()
    fig_res.add_bar(x=labels, y=resid, marker_color=[PALETTE["hybrid"] if v >= 0 else PALETTE["error_neg"] for v in resid], name="Phần dư e_t = z_t − T_t")
    fig_res.add_hline(y=0, line_color="#111")
    _apply_layout(fig_res, "7. Phần dư sau tách xu hướng (Residual e_t)", "Tháng", "e_t")
    return fig_trend, fig_res


# =============================================================================
# D. ĐỒ THỊ GIẢI THÍCH MÔ HÌNH (4 đồ thị bắt buộc)
# =============================================================================
def plot_xgb_feature_importance(fi_df: pd.DataFrame) -> go.Figure:
    df_s = fi_df.sort_values("Độ quan trọng (XGBoost)", ascending=True)
    fig = go.Figure(go.Bar(x=df_s["Độ quan trọng (XGBoost)"], y=df_s["Đặc trưng"], orientation="h", marker_color=PALETTE["actual"]))
    return _apply_layout(fig, "1. XGBoost Feature Importance", "Độ quan trọng", "Đặc trưng")


def plot_shap_bar(shap_mean_df: pd.DataFrame) -> go.Figure:
    df_s = shap_mean_df.sort_values("SHAP |mean|", ascending=True)
    fig = go.Figure(go.Bar(x=df_s["SHAP |mean|"], y=df_s["Đặc trưng"], orientation="h", marker_color=PALETTE["hybrid"]))
    return _apply_layout(fig, "3. SHAP Bar — Trung bình độ lớn đóng góp |SHAP|", "Mean(|SHAP|)", "Đặc trưng")


def plot_shap_summary_beeswarm(shap_values: np.ndarray, x_eval: pd.DataFrame) -> go.Figure:
    fig = go.Figure()
    cols = list(x_eval.columns)
    order = np.argsort(np.mean(np.abs(shap_values), axis=0))
    for idx in order:
        col = cols[idx]
        vals = x_eval[col].to_numpy(dtype=float)
        sv = shap_values[:, idx]
        vmin, vmax = np.nanmin(vals), np.nanmax(vals)
        norm = (vals - vmin) / (vmax - vmin) if vmax > vmin else np.full_like(vals, 0.5)
        fig.add_scatter(
            x=sv,
            y=[col] * len(sv),
            mode="markers",
            name=col,
            showlegend=False,
            marker=dict(color=norm, colorscale="RdBu_r", size=7, opacity=0.85),
            hovertemplate=f"{col}<br>SHAP: %{{x:.4f}}<extra></extra>",
        )
    fig.add_vline(x=0, line_color="#333", line_dash="dash")
    return _apply_layout(fig, "2. SHAP Summary Plot (Phân bố đóng góp theo đặc trưng)", "Giá trị SHAP (trên phần dư e_t)", "Đặc trưng")


def plot_shap_dependence(shap_values: np.ndarray, x_eval: pd.DataFrame, feature_name: str) -> go.Figure:
    fig = go.Figure()
    if feature_name not in x_eval.columns:
        return _apply_layout(fig, f"4. SHAP Dependence — {feature_name}")
    idx = list(x_eval.columns).index(feature_name)
    fig.add_scatter(
        x=x_eval[feature_name],
        y=shap_values[:, idx],
        mode="markers",
        marker=dict(color=PALETTE["hybrid"], size=8, opacity=0.85),
        name=feature_name,
    )
    fig.add_hline(y=0, line_color="#333", line_dash="dash")
    return _apply_layout(fig, f"4. SHAP Dependence Plot: {feature_name}", feature_name, f"SHAP({feature_name})")


# =============================================================================
# E. ABLATION & F. GIÁM SÁT DRIFT & SO SÁNH ORANGE
# =============================================================================
def plot_ablation_wape(ablation_df: pd.DataFrame) -> go.Figure:
    df_s = ablation_df.sort_values("WAPE (%)", ascending=False)
    fig = go.Figure(
        go.Bar(
            x=df_s["WAPE (%)"],
            y=df_s["Cấu hình thử nghiệm"],
            orientation="h",
            marker_color=PALETTE["actual"],
            text=[f"{v:.3f}%" for v in df_s["WAPE (%)"]],
            textposition="outside",
        )
    )
    return _apply_layout(fig, "So sánh WAPE (%) giữa các cấu hình Ablation Study", "WAPE (%)", "Cấu hình", height=420)


def plot_orange_comparison(comp_df: pd.DataFrame, orange_label: str = "Orange") -> tuple[go.Figure, go.Figure]:
    fig_line = go.Figure()
    fig_line.add_scatter(x=comp_df["Kỳ"], y=comp_df["Thực tế (kWh)"] / 1e6, mode="lines+markers", name="Thực tế", line=dict(color=PALETTE["actual"], width=3))
    fig_line.add_scatter(x=comp_df["Kỳ"], y=comp_df["Hybrid (kWh)"] / 1e6, mode="lines+markers", name="Hybrid LR-XGBoost", line=dict(color=PALETTE["hybrid"], width=2.5))
    fig_line.add_scatter(x=comp_df["Kỳ"], y=comp_df["Orange (kWh)"] / 1e6, mode="lines+markers", name=orange_label, line=dict(color=PALETTE["orange"], width=2.2, dash="dash"))
    _apply_layout(fig_line, f"Thực tế vs {orange_label} vs Hybrid LR-XGBoost", "Tháng", "Triệu kWh")

    fig_err = go.Figure()
    fig_err.add_bar(x=comp_df["Kỳ"], y=(comp_df["Hybrid (kWh)"] - comp_df["Thực tế (kWh)"]) / 1e6, name="Sai số Hybrid", marker_color=PALETTE["hybrid"])
    fig_err.add_bar(x=comp_df["Kỳ"], y=(comp_df["Orange (kWh)"] - comp_df["Thực tế (kWh)"]) / 1e6, name=f"Sai số {orange_label}", marker_color=PALETTE["orange"])
    fig_err.add_hline(y=0, line_color="#111")
    fig_err.update_layout(barmode="group")
    _apply_layout(fig_err, f"So sánh sai số từng tháng: Hybrid vs {orange_label}", "Tháng", "Sai lệch (triệu kWh)")
    return fig_line, fig_err
