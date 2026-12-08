"""Toàn bộ hệ thống đồ thị Plotly thuần tiếng Việt, sử dụng dữ liệu thật từ ứng dụng."""
from __future__ import annotations

import numpy as np
import optuna
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from statsmodels.tsa.stattools import acf, adfuller, kpss, pacf

from .config import COL_ENERGY, COL_EQ_DAYS, COL_HUMID, COL_MONTH, COL_RAIN, COL_TEMP, COL_YEAR
from .ui_helpers import pretty_label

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
        font=dict(family="Be Vietnam Pro, Segoe UI, Arial, sans-serif", size=13, color="#172F46"),
        height=height,
        hovermode="x unified",
        margin=dict(l=20, r=20, t=48, b=30),
        xaxis_title=x_title,
        yaxis_title=y_title,
        legend=dict(orientation="h", yanchor="bottom", y=-0.25, x=0),
    )
    return fig


# =============================================================================
# A. ĐỒ THỊ OPTUNA (7 đồ thị bắt buộc — thuần tiếng Việt)
# =============================================================================
def plot_optuna_history(trials_df: pd.DataFrame) -> go.Figure:
    fig = go.Figure()
    if trials_df.empty:
        return _apply_layout(fig, "1. Lịch sử hội tụ sai số (chưa có dữ liệu)")
    fig.add_scatter(
        x=trials_df["Trial"],
        y=trials_df["WAPE (%)"],
        mode="markers",
        name="Sai số WAPE từng lần thử (%)",
        marker=dict(color="#4C78A8", size=7, opacity=0.75),
    )
    fig.add_scatter(
        x=trials_df["Trial"],
        y=trials_df["Best WAPE tích lũy (%)"],
        mode="lines",
        name="WAPE tốt nhất tích lũy (%)",
        line=dict(color=PALETTE["error_pos"], width=2.5),
    )
    return _apply_layout(fig, "1. Lịch sử tối ưu hóa sai số qua từng lần thử", "Lần thử", "Sai số WAPE (%)")


def plot_optuna_param_importance(study: optuna.Study) -> go.Figure:
    fig = go.Figure()
    completed = [t for t in study.trials if t.value is not None]
    if len(completed) < 4:
        return _apply_layout(fig, "2. Mức độ ảnh hưởng của siêu tham số (cần ít nhất 4 lần thử)")
    try:
        imp = optuna.importance.get_param_importances(study)
        df_imp = pd.DataFrame(
            {"Tham số": [pretty_label(k) for k in imp.keys()], "Mức ảnh hưởng": list(imp.values())}
        ).sort_values("Mức ảnh hưởng", ascending=True)
        fig.add_bar(x=df_imp["Mức ảnh hưởng"], y=df_imp["Tham số"], orientation="h", marker_color=PALETTE["hybrid"])
    except Exception:
        pass
    return _apply_layout(fig, "2. Mức độ ảnh hưởng của từng siêu tham số", "Tỷ trọng ảnh hưởng", "Siêu tham số")


def plot_optuna_slice(trials_df: pd.DataFrame, param_name: str) -> go.Figure:
    fig = go.Figure()
    label = pretty_label(param_name)
    if trials_df.empty or param_name not in trials_df.columns:
        return _apply_layout(fig, f"3. Biểu đồ phân tán theo tham số — {label}")
    fig.add_scatter(
        x=trials_df[param_name],
        y=trials_df["WAPE (%)"],
        mode="markers",
        marker=dict(
            color=trials_df["Trial"],
            colorscale="Viridis",
            showscale=True,
            colorbar=dict(title="Lần thử"),
            size=8,
        ),
        name=label,
    )
    return _apply_layout(fig, f"3. Mối liên hệ giữa {label} và sai số WAPE (%)", label, "Sai số WAPE (%)")


def plot_optuna_contour(trials_df: pd.DataFrame, param_x: str, param_y: str) -> go.Figure:
    fig = go.Figure()
    lx, ly = pretty_label(param_x), pretty_label(param_y)
    if trials_df.empty or param_x not in trials_df.columns or param_y not in trials_df.columns:
        return _apply_layout(fig, "4. Bản đồ đồng mức theo cặp siêu tham số")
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
        name="Lần thử",
    )
    return _apply_layout(fig, f"4. Bản đồ đồng mức sai số: {lx} và {ly}", lx, ly)


def plot_optuna_parallel(trials_df: pd.DataFrame, param_cols: list[str]) -> go.Figure:
    valid = [c for c in param_cols if c in trials_df.columns]
    if trials_df.empty or not valid:
        return _apply_layout(go.Figure(), "5. Biểu đồ tọa độ song song các tổ hợp tham số")
    dims = [dict(label=pretty_label(c).split(" (")[0], values=trials_df[c]) for c in valid]
    dims.append(dict(label="WAPE (%)", values=trials_df["WAPE (%)"]))
    fig = go.Figure(
        data=go.Parcoords(
            line=dict(color=trials_df["WAPE (%)"], colorscale="Teal_r", showscale=True, colorbar=dict(title="WAPE (%)")),
            dimensions=dims,
        )
    )
    fig.update_layout(title="5. Biểu đồ tọa độ song song các tổ hợp tham số", height=440, margin=dict(l=40, r=40, t=55, b=20))
    return fig


def plot_optuna_distribution(trials_df: pd.DataFrame) -> go.Figure:
    fig = go.Figure()
    if trials_df.empty:
        return _apply_layout(fig, "6. Phân bố sai số giữa các lần thử")
    fig.add_histogram(x=trials_df["WAPE (%)"], nbinsx=20, marker_color=PALETTE["hybrid"], opacity=0.85, name="Số lần thử")
    best_v = float(trials_df["WAPE (%)"].min())
    fig.add_vline(x=best_v, line_dash="dash", line_color=PALETTE["error_pos"], annotation_text=f"Tốt nhất: {best_v:.3f}%")
    return _apply_layout(fig, "6. Phân bố sai số WAPE giữa các lần thử", "Sai số WAPE (%)", "Số lượng lần thử")


def plot_optuna_top10(top10_df: pd.DataFrame) -> go.Figure:
    fig = go.Figure()
    if top10_df.empty:
        return _apply_layout(fig, "7. 10 lần thử có sai số thấp nhất")
    df_s = top10_df.sort_values("WAPE (%)", ascending=False)
    labels = [f"Lần thử #{int(t)}" for t in df_s["Trial"]]
    fig.add_bar(
        x=df_s["WAPE (%)"],
        y=labels,
        orientation="h",
        marker_color=PALETTE["actual"],
        text=[f"{v:.3f}%" for v in df_s["WAPE (%)"]],
        textposition="outside",
    )
    return _apply_layout(fig, "7. 10 lần thử có sai số WAPE thấp nhất", "Sai số WAPE (%)", "Lần thử")


# =============================================================================
# B. ĐỒ THỊ ĐÁNH GIÁ DỰ BÁO (9 đồ thị bắt buộc — thuần tiếng Việt)
# =============================================================================
def plot_actual_vs_predicted(detail_df: pd.DataFrame) -> go.Figure:
    fig = go.Figure()
    if detail_df.empty:
        return _apply_layout(fig, "1. So sánh Thực tế và Dự báo")
    fig.add_scatter(
        x=detail_df["Kỳ dự báo"],
        y=detail_df["Thực tế (kWh)"] / 1e6,
        mode="lines+markers",
        name="Sản lượng thực tế chốt (triệu kWh)",
        line=dict(color=PALETTE["actual"], width=3),
    )
    fig.add_scatter(
        x=detail_df["Kỳ dự báo"],
        y=detail_df["Dự báo (kWh)"] / 1e6,
        mode="lines+markers",
        name="Dự báo mô hình lai (triệu kWh)",
        line=dict(color=PALETTE["hybrid"], width=2.5, dash="solid"),
        marker=dict(symbol="diamond", size=8),
    )
    return _apply_layout(fig, "1. So sánh sản lượng Thực tế và Dự báo", "Tháng", "Sản lượng (triệu kWh)")


def plot_forecast_error(detail_df: pd.DataFrame) -> go.Figure:
    fig = go.Figure()
    if detail_df.empty:
        return _apply_layout(fig, "2. Sai lệch dự báo theo tháng")
    errs = detail_df["Sai số (kWh)"] / 1e6
    colors = [PALETTE["error_pos"] if v > 0 else PALETTE["error_neg"] for v in errs]
    fig.add_bar(x=detail_df["Kỳ dự báo"], y=errs, marker_color=colors, name="Sai lệch (Dự báo − Thực tế)")
    fig.add_hline(y=0, line_color="#111111", line_width=1)
    return _apply_layout(fig, "2. Sai lệch dự báo từng tháng (đỏ: dự báo cao, xanh: dự báo thấp)", "Tháng", "Sai lệch (triệu kWh)")


def plot_residual_over_time(detail_df: pd.DataFrame) -> go.Figure:
    fig = go.Figure()
    if detail_df.empty:
        return _apply_layout(fig, "3. Diễn biến sai số phần trăm theo thời gian")
    fig.add_scatter(
        x=detail_df["Kỳ dự báo"],
        y=detail_df["Sai số (%)"],
        mode="lines+markers",
        name="Sai số phần trăm (%)",
        line=dict(color=PALETTE["trend"], width=2),
    )
    fig.add_hline(y=0, line_color="#111111", line_dash="dash")
    return _apply_layout(fig, "3. Diễn biến sai số phần trăm theo thời gian", "Tháng", "Sai số (%)")


def plot_residual_distribution(detail_df: pd.DataFrame) -> go.Figure:
    fig = go.Figure()
    if detail_df.empty:
        return _apply_layout(fig, "4. Phân bố sai số phần trăm")
    fig.add_histogram(x=detail_df["Sai số (%)"], nbinsx=15, marker_color=PALETTE["actual"], opacity=0.8, name="Số tháng")
    fig.add_vline(x=0, line_color=PALETTE["error_pos"], line_dash="dash")
    return _apply_layout(fig, "4. Phân bố sai số phần trăm quanh mức 0", "Sai số (%)", "Số tháng")


def plot_actual_vs_predicted_scatter(detail_df: pd.DataFrame) -> go.Figure:
    fig = go.Figure()
    if detail_df.empty:
        return _apply_layout(fig, "5. Biểu đồ phân tán Thực tế và Dự báo")
    x = detail_df["Thực tế (kWh)"] / 1e6
    y = detail_df["Dự báo (kWh)"] / 1e6
    lo, hi = float(min(x.min(), y.min())), float(max(x.max(), y.max()))
    fig.add_scatter(
        x=x,
        y=y,
        mode="markers",
        text=detail_df["Kỳ dự báo"],
        name="Các tháng kiểm định",
        marker=dict(color=PALETTE["hybrid"], size=9),
    )
    fig.add_scatter(x=[lo, hi], y=[lo, hi], mode="lines", name="Đường khớp hoàn toàn (y = x)", line=dict(color="#555", dash="dash"))
    return _apply_layout(
        fig, "5. Đối chiếu phân tán Thực tế và Dự báo", "Thực tế (triệu kWh)", "Dự báo (triệu kWh)"
    )


def plot_rolling_wape(detail_df: pd.DataFrame, window: int = 3) -> go.Figure:
    fig = go.Figure()
    if len(detail_df) < window:
        return _apply_layout(fig, f"6. Sai số WAPE trượt {window} tháng (chưa đủ dữ liệu)")
    ae = detail_df["Sai số tuyệt đối (kWh)"].rolling(window).sum()
    act = detail_df["Thực tế (kWh)"].abs().rolling(window).sum()
    rwape = (ae / act) * 100.0
    fig.add_scatter(
        x=detail_df["Kỳ dự báo"],
        y=rwape,
        mode="lines+markers",
        name=f"WAPE trượt {window} tháng (%)",
        line=dict(color=PALETTE["error_pos"], width=2.5),
    )
    return _apply_layout(fig, f"6. Theo dõi sai số WAPE trượt {window} tháng gần nhất", "Tháng", "Sai số WAPE (%)")


def plot_monthly_error_distribution(detail_df: pd.DataFrame) -> go.Figure:
    if detail_df.empty:
        return _apply_layout(go.Figure(), "7. Phân bố sai số theo tháng trong năm")
    fig = px.box(
        detail_df,
        x=COL_MONTH,
        y="APE (%)",
        points="all",
        title="7. Phân bố sai số tuyệt đối (%) theo từng tháng trong năm",
        template="plotly_white",
    )
    fig.update_layout(height=400, xaxis_title="Tháng trong năm", yaxis_title="Sai số tuyệt đối (%)")
    return fig


def plot_forecast_error_heatmap(detail_df: pd.DataFrame) -> go.Figure:
    if detail_df.empty:
        return _apply_layout(go.Figure(), "8. Bản đồ nhiệt sai số dự báo")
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
    return _apply_layout(fig, "8. Bản đồ nhiệt sai số dự báo theo Năm và Tháng (%)", "Tháng", "Năm", height=320)


def plot_conformal_forecast_interval(detail_df: pd.DataFrame, alpha: float = 0.2) -> go.Figure | None:
    """Khoảng tin cậy dự báo hiệu chỉnh (chỉ hiển thị khi có ≥ 12 kỳ ngoài mẫu)."""
    non_buf = detail_df[detail_df["Giai đoạn"] != "Tháng đệm"] if "Giai đoạn" in detail_df.columns else detail_df
    if len(non_buf) < 12:
        return None
    val_part = non_buf[non_buf["Giai đoạn"] == "Validation"] if "Giai đoạn" in non_buf.columns else non_buf
    ref = val_part if len(val_part) >= 6 else non_buf
    q = float(np.quantile(ref["Sai số tuyệt đối (kWh)"].dropna(), 1.0 - alpha))
    upper = (non_buf["Dự báo (kWh)"] + q) / 1e6
    lower = np.maximum(non_buf["Dự báo (kWh)"] - q, 0.0) / 1e6

    fig = go.Figure()
    fig.add_scatter(x=non_buf["Kỳ dự báo"], y=upper, mode="lines", line=dict(width=0), showlegend=False)
    fig.add_scatter(
        x=non_buf["Kỳ dự báo"],
        y=lower,
        mode="lines",
        line=dict(width=0),
        fill="tonexty",
        fillcolor="rgba(0, 128, 128, 0.18)",
        name=f"Khoảng tin cậy dự báo {int((1 - alpha) * 100)}%",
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
    return _apply_layout(fig, "9. Khoảng tin cậy dự báo hiệu chỉnh (80%)", "Tháng", "Sản lượng (triệu kWh)")


# =============================================================================
# C. ĐỒ THỊ PHÂN TÍCH DỮ LIỆU (7 đồ thị + kiểm định dừng ADF/KPSS)
# =============================================================================
def run_stationarity_tests(series: pd.Series) -> pd.DataFrame:
    s = pd.to_numeric(series, errors="coerce").dropna()
    rows = []
    if len(s) >= 12:
        try:
            adf_stat, adf_p, _, _, _, _ = adfuller(s, autolag="AIC")
            rows.append(
                {
                    "Kiểm định": "Kiểm định dừng ADF",
                    "Giá trị thống kê": round(float(adf_stat), 4),
                    "Giá trị p (p-value)": round(float(adf_p), 4),
                    "Kết luận (mức ý nghĩa 5%)": "Chuỗi dừng (ổn định)" if adf_p < 0.05 else "Chuỗi không dừng (có xu hướng/mùa vụ)",
                }
            )
        except Exception as exc:
            rows.append({"Kiểm định": "Kiểm định dừng ADF", "Giá trị thống kê": np.nan, "Giá trị p (p-value)": np.nan, "Kết luận (mức ý nghĩa 5%)": str(exc)})
        try:
            kpss_stat, kpss_p, _, _ = kpss(s, regression="c", nlags="auto")
            rows.append(
                {
                    "Kiểm định": "Kiểm định dừng KPSS",
                    "Giá trị thống kê": round(float(kpss_stat), 4),
                    "Giá trị p (p-value)": round(float(kpss_p), 4),
                    "Kết luận (mức ý nghĩa 5%)": "Chuỗi không dừng mức" if kpss_p < 0.05 else "Chuỗi dừng mức",
                }
            )
        except Exception as exc:
            rows.append({"Kiểm định": "Kiểm định dừng KPSS", "Giá trị thống kê": np.nan, "Giá trị p (p-value)": np.nan, "Kết luận (mức ý nghĩa 5%)": str(exc)})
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
    return _apply_layout(fig, "2. Bản đồ nhiệt sản lượng theo Năm và Tháng", "Tháng", "Năm", height=320)


def plot_correlation_heatmap(df: pd.DataFrame) -> go.Figure:
    cand = [c for c in [COL_ENERGY, COL_EQ_DAYS, COL_TEMP, COL_HUMID, COL_RAIN, COL_MONTH, COL_YEAR] if c in df.columns]
    corr = df[cand].corr(method="pearson")
    vi_names = [pretty_label(c) for c in corr.columns]
    fig = go.Figure(
        go.Heatmap(
            x=vi_names,
            y=vi_names,
            z=corr.to_numpy(),
            colorscale="RdBu_r",
            zmin=-1,
            zmax=1,
            text=np.round(corr.to_numpy(), 2),
            texttemplate="%{text}",
            colorbar=dict(title="Hệ số r"),
        )
    )
    return _apply_layout(fig, "3. Bản đồ nhiệt tương quan giữa các biến", height=440)


def plot_acf_pacf(series: pd.Series, kind: str = "acf", nlags: int = 18) -> go.Figure:
    s = pd.to_numeric(series, errors="coerce").dropna()
    max_lag = min(nlags, max(2, len(s) // 2 - 1))
    vals = acf(s, nlags=max_lag) if kind == "acf" else pacf(s, nlags=max_lag, method="ywm")
    conf = 1.96 / np.sqrt(len(s)) if len(s) > 0 else 0.0
    fig = go.Figure()
    fig.add_bar(x=list(range(len(vals))), y=vals, marker_color=PALETTE["hybrid"], name="Hệ số tự tương quan")
    fig.add_hline(y=conf, line_dash="dash", line_color=PALETTE["error_pos"])
    fig.add_hline(y=-conf, line_dash="dash", line_color=PALETTE["error_pos"])
    title = "4. Biểu đồ tự tương quan (ACF)" if kind == "acf" else "5. Biểu đồ tự tương quan riêng phần (PACF)"
    return _apply_layout(fig, title, "Độ trễ (số tháng)", "Hệ số tương quan", height=360)


def plot_linear_trend_and_residual(df: pd.DataFrame) -> tuple[go.Figure, go.Figure]:
    from sklearn.linear_model import LinearRegression

    d = df[COL_EQ_DAYS].to_numpy(dtype=float) if COL_EQ_DAYS in df.columns else np.ones(len(df))
    z = np.log1p(df[COL_ENERGY].to_numpy(dtype=float) / d)
    t = (df[COL_YEAR].to_numpy(dtype=float) * 12.0 + df[COL_MONTH].to_numpy(dtype=float)).reshape(-1, 1)
    lr = LinearRegression().fit(t, z)
    trend = lr.predict(t)
    resid = z - trend
    labels = [f"{int(y)}-{int(m):02d}" for y, m in zip(df[COL_YEAR], df[COL_MONTH])]

    fig_trend = go.Figure()
    fig_trend.add_scatter(x=labels, y=z, mode="lines+markers", name="Giá trị sau chuẩn hóa logarit", line=dict(color=PALETTE["actual"]))
    fig_trend.add_scatter(x=labels, y=trend, mode="lines", name="Đường xu hướng tuyến tính", line=dict(color=PALETTE["trend"], width=2.5, dash="dash"))
    _apply_layout(fig_trend, "6. Đường xu hướng tuyến tính trong miền logarit", "Tháng", "Giá trị z")

    fig_res = go.Figure()
    fig_res.add_bar(x=labels, y=resid, marker_color=[PALETTE["hybrid"] if v >= 0 else PALETTE["error_neg"] for v in resid], name="Phần dư sau tách xu hướng")
    fig_res.add_hline(y=0, line_color="#111")
    _apply_layout(fig_res, "7. Phần dư sau khi tách xu hướng (đầu vào cho XGBoost)", "Tháng", "Phần dư")
    return fig_trend, fig_res


# =============================================================================
# D. ĐỒ THỊ GIẢI THÍCH MÔ HÌNH (4 đồ thị bắt buộc — thuần tiếng Việt)
# =============================================================================
def plot_xgb_feature_importance(fi_df: pd.DataFrame) -> go.Figure:
    df_s = fi_df.sort_values("Độ quan trọng (XGBoost)", ascending=True)
    y_labels = [pretty_label(c) for c in df_s["Đặc trưng"]]
    fig = go.Figure(go.Bar(x=df_s["Độ quan trọng (XGBoost)"], y=y_labels, orientation="h", marker_color=PALETTE["actual"]))
    return _apply_layout(fig, "1. Mức độ quan trọng của từng biến (XGBoost)", "Mức độ quan trọng", "Biến đầu vào")


def plot_shap_bar(shap_mean_df: pd.DataFrame) -> go.Figure:
    df_s = shap_mean_df.sort_values("SHAP |mean|", ascending=True)
    y_labels = [pretty_label(c) for c in df_s["Đặc trưng"]]
    fig = go.Figure(go.Bar(x=df_s["SHAP |mean|"], y=y_labels, orientation="h", marker_color=PALETTE["hybrid"]))
    return _apply_layout(fig, "3. Xếp hạng mức đóng góp trung bình của từng biến (SHAP)", "Mức đóng góp trung bình |SHAP|", "Biến đầu vào")


def plot_shap_summary_beeswarm(shap_values: np.ndarray, x_eval: pd.DataFrame) -> go.Figure:
    fig = go.Figure()
    cols = list(x_eval.columns)
    order = np.argsort(np.mean(np.abs(shap_values), axis=0))
    for idx in order:
        col = cols[idx]
        label = pretty_label(col)
        vals = x_eval[col].to_numpy(dtype=float)
        sv = shap_values[:, idx]
        vmin, vmax = np.nanmin(vals), np.nanmax(vals)
        norm = (vals - vmin) / (vmax - vmin) if vmax > vmin else np.full_like(vals, 0.5)
        fig.add_scatter(
            x=sv,
            y=[label] * len(sv),
            mode="markers",
            name=label,
            showlegend=False,
            marker=dict(color=norm, colorscale="RdBu_r", size=7, opacity=0.85),
            hovertemplate=f"{label}<br>Đóng góp SHAP: %{{x:.4f}}<extra></extra>",
        )
    fig.add_vline(x=0, line_color="#333", line_dash="dash")
    return _apply_layout(
        fig,
        "2. Phân bố mức đóng góp theo từng biến (đỏ: giá trị cao, xanh: giá trị thấp)",
        "Mức đẩy dự báo phần dư (SHAP)",
        "Biến đầu vào",
    )


def plot_shap_dependence(shap_values: np.ndarray, x_eval: pd.DataFrame, feature_name: str) -> go.Figure:
    fig = go.Figure()
    label = pretty_label(feature_name)
    if feature_name not in x_eval.columns:
        return _apply_layout(fig, f"4. Quan hệ đóng góp của biến {label}")
    idx = list(x_eval.columns).index(feature_name)
    fig.add_scatter(
        x=x_eval[feature_name],
        y=shap_values[:, idx],
        mode="markers",
        marker=dict(color=PALETTE["hybrid"], size=8, opacity=0.85),
        name=label,
    )
    fig.add_hline(y=0, line_color="#333", line_dash="dash")
    return _apply_layout(fig, f"4. Mức ảnh hưởng của biến: {label}", label, f"Đóng góp SHAP ({label})")


# =============================================================================
# E. BẬT/TẮT THÀNH PHẦN (ABLATION) & SO SÁNH ORANGE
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
    return _apply_layout(fig, "So sánh sai số WAPE (%) khi bật/tắt từng thành phần mô hình", "Sai số WAPE (%)", "Cấu hình", height=420)


def plot_orange_comparison(comp_df: pd.DataFrame, orange_label: str = "Orange") -> tuple[go.Figure, go.Figure]:
    fig_line = go.Figure()
    fig_line.add_scatter(x=comp_df["Kỳ"], y=comp_df["Thực tế (kWh)"] / 1e6, mode="lines+markers", name="Thực tế", line=dict(color=PALETTE["actual"], width=3))
    fig_line.add_scatter(x=comp_df["Kỳ"], y=comp_df["Hybrid (kWh)"] / 1e6, mode="lines+markers", name="Mô hình lai (Hybrid)", line=dict(color=PALETTE["hybrid"], width=2.5))
    fig_line.add_scatter(x=comp_df["Kỳ"], y=comp_df["Orange (kWh)"] / 1e6, mode="lines+markers", name=orange_label, line=dict(color=PALETTE["orange"], width=2.2, dash="dash"))
    _apply_layout(fig_line, f"So sánh Thực tế, {orange_label} và Mô hình lai", "Tháng", "Triệu kWh")

    fig_err = go.Figure()
    fig_err.add_bar(x=comp_df["Kỳ"], y=(comp_df["Hybrid (kWh)"] - comp_df["Thực tế (kWh)"]) / 1e6, name="Sai lệch Mô hình lai", marker_color=PALETTE["hybrid"])
    fig_err.add_bar(x=comp_df["Kỳ"], y=(comp_df["Orange (kWh)"] - comp_df["Thực tế (kWh)"]) / 1e6, name=f"Sai lệch {orange_label}", marker_color=PALETTE["orange"])
    fig_err.add_hline(y=0, line_color="#111")
    fig_err.update_layout(barmode="group")
    _apply_layout(fig_err, f"So sánh sai lệch từng tháng: Mô hình lai và {orange_label}", "Tháng", "Sai lệch (triệu kWh)")
    return fig_line, fig_err
