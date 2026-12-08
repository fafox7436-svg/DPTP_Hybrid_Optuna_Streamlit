"""Xuất báo cáo Excel chuẩn 11 sheet (font Arial tiếng Việt) và báo cáo Word (.docx, font Times New Roman)
có NHÚNG TRỰC TIẾP các biểu đồ độ phân giải cao (PNG) để đọc và đưa vào AI phân tích sâu.
"""
from __future__ import annotations

from datetime import datetime, timezone
from io import BytesIO
from typing import Any, Mapping

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from docx import Document
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.oxml import OxmlElement, parse_xml
from docx.oxml.ns import nsdecls, qn
from docx.shared import Cm, Inches, Pt, RGBColor
from openpyxl.styles import Alignment, Font, PatternFill
from openpyxl.utils import get_column_letter

from .ui_helpers import prettify_df, pretty_label

plt.rcParams["font.family"] = "DejaVu Sans"
plt.rcParams["axes.unicode_minus"] = False


def _to_df(data: pd.DataFrame | Mapping[str, Any] | None) -> pd.DataFrame:
    if data is None:
        return pd.DataFrame()
    if isinstance(data, pd.DataFrame):
        return data.copy()
    if isinstance(data, Mapping):
        return pd.DataFrame([{"Tham số": pretty_label(str(k)), "Giá trị": str(v)} for k, v in data.items()])
    return pd.DataFrame()


def export_full_excel_report(
    raw_data: pd.DataFrame | None = None,
    cleaned_data: pd.DataFrame | None = None,
    feature_data: pd.DataFrame | None = None,
    actual_predicted: pd.DataFrame | None = None,
    monthly_errors: pd.DataFrame | None = None,
    metrics_df: pd.DataFrame | None = None,
    walk_forward: pd.DataFrame | None = None,
    optuna_trials: pd.DataFrame | None = None,
    best_params: Mapping[str, Any] | pd.DataFrame | None = None,
    ablation_results: pd.DataFrame | None = None,
    shap_results: pd.DataFrame | None = None,
) -> bytes:
    """Xuất workbook Excel đầy đủ 11 sheet có định dạng chuẩn tiếng Việt (font Arial)."""
    sheets: dict[str, pd.DataFrame] = {
        "Raw_Data": _to_df(raw_data),
        "Cleaned_Data": _to_df(cleaned_data),
        "Feature_Data": prettify_df(_to_df(feature_data)),
        "Actual_Predicted": prettify_df(_to_df(actual_predicted)),
        "Monthly_Errors": prettify_df(_to_df(monthly_errors)),
        "Metrics": prettify_df(_to_df(metrics_df)),
        "Walk_Forward": prettify_df(_to_df(walk_forward)),
        "Optuna_Trials": prettify_df(_to_df(optuna_trials)),
        "Best_Parameters": prettify_df(_to_df(best_params)),
        "Ablation_Results": prettify_df(_to_df(ablation_results)),
        "SHAP_Results": prettify_df(_to_df(shap_results)),
    }

    output = BytesIO()
    with pd.ExcelWriter(output, engine="openpyxl") as writer:
        for name, df in sheets.items():
            out_df = df if not df.empty else pd.DataFrame({"Ghi chú": ["Chưa có dữ liệu ở mục này."]})
            out_df.to_excel(writer, sheet_name=name[:31], index=False)

        header_fill = PatternFill("solid", fgColor="1B365D")
        header_font = Font(name="Arial", size=10, color="FFFFFF", bold=True)
        body_font = Font(name="Arial", size=10, color="111111")

        for ws in writer.book.worksheets:
            ws.freeze_panes = "A2"
            ws.auto_filter.ref = ws.dimensions
            for cell in ws[1]:
                cell.fill = header_fill
                cell.font = header_font
                cell.alignment = Alignment(horizontal="center", vertical="center", wrap_text=True)
            for col_idx, col_cells in enumerate(ws.columns, 1):
                max_len = 0
                for cell in col_cells:
                    val = "" if cell.value is None else str(cell.value)
                    max_len = max(max_len, min(len(val), 48))
                    if cell.row > 1:
                        cell.font = body_font
                        if isinstance(cell.value, (int, float)):
                            if isinstance(cell.value, float) and not float(cell.value).is_integer():
                                cell.number_format = "#,##0.000" if abs(cell.value) < 10 else "#,##0.00"
                            else:
                                cell.number_format = "#,##0"
                ws.column_dimensions[get_column_letter(col_idx)].width = max(13, max_len + 3)

    return output.getvalue()


def export_single_table_excel(df: pd.DataFrame, sheet_name: str = "Data") -> bytes:
    output = BytesIO()
    with pd.ExcelWriter(output, engine="openpyxl") as writer:
        df.to_excel(writer, sheet_name=sheet_name[:31], index=False)
        ws = writer.book.active
        header_font = Font(name="Arial", size=10, color="FFFFFF", bold=True)
        header_fill = PatternFill("solid", fgColor="1B365D")
        body_font = Font(name="Arial", size=10)
        for cell in ws[1]:
            cell.fill = header_fill
            cell.font = header_font
        for row in ws.iter_rows(min_row=2):
            for cell in row:
                cell.font = body_font
    return output.getvalue()


# =============================================================================
# TẠO BIỂU ĐỒ PNG ĐỘ PHÂN GIẢI CAO (MATPLOTLIB) ĐỂ NHÚNG VÀO BÁO CÁO WORD
# =============================================================================
def _fig_to_png_bytes(fig: plt.Figure) -> BytesIO:
    buf = BytesIO()
    fig.savefig(buf, format="png", dpi=180, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    buf.seek(0)
    return buf


def _chart_optuna_png(optuna_trials: pd.DataFrame) -> BytesIO | None:
    if optuna_trials is None or optuna_trials.empty or "WAPE (%)" not in optuna_trials.columns:
        return None
    fig, ax = plt.subplots(figsize=(7.2, 3.2))
    x = optuna_trials["Trial"] if "Trial" in optuna_trials.columns else np.arange(len(optuna_trials))
    y = optuna_trials["WAPE (%)"].astype(float)
    best_y = y.cummin()
    ax.scatter(x, y, s=16, alpha=0.65, color="#4C78A8", label="WAPE từng lần thử (%)")
    ax.plot(x, best_y, color="#D62728", linewidth=2.2, label="WAPE tốt nhất tích lũy (%)")
    ax.set_title("Lịch sử hội tụ sai số WAPE qua các lần thử Optuna", fontsize=11, fontweight="bold")
    ax.set_xlabel("Lần thử (Trial)", fontsize=9.5)
    ax.set_ylabel("WAPE (%)", fontsize=9.5)
    ax.grid(True, linestyle="--", alpha=0.35)
    ax.legend(fontsize=8.5)
    return _fig_to_png_bytes(fig)


def _chart_actual_pred_png(walk_forward: pd.DataFrame) -> BytesIO | None:
    if walk_forward is None or walk_forward.empty or "Dự báo (kWh)" not in walk_forward.columns:
        return None
    fig, ax = plt.subplots(figsize=(7.2, 3.4))
    labels = walk_forward["Kỳ dự báo"].astype(str).tolist()
    x = np.arange(len(labels))
    ax.plot(x, walk_forward["Thực tế (kWh)"].astype(float) / 1e6, marker="o", linewidth=2.2, color="#1B365D", label="Thực tế chốt (triệu kWh)")
    ax.plot(x, walk_forward["Dự báo (kWh)"].astype(float) / 1e6, marker="D", markersize=4.5, linewidth=2.0, color="#008080", label="Dự báo mô hình lai (triệu kWh)")
    ax.set_title("So sánh sản lượng Thực tế và Dự báo theo tháng", fontsize=11, fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=45, ha="right", fontsize=8)
    ax.set_ylabel("Triệu kWh", fontsize=9.5)
    ax.grid(True, linestyle="--", alpha=0.35)
    ax.legend(fontsize=8.5)
    return _fig_to_png_bytes(fig)


def _chart_monthly_error_png(walk_forward: pd.DataFrame) -> BytesIO | None:
    if walk_forward is None or walk_forward.empty or "Sai số (%)" not in walk_forward.columns:
        return None
    fig, ax = plt.subplots(figsize=(7.2, 3.2))
    labels = walk_forward["Kỳ dự báo"].astype(str).tolist()
    vals = walk_forward["Sai số (%)"].astype(float).to_numpy()
    colors = ["#D62728" if v > 0 else "#1F77B4" for v in vals]
    x = np.arange(len(labels))
    ax.bar(x, vals, color=colors, alpha=0.88)
    ax.axhline(0, color="#222222", linewidth=1.0)
    ax.set_title("Sai số phần trăm theo từng tháng (Đỏ: dự báo cao, Xanh: dự báo thấp)", fontsize=10.5, fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=45, ha="right", fontsize=8)
    ax.set_ylabel("Sai số (%)", fontsize=9.5)
    ax.grid(True, axis="y", linestyle="--", alpha=0.35)
    return _fig_to_png_bytes(fig)


def _chart_ablation_png(ablation_results: pd.DataFrame) -> BytesIO | None:
    if ablation_results is None or ablation_results.empty or "WAPE (%)" not in ablation_results.columns:
        return None
    df_s = ablation_results.sort_values("WAPE (%)", ascending=False)
    fig, ax = plt.subplots(figsize=(7.2, 3.4))
    y_pos = np.arange(len(df_s))
    vals = df_s["WAPE (%)"].astype(float).to_numpy()
    ax.barh(y_pos, vals, color="#1B365D", alpha=0.88)
    ax.set_yticks(y_pos)
    ax.set_yticklabels(df_s["Cấu hình thử nghiệm"].astype(str).tolist(), fontsize=8)
    for i, v in enumerate(vals):
        ax.text(v + 0.1, i, f"{v:.3f}%", va="center", fontsize=8)
    ax.set_title("So sánh sai số WAPE (%) khi bật/tắt từng thành phần (Ablation Study)", fontsize=10.5, fontweight="bold")
    ax.set_xlabel("WAPE (%)", fontsize=9.5)
    ax.grid(True, axis="x", linestyle="--", alpha=0.35)
    return _fig_to_png_bytes(fig)


def _chart_shap_png(shap_results: pd.DataFrame) -> BytesIO | None:
    if shap_results is None or shap_results.empty or "SHAP |mean|" not in shap_results.columns:
        return None
    df_s = shap_results.sort_values("SHAP |mean|", ascending=True).tail(12)
    fig, ax = plt.subplots(figsize=(7.2, 3.2))
    y_pos = np.arange(len(df_s))
    labels = [pretty_label(c) for c in df_s["Đặc trưng"]]
    ax.barh(y_pos, df_s["SHAP |mean|"].astype(float).to_numpy(), color="#008080", alpha=0.88)
    ax.set_yticks(y_pos)
    ax.set_yticklabels(labels, fontsize=8.5)
    ax.set_title("Xếp hạng mức đóng góp trung bình của các biến đầu vào (SHAP)", fontsize=10.5, fontweight="bold")
    ax.set_xlabel("Mean(|SHAP|)", fontsize=9.5)
    ax.grid(True, axis="x", linestyle="--", alpha=0.35)
    return _fig_to_png_bytes(fig)



def _chart_shap_beeswarm_png(shap_values: np.ndarray | None, x_eval: pd.DataFrame | None) -> BytesIO | None:
    if shap_values is None or x_eval is None or x_eval.empty:
        return None
    fig, ax = plt.subplots(figsize=(7.2, 3.6))
    cols = list(x_eval.columns)
    order = np.argsort(np.mean(np.abs(shap_values), axis=0))
    for y_pos, idx in enumerate(order):
        col = cols[idx]
        vals = x_eval[col].to_numpy(dtype=float)
        sv = shap_values[:, idx]
        vmin, vmax = np.nanmin(vals), np.nanmax(vals)
        norm = (vals - vmin) / (vmax - vmin) if vmax > vmin else np.full_like(vals, 0.5)
        jitter = np.linspace(-0.18, 0.18, len(sv))
        sc = ax.scatter(sv, np.full_like(sv, y_pos, dtype=float) + jitter, c=norm, cmap="coolwarm", s=22, alpha=0.85)
    ax.axvline(0, color="#333333", linestyle="--", linewidth=1.0)
    ax.set_yticks(range(len(order)))
    ax.set_yticklabels([pretty_label(cols[i]) for i in order], fontsize=8.5)
    ax.set_xlabel("Giá trị SHAP (đẩy dự báo phần dư tăng > 0 / giảm < 0)", fontsize=9)
    ax.set_title("Phân bố đóng góp SHAP (Đỏ: giá trị biến cao, Xanh: giá trị biến thấp)", fontsize=10, fontweight="bold")
    ax.grid(True, axis="x", linestyle="--", alpha=0.3)
    return _fig_to_png_bytes(fig)

def _set_doc_font(doc: Document, font_name: str = "Times New Roman", size_pt: int = 12) -> None:
    normal = doc.styles["Normal"]
    normal.font.name = font_name
    normal.font.size = Pt(size_pt)
    rpr = normal._element.get_or_add_rPr()
    rfonts = rpr.find(qn("w:rFonts"))
    if rfonts is None:
        rfonts = OxmlElement("w:rFonts")
        rpr.append(rfonts)
    for attr in ("w:ascii", "w:hAnsi", "w:cs", "w:eastAsia"):
        rfonts.set(qn(attr), font_name)


def _add_word_table(doc: Document, df: pd.DataFrame, max_rows: int = 40, font_size_pt: int = 9) -> None:
    if df is None or df.empty:
        p = doc.add_paragraph("Chưa có dữ liệu ở mục này.")
        p.runs[0].italic = True
        return
    clean = prettify_df(df).head(max_rows)
    table = doc.add_table(rows=1, cols=len(clean.columns))
    table.alignment = WD_TABLE_ALIGNMENT.CENTER
    table.style = "Table Grid"

    hdr_cells = table.rows[0].cells
    for j, col in enumerate(clean.columns):
        hdr_cells[j].text = str(col)
        shading = parse_xml(f'<w:shd {nsdecls("w")} w:fill="1B365D"/>')
        hdr_cells[j]._tc.get_or_add_tcPr().append(shading)
        for p in hdr_cells[j].paragraphs:
            for r in p.runs:
                r.bold = True
                r.font.name = "Times New Roman"
                r.font.size = Pt(font_size_pt)
                r.font.color.rgb = RGBColor(255, 255, 255)

    for _, row in clean.iterrows():
        row_cells = table.add_row().cells
        for j, val in enumerate(row):
            if pd.isna(val):
                text = "—"
            elif isinstance(val, float):
                text = f"{val:,.3f}" if abs(val) < 100 else f"{val:,.0f}"
            elif isinstance(val, int):
                text = f"{val:,}"
            else:
                text = str(val)
            row_cells[j].text = text
            for p in row_cells[j].paragraphs:
                for r in p.runs:
                    r.font.name = "Times New Roman"
                    r.font.size = Pt(font_size_pt)


def _add_picture_if_ready(doc: Document, png_buf: BytesIO | None, caption: str) -> None:
    if png_buf is None:
        return
    doc.add_picture(png_buf, width=Inches(6.2))
    p = doc.add_paragraph(caption)
    p.runs[0].italic = True
    p.runs[0].font.size = Pt(10)


def export_full_word_report(
    cleaned_data: pd.DataFrame | None = None,
    dataset_meta: Mapping[str, Any] | None = None,
    hybrid_config: Mapping[str, Any] | None = None,
    k_dict: Mapping[str, Any] | None = None,
    metrics_df: pd.DataFrame | None = None,
    walk_forward: pd.DataFrame | None = None,
    optuna_trials: pd.DataFrame | None = None,
    best_params: Mapping[str, Any] | None = None,
    ablation_results: pd.DataFrame | None = None,
    shap_results: pd.DataFrame | None = None,
    shap_values: np.ndarray | None = None,
    shap_x_eval: pd.DataFrame | None = None,
    forecast_table: pd.DataFrame | None = None,
    orange_comparison: pd.DataFrame | None = None,
) -> bytes:
    """Xuất báo cáo Word (.docx) hoàn chỉnh kèm ĐẦY ĐỦ BẢNG VÀ 5 ĐỒ THỊ PNG ĐỘ PHÂN GIẢI CAO."""
    doc = Document()
    for section in doc.sections:
        section.top_margin = Cm(1.8)
        section.bottom_margin = Cm(1.8)
        section.left_margin = Cm(2.0)
        section.right_margin = Cm(1.8)

    _set_doc_font(doc, font_name="Times New Roman", size_pt=12)

    title = doc.add_heading("BÁO CÁO TỔNG HỢP KẾT QUẢ DỰ BÁO ĐIỆN THƯƠNG PHẨM TÂY NINH", level=0)
    for r in title.runs:
        r.font.name = "Times New Roman"
        r.font.color.rgb = RGBColor(27, 54, 93)

    now_str = datetime.now(timezone.utc).strftime("%d/%m/%Y %H:%M UTC")
    meta = dataset_meta or {}
    p_meta = doc.add_paragraph()
    p_meta.add_run("Mô hình chính: ").bold = True
    p_meta.add_run("Mô hình lai Hồi quy Tuyến tính – XGBoost tối ưu bằng Optuna TPE (quy trình ngày 14).\n")
    p_meta.add_run("Thời điểm xuất báo cáo: ").bold = True
    p_meta.add_run(f"{now_str} | ")
    p_meta.add_run("Phiên bản dữ liệu: ").bold = True
    p_meta.add_run(f"{meta.get('version_tag', 'Hiện hành')} ({meta.get('date_range', '—')}).")

    # 1. Tổng quan dữ liệu đầu vào
    doc.add_heading("1. Tổng quan bộ dữ liệu điện thương phẩm đầu vào", level=1)
    if cleaned_data is not None and not cleaned_data.empty and "Tổng thương phẩm" in cleaned_data.columns:
        y = pd.to_numeric(cleaned_data["Tổng thương phẩm"], errors="coerce").dropna()
        summary_df = pd.DataFrame(
            [
                {"Chỉ tiêu": "Tổng số tháng dữ liệu", "Giá trị": f"{len(cleaned_data)} tháng"},
                {"Chỉ tiêu": "Khoảng thời gian", "Giá trị": str(meta.get("date_range", "—"))},
                {"Chỉ tiêu": "Sản lượng bình quân tháng", "Giá trị": f"{y.mean():,.0f} kWh ({y.mean()/1e6:,.2f} triệu kWh)"},
                {"Chỉ tiêu": "Sản lượng thấp nhất", "Giá trị": f"{y.min():,.0f} kWh ({y.min()/1e6:,.2f} triệu kWh)"},
                {"Chỉ tiêu": "Sản lượng cao nhất", "Giá trị": f"{y.max():,.0f} kWh ({y.max()/1e6:,.2f} triệu kWh)"},
                {"Chỉ tiêu": "Độ lệch chuẩn", "Giá trị": f"{y.std():,.0f} kWh"},
            ]
        )
        _add_word_table(doc, summary_df, font_size_pt=10)
    else:
        doc.add_paragraph("Chưa có dữ liệu đầu vào.")

    # 2. Cấu hình mô hình & Hệ số ngày tương đương
    doc.add_heading("2. Cấu hình mô hình lai & Hệ số Ngày tương đương", level=1)
    if hybrid_config:
        cfg_rows = [
            {"Thành phần": "Chuẩn hóa Ngày tương đương", "Thiết lập": "Bật" if hybrid_config.get("use_equivalent_days") else "Tắt"},
            {"Thành phần": "Biến đổi Logarit ln(1 + Y/D)", "Thiết lập": "Bật" if hybrid_config.get("use_log_transform") else "Tắt"},
            {"Thành phần": "Tách xu hướng tuyến tính", "Thiết lập": "Bật" if hybrid_config.get("use_linear_trend") else "Tắt"},
            {"Thành phần": "Chế độ thời tiết chống rò rỉ", "Thiết lập": "Trung bình cùng tháng lịch sử (nghiêm ngặt)" if hybrid_config.get("weather_mode") == "strict_historical_avg" else "Giả lập từ file Excel"},
            {"Thành phần": "Đưa biến Lượng mưa", "Thiết lập": "Có" if hybrid_config.get("include_rain") else "Không"},
        ]
        _add_word_table(doc, pd.DataFrame(cfg_rows), font_size_pt=10)
    if k_dict:
        doc.add_paragraph("Bảng hệ số Ngày tương đương đang áp dụng: " + ", ".join(f"{k}={v}" for k, v in k_dict.items()))

    # 3. Kết quả tối ưu siêu tham số Optuna (+ Biểu đồ 1)
    doc.add_heading("3. Kết quả tối ưu siêu tham số (Optuna TPE)", level=1)
    if best_params:
        _add_word_table(doc, _to_df(best_params), font_size_pt=10)
    if optuna_trials is not None and not optuna_trials.empty:
        top5 = optuna_trials.sort_values("WAPE (%)", ascending=True).head(5)
        doc.add_paragraph(f"Tổng số lần thử đã chạy: {len(optuna_trials)} | WAPE tốt nhất trên Tập kiểm chứng: {top5['WAPE (%)'].iloc[0]:.3f}%.")
        compact_cols = [c for c in ["Trial", "WAPE (%)", "n_estimators", "max_depth", "learning_rate", "min_child_weight", "reg_lambda"] if c in top5.columns]
        _add_word_table(doc, top5[compact_cols], font_size_pt=9)
        _add_picture_if_ready(doc, _chart_optuna_png(optuna_trials), "Hình 1. Lịch sử hội tụ sai số WAPE qua các lần thử Optuna.")

    # 4. Bảng chỉ số đánh giá kiểm định cuốn chiếu (+ Biểu đồ 2)
    doc.add_heading("4. Kết quả kiểm định cuốn chiếu theo thời gian (7 chỉ số bắt buộc)", level=1)
    _add_word_table(doc, metrics_df, font_size_pt=9)
    _add_picture_if_ready(doc, _chart_actual_pred_png(walk_forward), "Hình 2. So sánh sản lượng điện thương phẩm Thực tế và Dự báo theo tháng.")

    # 5. Chi tiết sai số từng tháng & Top 5 tháng sai lệch lớn (+ Biểu đồ 3)
    doc.add_heading("5. Chi tiết sai số từng tháng kiểm định", level=1)
    _add_picture_if_ready(doc, _chart_monthly_error_png(walk_forward), "Hình 3. Sai số dự báo phần trăm theo từng tháng kiểm định.")
    if walk_forward is not None and not walk_forward.empty:
        cols_keep = [c for c in ["Kỳ dự báo", "Giai đoạn", "Thực tế (kWh)", "Dự báo (kWh)", "Sai số (%)", "APE (%)", "Ngày tương đương"] if c in walk_forward.columns]
        _add_word_table(doc, walk_forward[cols_keep], max_rows=36, font_size_pt=9)
        if "APE (%)" in walk_forward.columns:
            doc.add_heading("5.1. 5 tháng có sai lệch dự báo lớn nhất", level=2)
            worst = walk_forward.sort_values("APE (%)", ascending=False).head(5)[cols_keep]
            _add_word_table(doc, worst, font_size_pt=9)

    # 6. Thử nghiệm bật/tắt thành phần (Ablation Study + Biểu đồ 4)
    doc.add_heading("6. Kết quả thử nghiệm bật/tắt thành phần (Ablation Study)", level=1)
    _add_word_table(doc, ablation_results, font_size_pt=9)
    _add_picture_if_ready(doc, _chart_ablation_png(ablation_results), "Hình 4. So sánh sai số WAPE khi bật/tắt từng thành phần mô hình.")

    # 7. Giải thích đóng góp đặc trưng (SHAP + Biểu đồ 5)
    doc.add_heading("7. Mức đóng góp của các biến đầu vào (SHAP)", level=1)
    doc.add_paragraph("Lưu ý: Giá trị SHAP phản ánh mức đóng góp của từng biến vào phần dư dự báo trong mô hình, không diễn giải thành quan hệ nhân quả trực tiếp.")
    _add_word_table(doc, shap_results, font_size_pt=9)
    _add_picture_if_ready(doc, _chart_shap_png(shap_results), "Hình 5a. Xếp hạng mức đóng góp trung bình của các biến đầu vào (SHAP Bar).")
    _add_picture_if_ready(doc, _chart_shap_beeswarm_png(shap_values, shap_x_eval), "Hình 5b. Phân bố tác động chiều tăng/giảm theo giá trị từng biến (SHAP Summary).")

    # 8. Kết quả dự báo 1 tháng tiếp theo
    doc.add_heading("8. Kết quả dự báo 1 tháng tiếp theo (nếu đã thực hiện)", level=1)
    _add_word_table(doc, forecast_table, font_size_pt=9)

    if orange_comparison is not None and not orange_comparison.empty:
        doc.add_heading("8.1. Đối chiếu với kết quả Orange", level=2)
        _add_word_table(doc, orange_comparison, font_size_pt=9)

    # 9. Gợi ý câu lệnh để đưa file Word này cho AI phân tích sâu
    doc.add_heading("9. Gợi ý yêu cầu khi đưa báo cáo này cho AI phân tích sâu", level=1)
    doc.add_paragraph(
        "Bạn có thể tải trực tiếp file Word này lên Gemini/AI và đặt câu hỏi: "
        "\"Dựa trên báo cáo kiểm định và dự báo điện thương phẩm Tây Ninh đính kèm (gồm bảng số liệu và 5 biểu đồ), hãy phân tích sâu: "
        "(1) mức độ ổn định của mô hình giữa Tập kiểm chứng và Tập kiểm tra cuối, "
        "(2) nguyên nhân sai lệch ở các tháng cao điểm/tháng Tết, "
        "(3) thành phần nào trong Ablation Study và SHAP đóng góp lớn nhất, và "
        "(4) đề xuất điều chỉnh nghiệp vụ hoặc dữ liệu cho kỳ dự báo tháng tới.\""
    )

    out = BytesIO()
    doc.save(out)
    return out.getvalue()
