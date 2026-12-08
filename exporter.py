"""Xuất báo cáo Excel chuẩn 11 sheet (font Arial tiếng Việt) và báo cáo Word (.docx, font Times New Roman) để đưa vào AI phân tích sâu."""
from __future__ import annotations

from datetime import datetime, timezone
from io import BytesIO
from typing import Any, Mapping

import pandas as pd
from docx import Document
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.oxml import OxmlElement, parse_xml
from docx.oxml.ns import nsdecls, qn
from docx.shared import Cm, Pt, RGBColor
from openpyxl.styles import Alignment, Font, PatternFill
from openpyxl.utils import get_column_letter

from .ui_helpers import prettify_df, pretty_label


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


def _add_word_table(doc: Document, df: pd.DataFrame, max_rows: int = 40) -> None:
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
                r.font.size = Pt(10)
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
                    r.font.size = Pt(10)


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
    forecast_table: pd.DataFrame | None = None,
) -> bytes:
    """Xuất toàn bộ kết quả đánh giá, cấu hình, Optuna, Ablation, SHAP và dự báo thành 1 file Word (.docx)
    chuẩn font Times New Roman tiếng Việt để đưa trực tiếp cho AI phân tích sâu hoặc lập báo cáo lãnh đạo.
    """
    doc = Document()
    for section in doc.sections:
        section.top_margin = Cm(2.0)
        section.bottom_margin = Cm(2.0)
        section.left_margin = Cm(2.2)
        section.right_margin = Cm(2.0)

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
        _add_word_table(doc, summary_df)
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
        _add_word_table(doc, pd.DataFrame(cfg_rows))
    if k_dict:
        doc.add_paragraph("Bảng hệ số Ngày tương đương đang áp dụng (hệ số giả định nghiệp vụ): " + ", ".join(f"{k}={v}" for k, v in k_dict.items()))

    # 3. Kết quả tối ưu siêu tham số Optuna
    doc.add_heading("3. Kết quả tối ưu siêu tham số (Optuna TPE)", level=1)
    if best_params:
        _add_word_table(doc, _to_df(best_params))
    if optuna_trials is not None and not optuna_trials.empty:
        top5 = optuna_trials.sort_values("WAPE (%)", ascending=True).head(5)
        doc.add_paragraph(f"Tổng số lần thử đã chạy: {len(optuna_trials)} | WAPE tốt nhất trên Tập kiểm chứng: {top5['WAPE (%)'].iloc[0]:.3f}%.")
        _add_word_table(doc, top5)

    # 4. Bảng chỉ số đánh giá kiểm định cuốn chiếu
    doc.add_heading("4. Kết quả kiểm định cuốn chiếu theo thời gian (7 chỉ số bắt buộc)", level=1)
    _add_word_table(doc, metrics_df)

    # 5. Chi tiết sai số từng tháng & Top 5 tháng sai lệch lớn
    doc.add_heading("5. Chi tiết sai số từng tháng kiểm định", level=1)
    if walk_forward is not None and not walk_forward.empty:
        cols_keep = [c for c in ["Kỳ dự báo", "Giai đoạn", "Thực tế (kWh)", "Dự báo (kWh)", "Sai số (%)", "APE (%)", "Ngày tương đương"] if c in walk_forward.columns]
        _add_word_table(doc, walk_forward[cols_keep], max_rows=36)
        if "APE (%)" in walk_forward.columns:
            doc.add_heading("5.1. 5 tháng có sai lệch dự báo lớn nhất", level=2)
            worst = walk_forward.sort_values("APE (%)", ascending=False).head(5)[cols_keep]
            _add_word_table(doc, worst)

    # 6. Thử nghiệm bật/tắt thành phần (Ablation Study)
    doc.add_heading("6. Kết quả thử nghiệm bật/tắt thành phần (Ablation Study)", level=1)
    _add_word_table(doc, ablation_results)

    # 7. Giải thích đóng góp đặc trưng (SHAP)
    doc.add_heading("7. Mức đóng góp của các biến đầu vào (SHAP)", level=1)
    doc.add_paragraph("Lưu ý: Giá trị SHAP phản ánh mức đóng góp của từng biến vào phần dư dự báo trong mô hình, không diễn giải thành quan hệ nhân quả trực tiếp.")
    _add_word_table(doc, shap_results)

    # 8. Kết quả dự báo 1 tháng tiếp theo
    doc.add_heading("8. Kết quả dự báo 1 tháng tiếp theo (nếu đã thực hiện)", level=1)
    _add_word_table(doc, forecast_table)

    # 9. Gợi ý câu lệnh để đưa file Word này cho AI phân tích sâu
    doc.add_heading("9. Gợi ý yêu cầu khi đưa báo cáo này cho AI phân tích sâu", level=1)
    doc.add_paragraph(
        "Bạn có thể tải trực tiếp file Word này lên Gemini/AI và đặt câu hỏi: "
        "\"Dựa trên báo cáo kiểm định và dự báo điện thương phẩm Tây Ninh đính kèm, hãy phân tích sâu: "
        "(1) mức độ ổn định của mô hình giữa Tập kiểm chứng và Tập kiểm tra cuối, "
        "(2) nguyên nhân sai lệch ở các tháng cao điểm/tháng Tết, "
        "(3) thành phần nào trong Ablation Study và SHAP đóng góp lớn nhất, và "
        "(4) đề xuất điều chỉnh nghiệp vụ hoặc dữ liệu cho kỳ dự báo tháng tới.\""
    )

    out = BytesIO()
    doc.save(out)
    return out.getvalue()
