"""Xuất báo cáo Excel chuẩn 11 sheet có định dạng chuyên nghiệp và hỗ trợ xuất PNG độ phân giải cao."""
from __future__ import annotations

from io import BytesIO
from typing import Any, Mapping

import pandas as pd
from openpyxl.styles import Alignment, Font, PatternFill
from openpyxl.utils import get_column_letter


def _to_df(data: pd.DataFrame | Mapping[str, Any] | None) -> pd.DataFrame:
    if data is None:
        return pd.DataFrame()
    if isinstance(data, pd.DataFrame):
        return data.copy()
    if isinstance(data, Mapping):
        return pd.DataFrame([{"Tham số": str(k), "Giá trị": str(v)} for k, v in data.items()])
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
    """Xuất workbook Excel đầy đủ 11 sheet theo yêu cầu nghiệp vụ."""
    sheets: dict[str, pd.DataFrame] = {
        "Raw_Data": _to_df(raw_data),
        "Cleaned_Data": _to_df(cleaned_data),
        "Feature_Data": _to_df(feature_data),
        "Actual_Predicted": _to_df(actual_predicted),
        "Monthly_Errors": _to_df(monthly_errors),
        "Metrics": _to_df(metrics_df),
        "Walk_Forward": _to_df(walk_forward),
        "Optuna_Trials": _to_df(optuna_trials),
        "Best_Parameters": _to_df(best_params),
        "Ablation_Results": _to_df(ablation_results),
        "SHAP_Results": _to_df(shap_results),
    }

    output = BytesIO()
    with pd.ExcelWriter(output, engine="openpyxl") as writer:
        for name, df in sheets.items():
            out_df = df if not df.empty else pd.DataFrame({"Ghi chú": ["Chưa có dữ liệu ở mục này."]})
            out_df.to_excel(writer, sheet_name=name[:31], index=False)

        header_fill = PatternFill("solid", fgColor="1B365D")
        header_font = Font(color="FFFFFF", bold=True)
        for ws in writer.book.worksheets:
            ws.freeze_panes = "A2"
            ws.auto_filter.ref = ws.dimensions
            for cell in ws[1]:
                cell.fill = header_fill
                cell.font = header_font
                cell.alignment = Alignment(horizontal="center", vertical="center")
            for col_idx, col_cells in enumerate(ws.columns, 1):
                max_len = 0
                for cell in col_cells:
                    val = "" if cell.value is None else str(cell.value)
                    max_len = max(max_len, min(len(val), 48))
                    if isinstance(cell.value, (int, float)) and cell.row > 1:
                        if isinstance(cell.value, float) and not float(cell.value).is_integer():
                            cell.number_format = "#,##0.000" if abs(cell.value) < 10 else "#,##0.00"
                        else:
                            cell.number_format = "#,##0"
                ws.column_dimensions[get_column_letter(col_idx)].width = max(12, max_len + 3)

    return output.getvalue()


def export_single_table_excel(df: pd.DataFrame, sheet_name: str = "Data") -> bytes:
    output = BytesIO()
    with pd.ExcelWriter(output, engine="openpyxl") as writer:
        df.to_excel(writer, sheet_name=sheet_name[:31], index=False)
    return output.getvalue()
