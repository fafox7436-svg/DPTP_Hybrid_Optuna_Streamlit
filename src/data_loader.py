"""Đọc, chuẩn hóa, ánh xạ cột và hợp nhất dữ liệu Excel điện thương phẩm & bản lưu ngày 14."""
from __future__ import annotations

import calendar
import io
from pathlib import Path
from typing import BinaryIO

import numpy as np
import pandas as pd

from .config import (
    COL_DAYS,
    COL_ENERGY,
    COL_ESTIMATE_14,
    COL_HUMID,
    COL_HUMID_FCST,
    COL_ISSUE_DATE,
    COL_MONTH,
    COL_OUTAGE_COUNT,
    COL_OUTAGE_DATES,
    COL_PLAN_EQ_DAYS,
    COL_RAIN,
    COL_RAIN_FCST,
    COL_TEMP,
    COL_TEMP_FCST,
    COL_YEAR,
    SNAP_COLS,
)

STANDARD_COL_MAP: dict[str, str] = {
    "month": COL_MONTH,
    "thang": COL_MONTH,
    "tháng": COL_MONTH,
    "year": COL_YEAR,
    "nam": COL_YEAR,
    "năm": COL_YEAR,
    "tổng thương phẩm": COL_ENERGY,
    "tong thuong pham": COL_ENERGY,
    "sản lượng": COL_ENERGY,
    "dien thuong pham": COL_ENERGY,
    "điện thương phẩm": COL_ENERGY,
    "nhiệt độ tb": COL_TEMP,
    "nhiet do tb": COL_TEMP,
    "nhiệt độ": COL_TEMP,
    "độ ẩm": COL_HUMID,
    "do am": COL_HUMID,
    "lượng mưa": COL_RAIN,
    "luong mua": COL_RAIN,
    "số ngày": COL_DAYS,
    "so ngay": COL_DAYS,
    "cắt điện": COL_OUTAGE_COUNT,
    "cat dien": COL_OUTAGE_COUNT,
    "số ngày cắt điện": COL_OUTAGE_COUNT,
    "ngày cắt điện cụ thể": COL_OUTAGE_DATES,
    "ngay cat dien cu the": COL_OUTAGE_DATES,
}


def _to_bytes(source: bytes | str | Path | BinaryIO) -> bytes:
    if isinstance(source, bytes):
        return source
    if isinstance(source, (str, Path)):
        return Path(source).read_bytes()
    if hasattr(source, "getvalue"):
        return source.getvalue()
    return source.read()


def list_excel_sheets(source: bytes | str | Path | BinaryIO) -> list[str]:
    book = pd.ExcelFile(io.BytesIO(_to_bytes(source)))
    return list(book.sheet_names)


def standardize_columns(df: pd.DataFrame, custom_mapping: dict[str, str] | None = None) -> pd.DataFrame:
    out = df.copy()
    out.columns = [str(c).strip() for c in out.columns]
    rename_map = {}
    for col in out.columns:
        low = col.lower()
        if low in STANDARD_COL_MAP:
            rename_map[col] = STANDARD_COL_MAP[low]
    if custom_mapping:
        rename_map.update({k: v for k, v in custom_mapping.items() if k in out.columns and v})
    out = out.rename(columns=rename_map)
    return out


def read_excel_sheet(
    source: bytes | str | Path | BinaryIO,
    sheet_name: str | int | None = None,
    header_row: int | None = None,
    custom_mapping: dict[str, str] | None = None,
) -> tuple[pd.DataFrame, str]:
    """Đọc 1 sheet cụ thể hoặc tự động nhận diện sheet chứa cột Tháng & Năm (ưu tiên Bang tinh 5 tppt)."""
    raw_bytes = _to_bytes(source)
    book = pd.ExcelFile(io.BytesIO(raw_bytes))

    chosen_sheet: str
    if sheet_name is not None:
        chosen_sheet = book.sheet_names[sheet_name] if isinstance(sheet_name, int) else str(sheet_name)
    else:
        preferred = [s for s in book.sheet_names if "bang tinh" in s.lower() or "sheet1" in s.lower()]
        search_order = preferred + [s for s in book.sheet_names if s not in preferred]
        chosen_sheet = search_order[0]
        for s in search_order:
            preview = pd.read_excel(book, sheet_name=s, header=None, nrows=10)
            for idx, row in preview.iterrows():
                text = " ".join(str(v).lower() for v in row.values if pd.notna(v))
                if ("tháng" in text or "month" in text) and ("năm" in text or "year" in text):
                    chosen_sheet = s
                    if header_row is None:
                        header_row = int(idx)
                    break
            else:
                continue
            break

    if header_row is None:
        preview = pd.read_excel(book, sheet_name=chosen_sheet, header=None, nrows=10)
        header_row = 0
        for idx, row in preview.iterrows():
            text = " ".join(str(v).lower() for v in row.values if pd.notna(v))
            if ("tháng" in text or "month" in text) and ("năm" in text or "year" in text):
                header_row = int(idx)
                break

    df = pd.read_excel(book, sheet_name=chosen_sheet, header=header_row)
    df = df.dropna(how="all").reset_index(drop=True)
    df = standardize_columns(df, custom_mapping=custom_mapping)
    return df, chosen_sheet


def clean_electricity_df(df: pd.DataFrame, target_col: str = COL_ENERGY) -> pd.DataFrame:
    """Làm sạch, ép kiểu, sắp xếp theo thời gian và điền cột Số ngày từ lịch dương nếu thiếu."""
    out = df.copy()
    if COL_YEAR in out.columns and COL_MONTH in out.columns:
        out = out.dropna(subset=[COL_YEAR, COL_MONTH]).copy()
        out[COL_YEAR] = pd.to_numeric(out[COL_YEAR], errors="coerce").astype(int)
        out[COL_MONTH] = pd.to_numeric(out[COL_MONTH], errors="coerce").astype(int)
        out = out.sort_values([COL_YEAR, COL_MONTH]).reset_index(drop=True)

    for col in [target_col, COL_DAYS, COL_TEMP, COL_HUMID, COL_RAIN, COL_OUTAGE_COUNT]:
        if col in out.columns:
            out[col] = pd.to_numeric(out[col], errors="coerce")

    if COL_DAYS not in out.columns and COL_YEAR in out.columns and COL_MONTH in out.columns:
        out[COL_DAYS] = [
            calendar.monthrange(int(y), int(m))[1] for y, m in zip(out[COL_YEAR], out[COL_MONTH])
        ]
    if COL_OUTAGE_COUNT not in out.columns:
        out[COL_OUTAGE_COUNT] = 0
    else:
        out[COL_OUTAGE_COUNT] = out[COL_OUTAGE_COUNT].fillna(0).astype(int)

    # Giữ các cột sạch chính, loại bỏ cột ghi chú URL trống thừa
    keep_cols = [
        c
        for c in [
            COL_YEAR,
            COL_MONTH,
            target_col,
            COL_DAYS,
            COL_TEMP,
            COL_HUMID,
            COL_RAIN,
            COL_OUTAGE_COUNT,
            COL_OUTAGE_DATES,
            "Trạng thái",
        ]
        if c in out.columns
    ]
    return out[keep_cols].copy()


def merge_monthly_update(
    history_df: pd.DataFrame,
    update_df: pd.DataFrame,
    overwrite_existing: bool = False,
) -> tuple[pd.DataFrame, dict[str, int]]:
    """Bổ sung dữ liệu tháng mới vào dữ liệu lịch sử (không tự ghi đè nếu không cho phép)."""
    h = history_df.copy()
    u = update_df.copy()
    h["_ym"] = h[COL_YEAR].astype(int) * 100 + h[COL_MONTH].astype(int)
    u["_ym"] = u[COL_YEAR].astype(int) * 100 + u[COL_MONTH].astype(int)

    existing_keys = set(h["_ym"])
    new_rows = u[~u["_ym"].isin(existing_keys)]
    overlap_rows = u[u["_ym"].isin(existing_keys)]

    if overwrite_existing:
        combined = pd.concat([h[~h["_ym"].isin(set(u["_ym"]))], u], ignore_index=True)
        updated_cnt = len(overlap_rows)
    else:
        combined = pd.concat([h, new_rows], ignore_index=True)
        updated_cnt = 0

    combined = combined.drop(columns=["_ym"]).sort_values([COL_YEAR, COL_MONTH]).reset_index(drop=True)
    stats = {
        "added": int(len(new_rows)),
        "updated": int(updated_cnt),
        "skipped_overlap": int(len(overlap_rows) - updated_cnt),
        "total_after": int(len(combined)),
    }
    return combined, stats


def parse_snapshots_df(raw: pd.DataFrame | None = None) -> pd.DataFrame:
    """Chuẩn hóa bảng bản lưu ngày 14 (kế thừa quy tắc kiểm định chặt từ v42)."""
    empty = pd.DataFrame(columns=SNAP_COLS[1:], index=pd.DatetimeIndex([], name=COL_ISSUE_DATE), dtype=float)
    if raw is None or raw.empty:
        return empty

    frame = raw.copy()
    frame.columns = frame.columns.astype(str).str.strip()
    if COL_ISSUE_DATE not in frame.columns or frame.columns.duplicated().any():
        raise ValueError("Bảng bản lưu ngày 14 cần có cột 'Ngày phát hành' và tên cột không trùng.")
    if not set(frame.columns).intersection(SNAP_COLS[1:]):
        raise ValueError("Bảng ngày 14 cần ít nhất 1 cột: số ước, thời tiết dự báo hoặc ngày tương đương kế hoạch.")

    def _parse_day(val: object) -> pd.Timestamp:
        if isinstance(val, (int, float)) and not isinstance(val, bool):
            return pd.NaT
        if isinstance(val, str) and "/" in val:
            return pd.to_datetime(val, format="%d/%m/%Y", errors="coerce")
        return pd.to_datetime(val, errors="coerce")

    dates = pd.to_datetime(frame[COL_ISSUE_DATE].map(_parse_day)).dt.normalize()
    if dates.isna().any() or not dates.dt.day.eq(14).all() or dates.duplicated().any():
        raise ValueError("Mỗi kỳ trong bản lưu phải là đúng ngày 14, không trùng lặp.")

    frame = frame.reindex(columns=SNAP_COLS[1:]).set_axis(dates)
    numeric = frame.apply(pd.to_numeric, errors="coerce")
    if (frame.notna() & numeric.isna()).any().any() or np.isinf(numeric.to_numpy(dtype=float)).any():
        raise ValueError("Bảng ngày 14 chứa giá trị không phải số hữu hạn.")
    if (numeric[COL_ESTIMATE_14].dropna() < 0).any() or (numeric[COL_PLAN_EQ_DAYS].dropna() <= 0).any():
        raise ValueError("Số ước phải không âm và ngày tương đương kế hoạch phải dương.")
    if not numeric[COL_TEMP_FCST].dropna().between(-20, 55).all():
        raise ValueError("Nhiệt độ dự báo ngoài khoảng hợp lý (−20°C đến 55°C).")
    if not numeric[COL_HUMID_FCST].dropna().between(0, 100).all():
        raise ValueError("Độ ẩm dự báo phải nằm trong khoảng 0–100%.")
    if not (numeric[COL_RAIN_FCST].dropna() >= 0).all():
        raise ValueError("Lượng mưa dự báo không được âm.")
    return numeric.sort_index()
