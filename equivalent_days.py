"""Tính toán ngày tương đương theo công thức nghiệp vụ kế thừa từ v42 và phân tích độ nhạy.

Công thức:
    D_t = Σ_{d ∈ tháng t} [ k_loai_ngay(d) × k_cat_dien(d) ]
Trong đó:
- Ngày thường (T3–T6): k = 1.0 (hoặc theo cấu hình Thuong)
- Thứ 2 (T2), Thứ 7 (T7), Chủ Nhật (CN), Lễ (Le), Tết Âm (Tet): theo bảng hệ số k
- Cắt điện (CatDien): hệ số nhân bổ sung trên ngày có cắt điện
Lưu ý: Hệ số k mặc định là giả định đầu vào nghiệp vụ, không tự coi là hệ số đã kiểm chứng bằng công tơ.
"""
from __future__ import annotations

import calendar
import re
from collections.abc import Iterable
from datetime import date, datetime
from typing import Any

import numpy as np
import pandas as pd

from .config import DEFAULT_HOLIDAYS, DEFAULT_K

CATEGORY_K_KEYS: dict[str, str] = {
    "Thuong": "Thuong",
    "T2": "T2",
    "T7": "T7",
    "CN": "CN",
    "Le": "Le",
    "Tet": "Tet",
}

CATEGORY_LABELS: dict[str, str] = {
    "Thuong": "Ngày thường (T3–T6)",
    "T2": "Thứ 2",
    "T7": "Thứ 7",
    "CN": "Chủ Nhật",
    "Le": "Ngày lễ",
    "Tet": "Tết Âm lịch",
}


def default_holidays_map() -> dict[tuple[int, int], tuple[int, int]]:
    return {(int(r["Năm"]), int(r["Tháng"])): (int(r["Tết Âm"]), int(r["Lễ Nhỏ"])) for r in DEFAULT_HOLIDAYS}


def _normalize_holiday_type(value: object) -> str | None:
    text = str(value).strip().lower()
    if not text or text in {"nan", "none"}:
        return None
    if "tết" in text or "tet" in text:
        return "Tet"
    if "lễ" in text or "le" in text or "holiday" in text:
        return "Le"
    return None


def parse_date_value(
    value: object, *, year: int | None = None, month: int | None = None
) -> pd.Timestamp | None:
    if value is None or (isinstance(value, float) and pd.isna(value)):
        return None
    if isinstance(value, pd.Timestamp):
        ts = value.normalize()
    elif isinstance(value, (datetime, date)):
        ts = pd.Timestamp(value).normalize()
    else:
        text = str(value).strip()
        if not text or text.lower() in {"nan", "none", "nat"}:
            return None
        m = re.fullmatch(r"(\d{1,2})[/-](\d{1,2})", text)
        if m and year is not None:
            d, mo = map(int, m.groups())
            ts = pd.Timestamp(year=int(year), month=mo, day=d)
        else:
            parsed = pd.to_datetime(text, dayfirst=True, errors="coerce")
            if pd.isna(parsed):
                return None
            ts = pd.Timestamp(parsed).normalize()
    if year is not None and ts.year != int(year):
        return None
    if month is not None and ts.month != int(month):
        return None
    return ts


def parse_date_list(
    value: object, *, year: int | None = None, month: int | None = None
) -> list[pd.Timestamp]:
    if value is None or (isinstance(value, float) and pd.isna(value)):
        return []
    if isinstance(value, Iterable) and not isinstance(value, (str, bytes)):
        raw_items = list(value)
    else:
        raw_items = re.split(r"[,;\n]+", str(value))
    out: list[pd.Timestamp] = []
    for item in raw_items:
        ts = parse_date_value(item, year=year, month=month)
        if ts is not None and ts not in out:
            out.append(ts)
    return sorted(out)


def normalize_holiday_dates(holiday_dates: pd.DataFrame | None) -> pd.DataFrame:
    if holiday_dates is None or len(holiday_dates) == 0:
        return pd.DataFrame(
            {"Ngày": pd.Series(dtype="datetime64[ns]"), "Category": pd.Series(dtype="object")}
        )
    df = holiday_dates.copy()
    if "Ngày" not in df.columns or not ({"Loại", "Category"} & set(df.columns)):
        return pd.DataFrame(
            {"Ngày": pd.Series(dtype="datetime64[ns]"), "Category": pd.Series(dtype="object")}
        )
    df["Ngày"] = df["Ngày"].apply(parse_date_value)
    cat_col = "Loại" if "Loại" in df.columns else "Category"
    df["Category"] = df[cat_col].apply(_normalize_holiday_type)
    df = df.dropna(subset=["Ngày", "Category"]).drop_duplicates(subset=["Ngày"], keep="last")
    return df[["Ngày", "Category"]].sort_values("Ngày").reset_index(drop=True)


def _weekday_category(ts: pd.Timestamp) -> str:
    wd = ts.weekday()
    if wd == 0:
        return "T2"
    if wd == 5:
        return "T7"
    if wd == 6:
        return "CN"
    return "Thuong"


def _assign_legacy_holidays(cal: pd.DataFrame, tet_count: int, le_count: int) -> pd.DataFrame:
    cal = cal.copy()
    for category, count in [("Tet", max(0, int(tet_count))), ("Le", max(0, int(le_count)))]:
        if count <= 0:
            continue
        candidates: list[int] = []
        for base in ["Thuong", "T2", "T7", "CN"]:
            candidates.extend(cal.index[cal["Category"] == base].tolist())
        for idx in candidates[:count]:
            cal.at[idx, "Category"] = category
            cal.at[idx, "Nguon_Phan_Loai"] = "Tổng hợp lịch nghỉ"
    return cal


def build_month_calendar(
    year: int,
    month: int,
    holidays_map: dict[tuple[int, int], tuple[int, int]] | None = None,
    holiday_dates: pd.DataFrame | None = None,
    outage_dates: object = None,
    outage_count: int = 0,
    k_dict: dict[str, float] | None = None,
) -> pd.DataFrame:
    """Tạo bảng lịch chi tiết từng ngày trong tháng và tính hệ số ngày tương đương."""
    year, month = int(year), int(month)
    k = {**DEFAULT_K, **(k_dict or {})}
    hmap = default_holidays_map() if holidays_map is None else holidays_map

    n_days = calendar.monthrange(year, month)[1]
    dates = pd.date_range(f"{year:04d}-{month:02d}-01", periods=n_days, freq="D")
    cal = pd.DataFrame({"Ngày": dates})
    cal["Thứ"] = cal["Ngày"].dt.day_name()
    cal["Category"] = cal["Ngày"].apply(_weekday_category)
    cal["Nguon_Phan_Loai"] = "Lịch tuần"

    normalized = normalize_holiday_dates(holiday_dates)
    exact_month = normalized[(normalized["Ngày"].dt.year == year) & (normalized["Ngày"].dt.month == month)]
    if not exact_month.empty:
        mapping = dict(zip(exact_month["Ngày"], exact_month["Category"]))
        for idx, row in cal.iterrows():
            if row["Ngày"] in mapping:
                cal.at[idx, "Category"] = mapping[row["Ngày"]]
                cal.at[idx, "Nguon_Phan_Loai"] = "Ngày cụ thể"
        holiday_mode = "exact"
    else:
        tet, le = hmap.get((year, month), (0, 0))
        if month == 11 and year >= 2026 and le > 0:
            day_mask = cal["Ngày"].dt.day.eq(24)
            cal.loc[day_mask, ["Category", "Nguon_Phan_Loai"]] = ["Le", "Ngày Văn hóa Việt Nam"]
            le -= 1
        cal = _assign_legacy_holidays(cal, tet, le)
        holiday_mode = "legacy"

    exact_outages = parse_date_list(outage_dates, year=year, month=month)
    explicit_outages = isinstance(outage_dates, (list, tuple, set)) or (
        isinstance(outage_dates, str) and bool(outage_dates.strip())
    )
    cal["Cat_Dien"] = False
    cal["Nguon_Cat_Dien"] = "Không"
    if explicit_outages:
        mask = cal["Ngày"].isin(exact_outages)
        cal.loc[mask, "Cat_Dien"] = True
        cal.loc[mask, "Nguon_Cat_Dien"] = "Ngày cụ thể"
        outage_mode = "exact"
    else:
        count = max(0, min(int(outage_count or 0), n_days))
        if count > 0:
            candidates: list[int] = []
            for cat in ["Thuong", "T2", "T7", "CN", "Le", "Tet"]:
                candidates.extend(cal.index[cal["Category"] == cat].tolist())
            for idx in candidates[:count]:
                cal.at[idx, "Cat_Dien"] = True
                cal.at[idx, "Nguon_Cat_Dien"] = "Tổng hợp"
        outage_mode = "legacy"

    cal["k_Loai_Ngay"] = cal["Category"].map(lambda c: float(k.get(CATEGORY_K_KEYS[c], 1.0)))
    cal["k_Cat_Dien"] = cal["Cat_Dien"].map({True: float(k.get("CatDien", 0.5)), False: 1.0})
    cal["k_Cuoi"] = cal["k_Loai_Ngay"] * cal["k_Cat_Dien"]
    cal["Loại ngày"] = cal["Category"].map(CATEGORY_LABELS)
    cal.attrs["holiday_mode"] = holiday_mode
    cal.attrs["outage_mode"] = outage_mode
    return cal


def summarize_month_calendar(cal: pd.DataFrame) -> dict[str, Any]:
    counts = cal["Category"].value_counts().to_dict()
    so_thuong = int(counts.get("Thuong", 0))
    so_t2 = int(counts.get("T2", 0))
    so_t7 = int(counts.get("T7", 0))
    so_cn = int(counts.get("CN", 0))
    so_le = int(counts.get("Le", 0))
    so_tet = int(counts.get("Tet", 0))
    so_cat = int(cal["Cat_Dien"].sum())
    return {
        "So_Ngay_Lich": int(len(cal)),
        "So_Ngay_Thuong": so_thuong,
        "So_Ngay_T2": so_t2,
        "So_Ngay_T7": so_t7,
        "So_Ngay_CN": so_cn,
        "So_Ngay_Lam_Viec": so_thuong + so_t2,
        "So_Ngay_Nghi": so_t7 + so_cn + so_le + so_tet,
        "So_Ngay_Le_Nho": so_le,
        "So_Ngay_Tet_Am": so_tet,
        "So_Ngay_Cat_Dien": so_cat,
        "Ngay_Tuong_Duong": float(cal["k_Cuoi"].sum()),
    }


def compute_equivalent_days_df(
    df: pd.DataFrame,
    holidays_map: dict[tuple[int, int], tuple[int, int]] | None = None,
    holiday_dates: pd.DataFrame | None = None,
    outage_dates_map: dict[tuple[int, int], object] | None = None,
    k_dict: dict[str, float] | None = None,
) -> pd.DataFrame:
    """Bổ sung toàn bộ cột cơ cấu ngày và Ngay_Tuong_Duong cho DataFrame có Năm, Tháng."""
    out = df.copy()
    rows = []
    for _, row in out.iterrows():
        y, m = int(row["Năm"]), int(row["Tháng"])
        exact_out = (outage_dates_map or {}).get((y, m))
        if exact_out is None:
            for col in ["Ngày cắt điện cụ thể", "Ngay cat dien cu the"]:
                if col in out.columns and pd.notna(row.get(col)):
                    exact_out = row[col]
                    break
        outage_cnt = int(row.get("Số ngày cắt điện", 0) or 0) if pd.notna(row.get("Số ngày cắt điện", 0)) else 0
        cal = build_month_calendar(
            y, m,
            holidays_map=holidays_map,
            holiday_dates=holiday_dates,
            outage_dates=exact_out,
            outage_count=outage_cnt,
            k_dict=k_dict,
        )
        rows.append(summarize_month_calendar(cal))
    summary_df = pd.DataFrame(rows, index=out.index)
    for col in summary_df.columns:
        out[col] = summary_df[col]
    return out


def sensitivity_analysis_k(
    year: int,
    month: int,
    base_k: dict[str, float] | None = None,
    delta_range: Iterable[float] = (-0.10, -0.05, 0.0, 0.05, 0.10),
    holidays_map: dict[tuple[int, int], tuple[int, int]] | None = None,
    holiday_dates: pd.DataFrame | None = None,
) -> pd.DataFrame:
    """Phân tích độ nhạy ngày tương đương khi biến thiên từng hệ số k trong một tháng."""
    k0 = {**DEFAULT_K, **(base_k or {})}
    base_cal = build_month_calendar(year, month, holidays_map=holidays_map, holiday_dates=holiday_dates, k_dict=k0)
    base_d = float(base_cal["k_Cuoi"].sum())
    records = []
    for key in ["T2", "T7", "CN", "Le", "Tet", "CatDien"]:
        for delta in delta_range:
            k_mod = dict(k0)
            new_val = float(np.clip(k0[key] + delta, 0.05, 1.50))
            k_mod[key] = new_val
            cal = build_month_calendar(
                year, month, holidays_map=holidays_map, holiday_dates=holiday_dates, k_dict=k_mod
            )
            d_val = float(cal["k_Cuoi"].sum())
            records.append(
                {
                    "Hệ số": key,
                    "Giá trị gốc": k0[key],
                    "Mức thay đổi": delta,
                    "Giá trị thử": round(new_val, 3),
                    "Ngày tương đương": round(d_val, 4),
                    "Chênh lệch (ngày)": round(d_val - base_d, 4),
                    "Thay đổi (%)": round((d_val - base_d) / base_d * 100.0, 3) if base_d else 0.0,
                }
            )
    return pd.DataFrame(records)
