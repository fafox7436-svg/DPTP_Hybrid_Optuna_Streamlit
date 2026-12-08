"""Cấu hình nghiệp vụ, hệ số ngày tương đương, nhóm đặc trưng và không gian tìm kiếm Optuna.

Kế thừa các quy tắc đã xác nhận từ DPTP_TayNinh_v42:
- Hệ số k mặc định (hệ số giả định đầu vào, không phải hệ số kiểm chứng công tơ trừ khi cập nhật từ dữ liệu đo).
- Lịch nghỉ lễ/Tết mặc định 2023–2027, bao gồm Ngày Văn hóa Việt Nam 24/11 từ năm 2026 (Nghị quyết 28/2026/QH16).
"""
from __future__ import annotations

from dataclasses import dataclass, field, asdict
from typing import Any

# Cột chuẩn của hệ thống
COL_YEAR = "Năm"
COL_MONTH = "Tháng"
COL_ENERGY = "Tổng thương phẩm"
COL_DAYS = "Số ngày"
COL_TEMP = "Nhiệt độ TB"
COL_HUMID = "Độ ẩm"
COL_RAIN = "Lượng mưa"
COL_OUTAGE_COUNT = "Số ngày cắt điện"
COL_OUTAGE_DATES = "Ngày cắt điện cụ thể"
COL_STATUS = "Trạng thái"
COL_EQ_DAYS = "Ngay_Tuong_Duong"

# Cột bảng bản lưu ngày 14 (Snapshots)
COL_ISSUE_DATE = "Ngày phát hành"
COL_ESTIMATE_14 = "Ước thương phẩm tháng phát hành"
COL_TEMP_FCST = "Nhiệt độ dự báo"
COL_HUMID_FCST = "Độ ẩm dự báo"
COL_RAIN_FCST = "Lượng mưa dự báo"
COL_PLAN_EQ_DAYS = "Ngày tương đương kế hoạch"
SNAP_COLS = [
    COL_ISSUE_DATE,
    COL_ESTIMATE_14,
    COL_TEMP_FCST,
    COL_HUMID_FCST,
    COL_RAIN_FCST,
    COL_PLAN_EQ_DAYS,
]

# Hệ số ngày tương đương mặc định kế thừa từ v42 (giả định đầu vào)
DEFAULT_K: dict[str, float] = {
    "Thuong": 1.00,
    "T2": 0.95,
    "T7": 0.94,
    "CN": 0.79,
    "Le": 0.56,
    "Tet": 0.40,
    "CatDien": 0.50,
}

# Lịch nghỉ tổng hợp kế thừa từ v42 (có thể chỉnh sửa trên giao diện)
DEFAULT_HOLIDAYS: list[dict[str, int]] = [
    {"Năm": 2023, "Tháng": 1, "Tết Âm": 7, "Lễ Nhỏ": 1},
    {"Năm": 2023, "Tháng": 4, "Tết Âm": 0, "Lễ Nhỏ": 2},
    {"Năm": 2023, "Tháng": 5, "Tết Âm": 0, "Lễ Nhỏ": 3},
    {"Năm": 2023, "Tháng": 9, "Tết Âm": 0, "Lễ Nhỏ": 2},
    {"Năm": 2024, "Tháng": 1, "Tết Âm": 0, "Lễ Nhỏ": 1},
    {"Năm": 2024, "Tháng": 2, "Tết Âm": 7, "Lễ Nhỏ": 0},
    {"Năm": 2024, "Tháng": 4, "Tết Âm": 0, "Lễ Nhỏ": 3},
    {"Năm": 2024, "Tháng": 5, "Tết Âm": 0, "Lễ Nhỏ": 1},
    {"Năm": 2024, "Tháng": 9, "Tết Âm": 0, "Lễ Nhỏ": 2},
    {"Năm": 2025, "Tháng": 1, "Tết Âm": 7, "Lễ Nhỏ": 1},
    {"Năm": 2025, "Tháng": 2, "Tết Âm": 2, "Lễ Nhỏ": 0},
    {"Năm": 2025, "Tháng": 4, "Tết Âm": 0, "Lễ Nhỏ": 2},
    {"Năm": 2025, "Tháng": 5, "Tết Âm": 0, "Lễ Nhỏ": 2},
    {"Năm": 2025, "Tháng": 9, "Tết Âm": 0, "Lễ Nhỏ": 2},
    {"Năm": 2026, "Tháng": 1, "Tết Âm": 0, "Lễ Nhỏ": 1},
    {"Năm": 2026, "Tháng": 2, "Tết Âm": 7, "Lễ Nhỏ": 0},
    {"Năm": 2026, "Tháng": 4, "Tết Âm": 0, "Lễ Nhỏ": 3},
    {"Năm": 2026, "Tháng": 5, "Tết Âm": 0, "Lễ Nhỏ": 1},
    {"Năm": 2026, "Tháng": 9, "Tết Âm": 0, "Lễ Nhỏ": 2},
    {"Năm": 2026, "Tháng": 11, "Tết Âm": 0, "Lễ Nhỏ": 1},
    {"Năm": 2027, "Tháng": 1, "Tết Âm": 0, "Lễ Nhỏ": 1},
    {"Năm": 2027, "Tháng": 2, "Tết Âm": 7, "Lễ Nhỏ": 0},
    {"Năm": 2027, "Tháng": 4, "Tết Âm": 0, "Lễ Nhỏ": 2},
    {"Năm": 2027, "Tháng": 5, "Tết Âm": 0, "Lễ Nhỏ": 1},
    {"Năm": 2027, "Tháng": 9, "Tết Âm": 0, "Lễ Nhỏ": 2},
    {"Năm": 2027, "Tháng": 11, "Tết Âm": 0, "Lễ Nhỏ": 1},
]

# Điều 2 Nghị quyết 28/2026/QH16, có hiệu lực từ 01/07/2026

# Danh sách ngày lễ & Tết Âm lịch cụ thể (2023–2027) phục vụ đối chiếu điện ngày tính hệ số k_Tet và k_Le
def default_exact_holiday_rows(years: list[int]) -> list[dict[str, str]]:
    """Trả về danh sách ngày nghỉ Tết Âm lịch và Lễ chính thức của Việt Nam theo từng năm."""
    tet_ranges = {
        2023: ("2023-01-20", "2023-01-26"),
        2024: ("2024-02-08", "2024-02-14"),
        2025: ("2025-01-25", "2025-02-02"),
        2026: ("2026-02-14", "2026-02-22"),
        2027: ("2027-02-05", "2027-02-11"),
    }
    hung_kings = {
        2023: "2023-04-29",
        2024: "2024-04-18",
        2025: "2025-04-07",
        2026: "2026-04-26",
        2027: "2027-04-16",
    }
    import pandas as _pd

    rows: list[dict[str, str]] = []
    for y in sorted(set(int(yr) for yr in years)):
        rows.append({"Ngày": f"01/01/{y}", "Loại": "Lễ", "Ghi chú": "Tết Dương lịch"})
        rows.append({"Ngày": f"30/04/{y}", "Loại": "Lễ", "Ghi chú": "Giải phóng miền Nam"})
        rows.append({"Ngày": f"01/05/{y}", "Loại": "Lễ", "Ghi chú": "Quốc tế Lao động"})
        rows.append({"Ngày": f"02/09/{y}", "Loại": "Lễ", "Ghi chú": "Quốc khánh"})
        rows.append({"Ngày": f"03/09/{y}", "Loại": "Lễ", "Ghi chú": "Nghỉ Quốc khánh"})
        if y in hung_kings:
            d = _pd.Timestamp(hung_kings[y])
            rows.append({"Ngày": d.strftime("%d/%m/%Y"), "Loại": "Lễ", "Ghi chú": "Giỗ Tổ Hùng Vương"})
        if y in tet_ranges:
            start_s, end_s = tet_ranges[y]
            for idx, d in enumerate(_pd.date_range(start_s, end_s, freq="D"), 1):
                rows.append({"Ngày": d.strftime("%d/%m/%Y"), "Loại": "Tết", "Ghi chú": f"Tết Âm lịch ngày {idx}"})
        if y >= 2026:
            rows.append({"Ngày": f"24/11/{y}", "Loại": "Lễ", "Ghi chú": "Ngày Văn hóa Việt Nam (NQ 28/2026/QH16)"})
    return rows

def culture_day_rows(years: list[int]) -> list[dict[str, str]]:
    return [
        {"Ngày": f"24/11/{y}", "Loại": "Lễ", "Ghi chú": "Ngày Văn hóa Việt Nam (NQ 28/2026/QH16)"}
        for y in sorted(set(int(yr) for yr in years))
        if y >= 2026
    ]


# Nhóm đặc trưng đầu vào (có thể bật/tắt trên giao diện & dùng cho Ablation Study)
FEATURE_GROUPS: dict[str, list[str]] = {
    "time": ["Tháng", "Năm", "Mua_Nong", "Mua_Mua", "Month_Sin", "Month_Cos"],
    "equivalent_days": [
        "Ngay_Tuong_Duong",
        "So_Ngay_Lam_Viec",
        "So_Ngay_Nghi",
        "So_Ngay_Le_Nho",
        "So_Ngay_Tet_Am",
    ],
    "weather": ["Nhiệt độ TB", "Độ ẩm", "Lượng mưa"],
    "lags": [
        "Suất tháng t-2",
        "Suất cùng kỳ t-12",
        "Suất TB 3 tháng chốt",
        "Độ lệch chuẩn 3 tháng chốt",
    ],
    "estimate_14": ["Tăng trưởng từ số ước 14"],
}

FEATURE_GROUP_LABELS: dict[str, str] = {
    "time": "A. Thời gian & Mùa vụ",
    "equivalent_days": "B. Cơ cấu ngày tương đương",
    "weather": "C. Thời tiết (Nhiệt độ, Độ ẩm, Lượng mưa)",
    "lags": "D. Đặc trưng quá khứ (Lag & Rolling an toàn ngày 14)",
    "estimate_14": "E. Tín hiệu số ước ngày 14 (khi đủ ≥12 kỳ lưu)",
}

# Không gian tìm kiếm Optuna mặc định (kiểm soát overfitting cho chuỗi ~47–60 tháng)
DEFAULT_OPTUNA_SPACE: dict[str, tuple[float, float, str]] = {
    "n_estimators": (50, 250, "int"),
    "max_depth": (1, 3, "int"),
    "learning_rate": (0.01, 0.15, "float_log"),
    "min_child_weight": (1.0, 8.0, "float"),
    "subsample": (0.7, 1.0, "float"),
    "colsample_bytree": (0.7, 1.0, "float"),
    "reg_alpha": (0.0, 5.0, "float"),
    "reg_lambda": (0.5, 10.0, "float"),
}

# Tham số XGBoost mặc định (thận trọng, chống overfitting)
DEFAULT_XGB_PARAMS: dict[str, Any] = {
    "n_estimators": 100,
    "max_depth": 2,
    "learning_rate": 0.05,
    "min_child_weight": 3.0,
    "subsample": 0.85,
    "colsample_bytree": 0.85,
    "reg_alpha": 0.5,
    "reg_lambda": 2.0,
    "random_state": 42,
    "n_jobs": 1,
    "objective": "reg:squarederror",
}


@dataclass
class HybridConfig:
    """Cấu hình toàn diện cho mô hình Hybrid LR-XGBoost."""

    use_equivalent_days: bool = True
    use_log_transform: bool = True
    use_linear_trend: bool = True
    fit_intercept: bool = True
    feature_groups: dict[str, bool] = field(
        default_factory=lambda: {
            "time": True,
            "equivalent_days": False,
            "weather": True,
            "lags": True,
            "estimate_14": False,
        }
    )
    selected_features: list[str] | None = None
    include_rain: bool = False
    include_sin_cos: bool = True
    xgb_params: dict[str, Any] = field(default_factory=lambda: dict(DEFAULT_XGB_PARAMS))
    seed: int = 42
    weather_mode: str = "strict_historical_avg"  # 'strict_historical_avg' | 'simulated_file_weather'

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "HybridConfig":
        valid_fields = {f for f in cls.__dataclass_fields__}
        filtered = {k: v for k, v in (data or {}).items() if k in valid_fields}
        return cls(**filtered)
