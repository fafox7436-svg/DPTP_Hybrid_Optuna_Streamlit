"""Kiểm thử giao diện Streamlit (AppTest) cho app.py và các trang chính."""
from __future__ import annotations

from pathlib import Path

from streamlit.testing.v1 import AppTest

ROOT = Path(__file__).resolve().parent.parent


def test_17_streamlit_app_and_pages_render_without_exception():
    for rel_path in [
        "app.py",
        "pages/01_Dashboard.py",
        "pages/02_Data_Management.py",
        "pages/04_Hybrid_Model.py",
        "pages/05_Optuna_Optimization.py",
        "pages/06_Model_Evaluation.py",
        "pages/07_Model_Explainability.py",
        "pages/08_Monthly_Forecasting.py",
        "pages/09_Orange_Comparison.py",
        "pages/10_Guide_And_Glossary.py",
    ]:
        at = AppTest.from_file(str(ROOT / rel_path), default_timeout=25)
        at.run()
        assert not at.exception, f"Trang {rel_path} gặp lỗi: {at.exception}"
