"""Cơ chế bảo mật truy cập ứng dụng bằng mật khẩu qua st.secrets hoặc biến môi trường.

Nguyên tắc bảo mật:
- Không bao giờ lưu mật khẩu trong mã nguồn.
- Không ghi mật khẩu hoặc chuỗi kết nối DB ra log.
- Khi triển khai Cloud, cấu hình APP_PASSWORD trong Streamlit Secrets để khóa quyền truy cập.
"""
from __future__ import annotations

import hmac
import os


def get_configured_password() -> str | None:
    try:
        import streamlit as st

        if hasattr(st, "secrets") and "APP_PASSWORD" in st.secrets and str(st.secrets["APP_PASSWORD"]).strip():
            return str(st.secrets["APP_PASSWORD"]).strip()
    except Exception:
        pass
    env_pw = os.environ.get("APP_PASSWORD", "").strip()
    return env_pw or None


def verify_password(candidate: str, expected: str) -> bool:
    return hmac.compare_digest(candidate.encode("utf-8"), expected.encode("utf-8"))


def require_authentication() -> bool:
    """Chặn truy cập nếu APP_PASSWORD được cấu hình; cho qua trực tiếp khi chạy cục bộ không đặt mật khẩu."""
    import streamlit as st

    expected = get_configured_password()
    if not expected:
        return True

    if st.session_state.get("_authenticated", False):
        return True

    st.markdown("### 🔒 Đăng nhập Hệ thống Dự báo Điện thương phẩm Tây Ninh")
    st.info("Ứng dụng đang bật chế độ bảo vệ dữ liệu nghiệp vụ. Vui lòng nhập mật khẩu truy cập.")
    with st.form("login_form", clear_on_submit=True):
        pw = st.text_input("Mật khẩu truy cập", type="password")
        submitted = st.form_submit_button("Đăng nhập", type="primary")
        if submitted:
            if verify_password(pw, expected):
                st.session_state["_authenticated"] = True
                st.rerun()
            else:
                st.error("Mật khẩu không đúng. Vui lòng thử lại.")
    st.stop()
    return False
