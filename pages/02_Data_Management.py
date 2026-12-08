"""Trang 2 – Quản lý dữ liệu Excel (Upload toàn bộ / cập nhật tháng mới, kiểm tra chất lượng, versioning & khôi phục)."""
from __future__ import annotations

import sys
from pathlib import Path

_ROOT = str(Path(__file__).resolve().parent.parent)
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)


import pandas as pd
import streamlit as st

from src.config import COL_DAYS, COL_ENERGY, COL_HUMID, COL_MONTH, COL_RAIN, COL_TEMP, COL_YEAR
from src.data_loader import (
    clean_electricity_df,
    list_excel_sheets,
    merge_monthly_update,
    parse_snapshots_df,
    read_excel_sheet,
)
from src.data_validation import validate_electricity_data
from src.exporter import export_single_table_excel
from src.ui_helpers import init_page, invalidate_downstream_cache, render_cloud_storage_warning, prettify_df

store = init_page("02. Quản lý dữ liệu Excel", icon="🗂️")
st.title("🗂️ Trang 2 – Quản lý dữ liệu Excel")
render_cloud_storage_warning(store)

tab_upload, tab_snap, tab_versions = st.tabs(
    ["1. Nạp & Cập nhật Excel", "2. Bản lưu ngày 14 (Tùy chọn)", "3. Lịch sử phiên bản & Khôi phục"]
)

with tab_upload:
    mode = st.radio(
        "Chế độ nạp dữ liệu",
        [
            "Upload toàn bộ workbook lịch sử (tạo phiên bản mới)",
            "Upload file cập nhật tháng mới (bổ sung vào dữ liệu lịch sử hiện tại)",
        ],
        horizontal=True,
    )
    uploaded = st.file_uploader("Chọn tệp Excel (.xlsx)", type=["xlsx", "xls"], key="hist_excel_uploader")

    if uploaded is not None:
        raw_bytes = uploaded.getvalue()
        sheets = list_excel_sheets(raw_bytes)
        default_idx = next((i for i, s in enumerate(sheets) if "bang tinh" in s.lower()), 0)
        col_s1, col_s2 = st.columns([2, 1])
        chosen_sheet = col_s1.selectbox("Chọn Sheet dữ liệu", sheets, index=default_idx)
        header_row = col_s2.number_input("Dòng tiêu đề (0 = dòng đầu)", min_value=0, max_value=20, value=0)

        preview_df, _ = read_excel_sheet(raw_bytes, sheet_name=chosen_sheet, header_row=int(header_row))
        st.markdown("**Xem trước dữ liệu thô (10 dòng đầu):**")
        st.dataframe(preview_df.head(10), use_container_width=True)

        st.markdown("**Ánh xạ tên cột & Chọn biến mục tiêu:**")
        avail_cols = ["(Không dùng)"] + list(preview_df.columns)

        def _pick(label: str, default_name: str) -> str:
            idx = avail_cols.index(default_name) if default_name in avail_cols else 0
            return st.selectbox(label, avail_cols, index=idx)

        mc1, mc2, mc3, mc4 = st.columns(4)
        c_year = mc1.selectbox("Cột Năm", avail_cols, index=avail_cols.index(COL_YEAR) if COL_YEAR in avail_cols else 0)
        c_month = mc2.selectbox("Cột Tháng", avail_cols, index=avail_cols.index(COL_MONTH) if COL_MONTH in avail_cols else 0)
        c_target = mc3.selectbox("Biến mục tiêu (kWh)", avail_cols, index=avail_cols.index(COL_ENERGY) if COL_ENERGY in avail_cols else 0)
        c_days = mc4.selectbox("Cột Số ngày", avail_cols, index=avail_cols.index(COL_DAYS) if COL_DAYS in avail_cols else 0)

        mc5, mc6, mc7 = st.columns(3)
        c_temp = mc5.selectbox("Cột Nhiệt độ TB", avail_cols, index=avail_cols.index(COL_TEMP) if COL_TEMP in avail_cols else 0)
        c_humid = mc6.selectbox("Cột Độ ẩm", avail_cols, index=avail_cols.index(COL_HUMID) if COL_HUMID in avail_cols else 0)
        c_rain = mc7.selectbox("Cột Lượng mưa", avail_cols, index=avail_cols.index(COL_RAIN) if COL_RAIN in avail_cols else 0)

        mapping = {}
        for src_col, std_col in [
            (c_year, COL_YEAR),
            (c_month, COL_MONTH),
            (c_target, COL_ENERGY),
            (c_days, COL_DAYS),
            (c_temp, COL_TEMP),
            (c_humid, COL_HUMID),
            (c_rain, COL_RAIN),
        ]:
            if src_col != "(Không dùng)" and src_col != std_col:
                mapping[src_col] = std_col

        mapped_df = preview_df.rename(columns=mapping)
        cleaned_candidate = clean_electricity_df(mapped_df, target_col=COL_ENERGY)

        # Kiểm tra chất lượng dữ liệu trước khi xác nhận lưu
        report = validate_electricity_data(cleaned_candidate, require_target=True, target_col=COL_ENERGY)
        st.subheader("Kết quả kiểm tra chất lượng dữ liệu")
        if report.is_valid:
            st.success(f"Dữ liệu hợp lệ: **{report.total_rows} tháng** ({report.date_range}). {report.unit_assessment}")
        else:
            for err in report.errors:
                st.error(err)
        for warn in report.warnings:
            st.warning(warn)

        if report.outliers:
            with st.expander(f"Xem {len(report.outliers)} tháng ngoại lệ (IQR bình quân ngày)"):
                st.dataframe(pd.DataFrame(report.outliers), use_container_width=True, hide_index=True)

        # Cơ chế xác nhận trước khi ghi thêm hoặc thay thế
        overwrite_overlap = False
        if "bổ sung" in mode:
            overwrite_overlap = st.checkbox("Cho phép cập nhật lại các tháng đã trùng trong lịch sử", value=False)
        confirm = st.checkbox("Tôi xác nhận dữ liệu đúng đơn vị kWh và đồng ý lưu thành phiên bản mới (không ghi đè bản gốc).")
        note = st.text_input("Ghi chú phiên bản (tùy chọn)", value=f"Nạp từ {uploaded.name}")

        if st.button("Lưu dữ liệu vào hệ thống", type="primary", disabled=(not report.is_valid or not confirm)):
            final_df = cleaned_candidate
            if "bổ sung" in mode and st.session_state.get("cleaned_df") is not None:
                final_df, merge_stats = merge_monthly_update(
                    st.session_state["cleaned_df"], cleaned_candidate, overwrite_existing=overwrite_overlap
                )
                post_rep = validate_electricity_data(final_df, require_target=True)
                if not post_rep.is_valid:
                    st.error("Dữ liệu sau khi ghép bị lỗi: " + "; ".join(post_rep.errors))
                    st.stop()
                st.info(
                    f"Kết quả ghép: thêm mới {merge_stats['added']} tháng, cập nhật {merge_stats['updated']} tháng, "
                    f"tổng cộng {merge_stats['total_after']} tháng."
                )

            raw_tag = store.save_dataset_version(preview_df, kind="raw", filename=uploaded.name, note=note)
            clean_tag = store.save_dataset_version(final_df, kind="cleaned", filename=uploaded.name, note=note, version_tag=raw_tag)
            st.session_state["raw_df"] = preview_df
            st.session_state["cleaned_df"] = final_df
            st.session_state["dataset_meta"] = {
                "version_tag": clean_tag,
                "filename": uploaded.name,
                "n_rows": len(final_df),
                "date_range": validate_electricity_data(final_df).date_range,
            }
            invalidate_downstream_cache()
            st.success(f"Đã lưu thành công phiên bản nguyên gốc & đã xử lý: `{clean_tag}`!")
            st.rerun()

    # Hiển thị dữ liệu hiện hành và nút xuất Excel sau xử lý
    curr_df = st.session_state.get("cleaned_df")
    if curr_df is not None and not curr_df.empty:
        st.subheader("Dữ liệu đã xử lý hiện hành")
        st.dataframe(curr_df, use_container_width=True, height=320)
        st.download_button(
            "📥 Xuất dữ liệu sau xử lý (.xlsx)",
            data=export_single_table_excel(curr_df, sheet_name="Cleaned_Data"),
            file_name="DPTP_TayNinh_Cleaned_Data.xlsx",
            mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
        )

with tab_snap:
    st.markdown(
        """
Bản lưu ngày 14 chứa các thông tin **thực sự đã biết tại ngày 14 tháng $t-1$** khi phát hành dự báo tháng $t$:
`Ngày phát hành`, `Ước thương phẩm tháng phát hành`, `Nhiệt độ dự báo`, `Độ ẩm dự báo`, `Lượng mưa dự báo`, `Ngày tương đương kế hoạch`.
"""
    )
    snap_up = st.file_uploader("Upload bảng bản lưu ngày 14 (.xlsx)", type=["xlsx", "xls"], key="snap_uploader")
    if snap_up is not None:
        raw_snap, _ = read_excel_sheet(snap_up.getvalue())
        try:
            parsed_snap = parse_snapshots_df(raw_snap)
            st.success(f"Đã đọc hợp lệ **{len(parsed_snap)} kỳ** bản lưu ngày 14.")
            st.dataframe(parsed_snap.reset_index(), use_container_width=True)
            if st.button("Lưu bảng bản lưu ngày 14", type="primary"):
                store.save_dataset_version(parsed_snap.reset_index(), kind="snapshots", filename=snap_up.name, note="Bản lưu ngày 14")
                st.session_state["snapshots_df"] = parsed_snap
                st.success("Đã lưu bảng bản lưu ngày 14!")
        except Exception as exc:
            st.error(f"Bảng bản lưu ngày 14 không hợp lệ: {exc}")

with tab_versions:
    st.subheader("Lịch sử phiên bản dữ liệu đã lưu")
    ver_df = store.list_dataset_versions(kind="cleaned")
    if ver_df.empty:
        st.info("Chưa có phiên bản dữ liệu nào trong kho lưu trữ.")
    else:
        st.dataframe(prettify_df(ver_df), use_container_width=True, hide_index=True)
        sel_id = st.selectbox("Chọn ID phiên bản muốn khôi phục", ver_df["id"].tolist())
        if st.button("Khôi phục phiên bản đã chọn"):
            restored_df, restored_meta = store.load_dataset_version("cleaned", version_id=int(sel_id))
            if restored_df is not None:
                st.session_state["cleaned_df"] = restored_df
                st.session_state["dataset_meta"] = restored_meta
                invalidate_downstream_cache()
                st.success(f"Đã khôi phục phiên bản `{restored_meta.get('version_tag')}` ({len(restored_df)} tháng).")
                st.rerun()

    st.subheader("Sao lưu dữ liệu & cấu hình (Backup)")
    st.download_button(
        "💾 Tải bản sao lưu JSON (dữ liệu + hệ số k + best_params)",
        data=store.export_backup_json(),
        file_name="DPTP_TayNinh_Backup.json",
        mime="application/json",
    )
