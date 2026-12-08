"""Lớp lưu trữ bền vững hợp nhất cho Cloud (PostgreSQL / Neon) và Cục bộ (SQLite + thư mục dự án).

Thiết kế tối giản cho vận hành Cloud (Streamlit Community Cloud + Neon PostgreSQL):
- Chỉ cần 1 chuỗi kết nối `DATABASE_URL` trong Streamlit Secrets (hoặc biến môi trường).
- Nếu chưa cấu hình `DATABASE_URL`, tự động dùng SQLite cục bộ tại `results/optuna_study.db`.
- Lưu bền vững toàn bộ: Optuna Study (RDBStorage), phiên bản dữ liệu Raw/Cleaned, cấu hình k,
  mô hình đã huấn luyện (model.joblib), best_params.json, run_metadata.json và sao lưu/khôi phục.
"""
from __future__ import annotations

import hashlib
import io
import json
import os
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pandas as pd
from sqlalchemy import Column, DateTime, Integer, LargeBinary, MetaData, String, Table, Text, create_engine, desc, select
from sqlalchemy.engine import Engine


BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"
MODELS_DIR = BASE_DIR / "models"
RESULTS_DIR = BASE_DIR / "results"
CONFIG_DIR = BASE_DIR / "config"

for _d in (DATA_DIR, MODELS_DIR, RESULTS_DIR, CONFIG_DIR):
    _d.mkdir(parents=True, exist_ok=True)


def resolve_database_url(explicit_url: str | None = None) -> str:
    """Ưu tiên DATABASE_URL từ tham số -> st.secrets -> biến môi trường -> SQLite cục bộ."""
    if explicit_url:
        return _normalize_pg_url(explicit_url)
    try:
        import streamlit as st

        if hasattr(st, "secrets") and "DATABASE_URL" in st.secrets and st.secrets["DATABASE_URL"]:
            return _normalize_pg_url(str(st.secrets["DATABASE_URL"]))
    except Exception:
        pass
    env_url = os.environ.get("DATABASE_URL", "").strip()
    if env_url:
        return _normalize_pg_url(env_url)
    sqlite_path = (RESULTS_DIR / "optuna_study.db").resolve()
    return f"sqlite:///{sqlite_path.as_posix()}"


def _normalize_pg_url(url: str) -> str:
    u = url.strip()
    if u.startswith("postgres://"):
        u = "postgresql://" + u[len("postgres://") :]
    return u


def is_cloud_postgres(url: str) -> bool:
    return url.startswith("postgresql")


class PersistentStore:
    """Quản lý lưu trữ phiên bản dữ liệu, cấu hình, mô hình và sao lưu trên RDB (PostgreSQL/SQLite)."""

    def __init__(self, database_url: str | None = None):
        self.database_url = resolve_database_url(database_url)
        connect_args = {"check_same_thread": False} if self.database_url.startswith("sqlite") else {}
        self.engine: Engine = create_engine(self.database_url, future=True, pool_pre_ping=True, connect_args=connect_args)
        self.metadata = MetaData()
        self.datasets_table = Table(
            "app_datasets",
            self.metadata,
            Column("id", Integer, primary_key=True, autoincrement=True),
            Column("version_tag", String(64), nullable=False, index=True),
            Column("kind", String(32), nullable=False),  # 'raw' | 'cleaned' | 'snapshots'
            Column("filename", String(255), nullable=False),
            Column("sha256", String(64), nullable=False),
            Column("n_rows", Integer, nullable=False),
            Column("date_range", String(64), nullable=False),
            Column("note", Text, nullable=True),
            Column("csv_payload", Text, nullable=False),
            Column("created_at", DateTime, nullable=False),
        )
        self.artifacts_table = Table(
            "app_artifacts",
            self.metadata,
            Column("id", Integer, primary_key=True, autoincrement=True),
            Column("artifact_key", String(128), nullable=False, index=True),  # 'hybrid_model', 'k_config', 'best_params', etc.
            Column("version_tag", String(64), nullable=False),
            Column("mime_type", String(64), nullable=False),
            Column("metadata_json", Text, nullable=True),
            Column("blob_payload", LargeBinary, nullable=False),
            Column("created_at", DateTime, nullable=False),
        )
        self.metadata.create_all(self.engine)

    def backend_label(self) -> str:
        if is_cloud_postgres(self.database_url):
            return "PostgreSQL Cloud (Bền vững sau khởi động lại)"
        return "SQLite Cục bộ (results/optuna_study.db)"

    def save_dataset_version(
        self,
        df: pd.DataFrame,
        kind: str,
        filename: str,
        note: str = "",
        version_tag: str | None = None,
    ) -> str:
        """Lưu một phiên bản dữ liệu (raw / cleaned / snapshots) kèm checksum SHA-256."""
        now = datetime.now(timezone.utc)
        tag = version_tag or f"v_{now.strftime('%Y%m%d_%H%M%S')}"
        csv_text = df.to_csv(index=False)
        digest = hashlib.sha256(csv_text.encode("utf-8")).hexdigest()

        date_range = ""
        if "Năm" in df.columns and "Tháng" in df.columns and not df.empty:
            ordered = df.sort_values(["Năm", "Tháng"])
            date_range = (
                f"{int(ordered['Tháng'].iloc[0]):02d}/{int(ordered['Năm'].iloc[0])}"
                f" → {int(ordered['Tháng'].iloc[-1]):02d}/{int(ordered['Năm'].iloc[-1])}"
            )

        with self.engine.begin() as conn:
            conn.execute(
                self.datasets_table.insert().values(
                    version_tag=tag,
                    kind=kind,
                    filename=filename,
                    sha256=digest,
                    n_rows=int(len(df)),
                    date_range=date_range,
                    note=note,
                    csv_payload=csv_text,
                    created_at=now,
                )
            )
        # Đồng bộ bản sao cục bộ để dễ kiểm tra/sao lưu
        local_path = DATA_DIR / f"{kind}_{tag}.csv"
        local_path.write_text(csv_text, encoding="utf-8")
        return tag

    def list_dataset_versions(self, kind: str | None = None) -> pd.DataFrame:
        stmt = select(
            self.datasets_table.c.id,
            self.datasets_table.c.version_tag,
            self.datasets_table.c.kind,
            self.datasets_table.c.filename,
            self.datasets_table.c.n_rows,
            self.datasets_table.c.date_range,
            self.datasets_table.c.note,
            self.datasets_table.c.created_at,
        ).order_by(desc(self.datasets_table.c.id))
        if kind:
            stmt = stmt.where(self.datasets_table.c.kind == kind)
        with self.engine.connect() as conn:
            rows = conn.execute(stmt).mappings().all()
        return pd.DataFrame([dict(r) for r in rows])

    def load_dataset_version(self, kind: str = "cleaned", version_id: int | None = None) -> tuple[pd.DataFrame | None, dict[str, Any]]:
        stmt = select(self.datasets_table).where(self.datasets_table.c.kind == kind)
        if version_id is not None:
            stmt = stmt.where(self.datasets_table.c.id == int(version_id))
        else:
            stmt = stmt.order_by(desc(self.datasets_table.c.id)).limit(1)
        with self.engine.connect() as conn:
            row = conn.execute(stmt).mappings().first()
        if not row:
            return None, {}
        df = pd.read_csv(io.StringIO(row["csv_payload"]))
        meta = {
            "id": row["id"],
            "version_tag": row["version_tag"],
            "filename": row["filename"],
            "n_rows": row["n_rows"],
            "date_range": row["date_range"],
            "sha256": row["sha256"],
            "created_at": row["created_at"].isoformat() if row["created_at"] else "",
        }
        return df, meta

    def save_artifact(
        self,
        artifact_key: str,
        payload_bytes: bytes,
        mime_type: str = "application/octet-stream",
        metadata: dict[str, Any] | None = None,
        version_tag: str | None = None,
    ) -> str:
        now = datetime.now(timezone.utc)
        tag = version_tag or f"v_{now.strftime('%Y%m%d_%H%M%S')}"
        with self.engine.begin() as conn:
            conn.execute(
                self.artifacts_table.insert().values(
                    artifact_key=artifact_key,
                    version_tag=tag,
                    mime_type=mime_type,
                    metadata_json=json.dumps(metadata or {}, ensure_ascii=False),
                    blob_payload=payload_bytes,
                    created_at=now,
                )
            )
        return tag

    def load_latest_artifact(self, artifact_key: str) -> tuple[bytes | None, dict[str, Any]]:
        stmt = (
            select(self.artifacts_table)
            .where(self.artifacts_table.c.artifact_key == artifact_key)
            .order_by(desc(self.artifacts_table.c.id))
            .limit(1)
        )
        with self.engine.connect() as conn:
            row = conn.execute(stmt).mappings().first()
        if not row:
            return None, {}
        meta = json.loads(row["metadata_json"] or "{}")
        meta["version_tag"] = row["version_tag"]
        meta["created_at"] = row["created_at"].isoformat() if row["created_at"] else ""
        return bytes(row["blob_payload"]), meta

    def list_artifacts(self, artifact_key: str | None = None) -> pd.DataFrame:
        stmt = select(
            self.artifacts_table.c.id,
            self.artifacts_table.c.artifact_key,
            self.artifacts_table.c.version_tag,
            self.artifacts_table.c.mime_type,
            self.artifacts_table.c.metadata_json,
            self.artifacts_table.c.created_at,
        ).order_by(desc(self.artifacts_table.c.id))
        if artifact_key:
            stmt = stmt.where(self.artifacts_table.c.artifact_key == artifact_key)
        with self.engine.connect() as conn:
            rows = conn.execute(stmt).mappings().all()
        return pd.DataFrame([dict(r) for r in rows])

    def export_backup_json(self) -> bytes:
        """Tạo bản sao lưu toàn bộ cấu hình & dữ liệu gần nhất dạng JSON (không chứa mật khẩu)."""
        cleaned_df, cleaned_meta = self.load_dataset_version("cleaned")
        snap_df, snap_meta = self.load_dataset_version("snapshots")
        k_bytes, k_meta = self.load_latest_artifact("k_config")
        bp_bytes, bp_meta = self.load_latest_artifact("best_params")
        payload = {
            "exported_at": datetime.now(timezone.utc).isoformat(),
            "cleaned_meta": cleaned_meta,
            "cleaned_csv": cleaned_df.to_csv(index=False) if cleaned_df is not None else None,
            "snapshots_meta": snap_meta,
            "snapshots_csv": snap_df.to_csv(index=False) if snap_df is not None else None,
            "k_config": json.loads(k_bytes.decode("utf-8")) if k_bytes else None,
            "best_params": json.loads(bp_bytes.decode("utf-8")) if bp_bytes else None,
        }
        return json.dumps(payload, ensure_ascii=False, indent=2).encode("utf-8")
