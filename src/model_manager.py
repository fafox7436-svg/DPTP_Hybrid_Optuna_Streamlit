"""Quản lý lưu và nạp mô hình Hybrid đã huấn luyện, best_params.json, config.json, run_metadata.json."""
from __future__ import annotations

import io
import json
import platform
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import importlib
import joblib

from .config import HybridConfig
from .hybrid_model import HybridLRXGBModel
from .storage import MODELS_DIR, PersistentStore


def collect_library_versions() -> dict[str, str]:
    versions = {"python": platform.python_version()}
    for label, mod_name in [
        ("pandas", "pandas"),
        ("numpy", "numpy"),
        ("scikit-learn", "sklearn"),
        ("xgboost", "xgboost"),
        ("optuna", "optuna"),
        ("joblib", "joblib"),
    ]:
        try:
            m = importlib.import_module(mod_name)
            versions[label] = str(getattr(m, "__version__", "installed"))
        except Exception:
            versions[label] = "unavailable"
    return versions


def save_trained_bundle(
    model: HybridLRXGBModel,
    config: HybridConfig,
    best_params: dict[str, Any],
    dataset_version: str,
    metrics_summary: dict[str, Any] | None = None,
    last_closed_period: str = "",
    store: PersistentStore | None = None,
    output_dir: Path | None = None,
) -> dict[str, Any]:
    """Lưu đồng thời ra đĩa cục bộ và PersistentStore (PostgreSQL/SQLite) để không mất khi Cloud khởi động lại."""
    out_dir = output_dir or MODELS_DIR
    out_dir.mkdir(parents=True, exist_ok=True)

    trained_at = datetime.now(timezone.utc).isoformat()
    metadata: dict[str, Any] = {
        "trained_at_utc": trained_at,
        "dataset_version": dataset_version,
        "last_closed_period": last_closed_period,
        "feature_cols": list(model.feature_cols_),
        "trend_coefficients": model.trend_coefficients(),
        "metrics_summary": metrics_summary or {},
        "library_versions": collect_library_versions(),
    }

    # 1. Lưu cục bộ các tệp chuẩn theo yêu cầu
    model_path = out_dir / "model.joblib"
    joblib.dump(model, model_path)
    (out_dir / "best_params.json").write_text(json.dumps(best_params, ensure_ascii=False, indent=2), encoding="utf-8")
    (out_dir / "config.json").write_text(json.dumps(config.to_dict(), ensure_ascii=False, indent=2), encoding="utf-8")
    (out_dir / "run_metadata.json").write_text(json.dumps(metadata, ensure_ascii=False, indent=2), encoding="utf-8")

    # 2. Lưu bền vững vào RDB (Cloud PostgreSQL / SQLite)
    if store is not None:
        buf = io.BytesIO()
        joblib.dump(model, buf)
        store.save_artifact("hybrid_model", buf.getvalue(), mime_type="application/octet-stream", metadata=metadata)
        store.save_artifact(
            "best_params",
            json.dumps(best_params, ensure_ascii=False).encode("utf-8"),
            mime_type="application/json",
            metadata={"dataset_version": dataset_version},
        )
        store.save_artifact(
            "hybrid_config",
            json.dumps(config.to_dict(), ensure_ascii=False).encode("utf-8"),
            mime_type="application/json",
            metadata={"dataset_version": dataset_version},
        )
        store.save_artifact(
            "run_metadata",
            json.dumps(metadata, ensure_ascii=False).encode("utf-8"),
            mime_type="application/json",
        )
    return metadata


def load_trained_bundle(
    store: PersistentStore | None = None,
    input_dir: Path | None = None,
) -> tuple[HybridLRXGBModel | None, HybridConfig | None, dict[str, Any], dict[str, Any]]:
    """Nạp mô hình đã huấn luyện (ưu tiên từ PersistentStore trên Cloud, fallback sang thư mục models/)."""
    in_dir = input_dir or MODELS_DIR
    if store is not None:
        model_bytes, meta = store.load_latest_artifact("hybrid_model")
        if model_bytes is not None:
            model = joblib.load(io.BytesIO(model_bytes))
            bp_bytes, _ = store.load_latest_artifact("best_params")
            cfg_bytes, _ = store.load_latest_artifact("hybrid_config")
            best_params = json.loads(bp_bytes.decode("utf-8")) if bp_bytes else {}
            cfg = HybridConfig.from_dict(json.loads(cfg_bytes.decode("utf-8"))) if cfg_bytes else model.config
            return model, cfg, best_params, meta

    model_path = in_dir / "model.joblib"
    if model_path.exists():
        model = joblib.load(model_path)
        bp_path = in_dir / "best_params.json"
        cfg_path = in_dir / "config.json"
        meta_path = in_dir / "run_metadata.json"
        best_params = json.loads(bp_path.read_text(encoding="utf-8")) if bp_path.exists() else {}
        cfg = HybridConfig.from_dict(json.loads(cfg_path.read_text(encoding="utf-8"))) if cfg_path.exists() else model.config
        meta = json.loads(meta_path.read_text(encoding="utf-8")) if meta_path.exists() else {}
        return model, cfg, best_params, meta

    return None, None, {}, {}
