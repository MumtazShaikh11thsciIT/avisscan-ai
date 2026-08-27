"""Checkpoint save/load/resume for Phase 7 training."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, Optional

import numpy as np
import torch

CHECKPOINT_FORMAT_VERSION = 1


class CheckpointError(Exception):
    """Raised when a checkpoint is missing, corrupt, or unsupported."""


def _default_json(obj):
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.floating,)):
        return float(obj)
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, torch.Tensor):
        return obj.tolist()
    raise TypeError(f"not JSON serializable: {type(obj)!r}")


def _sanitize(value):
    """Recursively convert numpy/torch scalars into plain Python values."""
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating,)):
        return float(value)
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, torch.Tensor):
        return value.item() if value.dim() == 0 else value.tolist()
    if isinstance(value, dict):
        return {k: _sanitize(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_sanitize(v) for v in value]
    return value


def save_checkpoint(
    path,
    *,
    epoch: int,
    global_step: int,
    model,
    optimizer,
    scheduler,
    config,
    best_val_metrics: Optional[Dict[str, Any]] = None,
    metrics_history: Optional[list] = None,
    threshold: Optional[float] = None,
    data_provenance: Optional[Dict[str, Any]] = None,
    rng_state: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Save a full training checkpoint and a human-readable sidecar JSON."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    ck: Dict[str, Any] = {
        "format_version": CHECKPOINT_FORMAT_VERSION,
        "epoch": int(epoch),
        "global_step": int(global_step),
        "model_state_dict": model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict() if optimizer is not None else None,
        "scheduler_state_dict": scheduler.state_dict() if scheduler is not None else None,
        "config": config.to_dict() if hasattr(config, "to_dict") else dict(config),
        "best_val_metrics": _sanitize(best_val_metrics),
        "metrics_history": _sanitize(metrics_history),
        "threshold": threshold,
        "data_provenance": _sanitize(data_provenance),
        "rng_state": rng_state,
    }
    torch.save(ck, path)
    _write_sidecar(path, ck)
    return ck


def _write_sidecar(path: Path, ck: Dict[str, Any]) -> None:
    side = {
        "format_version": ck["format_version"],
        "epoch": ck["epoch"],
        "global_step": ck["global_step"],
        "config": ck["config"],
        "best_val_metrics": ck["best_val_metrics"],
        "metrics_history": ck["metrics_history"],
        "threshold": ck["threshold"],
        "data_provenance": ck["data_provenance"],
    }
    side_path = path.with_suffix(".json")
    with open(side_path, "w", encoding="utf-8") as f:
        json.dump(side, f, indent=2, default=_default_json)


def load_checkpoint(path) -> Dict[str, Any]:
    """Load a checkpoint dict; raise :class:`CheckpointError` on any problem."""
    path = Path(path)
    if not path.is_file():
        raise CheckpointError(f"checkpoint not found: {path}")
    try:
        ck = torch.load(path, map_location="cpu", weights_only=False)
    except Exception as exc:
        raise CheckpointError(f"failed to load checkpoint {path}: {exc}") from exc
    if not isinstance(ck, dict) or ck.get("format_version") != CHECKPOINT_FORMAT_VERSION:
        raise CheckpointError(f"unsupported or corrupt checkpoint: {path}")
    return ck


def checkpoint_paths(run_dir) -> Dict[str, Path]:
    """Standard checkpoint filenames inside a run directory."""
    run_dir = Path(run_dir)
    return {"best": run_dir / "best.pt", "last": run_dir / "last.pt"}
