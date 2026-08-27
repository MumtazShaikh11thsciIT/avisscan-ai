"""Training configuration for the AviScan Phase 7 pipeline."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from typing import Any, Dict, Mapping, Optional


class TrainConfigError(ValueError):
    """Raised when a TrainConfig is invalid."""


def _default_json(obj):
    import numpy as np
    import torch

    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.floating,)):
        return float(obj)
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, torch.Tensor):
        return obj.tolist()
    raise TypeError(f"not JSON serializable: {type(obj)!r}")


@dataclass
class TrainConfig:
    """Reproducible configuration for a Phase 7 training run.

    Defaults are chosen for deterministic, CPU-friendly behaviour on the
    IDRiD development dataset.
    """

    # -- data / split -------------------------------------------------------
    val_frac: float = 0.2
    split_seed: int = 42
    img_size: int = 224
    lesion_mask_size: int = 7
    #: Serialized :class:`aviscan.aug.optical.OpticalAugmentationConfig` (or None).
    aug_config: Optional[Dict[str, Any]] = None

    # -- training -----------------------------------------------------------
    seed: int = 42
    epochs: int = 50
    batch_size: int = 16
    lr: float = 1e-4
    weight_decay: float = 0.0
    grad_clip_norm: float = 1.0
    lambda_aux: float = 0.1
    classifier_dropout: float = 0.0

    # -- model --------------------------------------------------------------
    pretrained: bool = False
    attention_hidden: int = 64
    normalize_input: bool = True

    # -- schedule / stopping ------------------------------------------------
    scheduler_patience: int = 5
    scheduler_factor: float = 0.5
    early_stop_patience: int = 10
    min_delta: float = 1e-4

    # -- threshold / checkpoint ---------------------------------------------
    threshold: Optional[float] = None  # None = auto Youden on validation
    run_dir: Optional[str] = None
    checkpoint_every: int = 1

    # -- misc ---------------------------------------------------------------
    amp: bool = False
    device: str = "cpu"
    resume_from: Optional[str] = None

    # -- derived (set at runtime from the train split) -----------------------
    pos_weight: Optional[float] = None

    def __post_init__(self) -> None:
        self.validate()

    def validate(self) -> None:
        if not isinstance(self.seed, int):
            raise TrainConfigError("seed must be an int")
        if self.epochs < 1:
            raise TrainConfigError("epochs must be >= 1")
        if self.batch_size < 1:
            raise TrainConfigError("batch_size must be >= 1")
        if self.lr <= 0:
            raise TrainConfigError("lr must be > 0")
        if self.weight_decay < 0:
            raise TrainConfigError("weight_decay must be >= 0")
        if self.grad_clip_norm < 0:
            raise TrainConfigError("grad_clip_norm must be >= 0")
        if self.lambda_aux < 0:
            raise TrainConfigError("lambda_aux must be >= 0")
        if not (0.0 <= self.classifier_dropout < 1.0):
            raise TrainConfigError("classifier_dropout must be in [0, 1)")
        if not (0.0 < self.val_frac < 1.0):
            raise TrainConfigError("val_frac must be in (0, 1)")
        if self.img_size < 1:
            raise TrainConfigError("img_size must be >= 1")
        if self.lesion_mask_size < 1:
            raise TrainConfigError("lesion_mask_size must be >= 1")
        if self.threshold is not None and not (0.0 <= self.threshold <= 1.0):
            raise TrainConfigError("threshold must be in [0, 1] or None")
        if self.early_stop_patience < 0:
            raise TrainConfigError("early_stop_patience must be >= 0")
        if self.scheduler_patience < 0:
            raise TrainConfigError("scheduler_patience must be >= 0")
        if not (0.0 < self.scheduler_factor <= 1.0):
            raise TrainConfigError("scheduler_factor must be in (0, 1]")

    # -- serialization -------------------------------------------------------
    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "TrainConfig":
        return cls(**dict(data))

    def to_json(self, path) -> None:
        with open(path, "w", encoding="utf-8") as f:
            json.dump(self.to_dict(), f, indent=2, default=_default_json)

    @classmethod
    def from_json(cls, path) -> "TrainConfig":
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)
        return cls.from_dict(data)

    def model_kwargs(self) -> Dict[str, Any]:
        """Keyword arguments for :class:`AviScanReferralModel`."""
        return {
            "pretrained": self.pretrained,
            "attention_hidden": self.attention_hidden,
            "classifier_dropout": self.classifier_dropout,
            "normalize_input": self.normalize_input,
        }
