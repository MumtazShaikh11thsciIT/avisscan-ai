"""Phase 7 training dataset and data-loader layer.

Builds an IDRiD-only development manifest (official train subset, patient-
level split), wraps it in a torch ``Dataset`` producing tensors for the
model, and provides DataLoaders with strict isolation/leakage guards.

Reuses the existing Phase 2/4 machinery (never modified):
  - ``preprocess_image`` for loading/preprocessing
  - ``apply_optical_augmentation`` for deterministic augmentation
  - ``load_lesion_masks`` availability semantics (key presence)
  - ``split_manifest`` / ``validate_manifest`` / ``check_patient_leakage``
"""

from __future__ import annotations

import dataclasses
import os
from dataclasses import dataclass
from typing import Any, Dict, Mapping, Optional, Tuple

import numpy as np
import torch

from ..aug.optical import OpticalAugmentationConfig, apply_optical_augmentation
from ..data.datasets import assert_external_isolation, load_idrid
from ..data.loading import preprocess_image
from ..data.manifest import DatasetManifest, patient_key
from ..data.split import split_manifest
from ..data.validation import check_patient_leakage, detect_duplicates, validate_manifest
from ..models.attention import load_lesion_masks
from .losses import pos_weight_from_counts


class TrainingDataError(Exception):
    """Raised when training-data integrity/safety guards fail."""


@dataclass
class DevelopmentData:
    """Development (train/val) split plus the preserved official test set."""

    train: DatasetManifest
    val: DatasetManifest
    official_test: DatasetManifest
    stats: Dict[str, Any]
    pos_weight: float


# ---------------------------------------------------------------------------
# Reporting
# ---------------------------------------------------------------------------


def report_class_distribution(manifest: DatasetManifest) -> Dict[str, Any]:
    """Count referral labels and report the class distribution."""
    counts = {0: 0, 1: 0}
    for rec in manifest:
        if rec.referral_label is not None:
            counts[rec.referral_label] += 1
    total = counts[0] + counts[1]
    return {
        0: counts[0],
        1: counts[1],
        "n_neg": counts[0],
        "n_pos": counts[1],
        "total": total,
        "pos_frac": (counts[1] / total) if total else 0.0,
    }


def lesion_coverage(manifest: DatasetManifest) -> Dict[str, Any]:
    """Fraction of records for which each lesion-mask key is present."""
    keys: Dict[str, int] = {}
    total = len(manifest)
    for rec in manifest:
        for k in rec.metadata.get("lesion_masks", {}):
            keys[k] = keys.get(k, 0) + 1
    return {k: (v / total if total else 0.0) for k, v in sorted(keys.items())}


# ---------------------------------------------------------------------------
# Safety guards
# ---------------------------------------------------------------------------


def assert_source_purity(manifest: DatasetManifest, source: str) -> None:
    """Fail if the manifest mixes datasets or contains external/test records."""
    if len(manifest) == 0:
        raise TrainingDataError("development manifest is empty")
    sources = manifest.sources()
    if sources != {source}:
        raise TrainingDataError(
            f"development manifest must contain only source {source!r}, got {sources}"
        )
    for rec in manifest:
        if rec.metadata.get("external_validation"):
            raise TrainingDataError(
                "external-validation record found in the development set "
                f"(image {rec.image_path})"
            )
        if rec.metadata.get("official_split") == "test":
            raise TrainingDataError(
                f"official test-set record found in development data: {rec.image_path}"
            )


def assert_no_duplicates(manifest: DatasetManifest) -> None:
    """Fail if any normalized image path appears more than once."""
    dups = detect_duplicates(manifest)
    if dups:
        raise TrainingDataError(f"duplicate images found: {len(dups)} duplicate path(s)")


def assert_no_patient_leakage(train: DatasetManifest, val: DatasetManifest) -> None:
    """Fail if any patient or image path spans both train and val."""
    combined = DatasetManifest(list(train) + list(val))
    report = check_patient_leakage(combined)
    if not report.is_valid:
        raise TrainingDataError(f"patient leakage between train/val: {report.summary()}")
    train_patients = {patient_key(r) for r in train}
    val_patients = {patient_key(r) for r in val}
    overlap = train_patients & val_patients
    if overlap:
        raise TrainingDataError(f"train/val patient overlap: {sorted(overlap)[:5]}")
    train_paths = {os.path.normcase(os.path.abspath(r.image_path)) for r in train}
    val_paths = {os.path.normcase(os.path.abspath(r.image_path)) for r in val}
    if train_paths & val_paths:
        raise TrainingDataError("train/val image-path overlap detected")


def guard_messidor2_excluded(
    dev_manifest: DatasetManifest,
    messidor2_manifest: Optional[DatasetManifest] = None,
) -> None:
    """Ensure Messidor-2 can never enter training/development data.

    Source purity is already enforced by :func:`assert_source_purity`; if a
    Messidor-2 manifest is available, additionally run the Phase 4
    ``assert_external_isolation`` as defense-in-depth.
    """
    if messidor2_manifest is not None and len(messidor2_manifest) > 0:
        try:
            assert_external_isolation(dev_manifest, messidor2_manifest)
        except ValueError as exc:
            raise TrainingDataError(f"Messidor-2 isolation violation: {exc}") from exc


# ---------------------------------------------------------------------------
# Development-manifest construction
# ---------------------------------------------------------------------------


def build_development(
    manifest: DatasetManifest,
    *,
    source: str = "idrid",
    val_frac: float = 0.2,
    split_seed: int = 42,
    check_images: bool = True,
) -> DevelopmentData:
    """Split a source manifest into patient-level train/val.

    Records with ``metadata["official_split"] == "test"`` (e.g. the official
    IDRiD 103-image test subset) are preserved untouched in
    ``official_test`` and never enter the loaders. Enforces all safety
    guards.
    """
    dev = manifest.filter(
        lambda r: r.source == source
        and r.metadata.get("official_split", "train") == "train"
    )
    official_test = manifest.filter(
        lambda r: r.source == source and r.metadata.get("official_split") == "test"
    )
    assert_source_purity(dev, source)
    assert_no_duplicates(dev)
    report = validate_manifest(dev, check_images=check_images)
    if not report.is_valid:
        raise TrainingDataError(f"development manifest invalid: {report.summary()}")

    splits = split_manifest(
        dev,
        train_frac=1.0 - val_frac,
        val_frac=val_frac,
        test_frac=0.0,
        seed=split_seed,
    )
    train, val = splits["train"], splits["val"]
    if len(splits["test"]) != 0:
        raise TrainingDataError("unexpected test split produced (test_frac must be 0)")
    if len(val) == 0:
        raise TrainingDataError("validation split is empty; increase dataset size")
    assert_no_patient_leakage(train, val)

    dist = report_class_distribution(train)
    pos_weight = pos_weight_from_counts(dist[0], dist[1])
    stats = {
        "source": source,
        "n_manifest": len(manifest),
        "n_dev": len(dev),
        "n_train": len(train),
        "n_val": len(val),
        "n_official_test": len(official_test),
        "train_distribution": dist,
        "val_distribution": report_class_distribution(val),
        "lesion_coverage_train": lesion_coverage(train),
        "val_frac": val_frac,
        "split_seed": split_seed,
    }
    return DevelopmentData(
        train=train,
        val=val,
        official_test=official_test,
        stats=stats,
        pos_weight=pos_weight,
    )


def build_idrid_development_manifest(
    idrid_root: str,
    *,
    val_frac: float = 0.2,
    split_seed: int = 42,
    check_images: bool = True,
) -> DevelopmentData:
    """Load IDRiD and build the patient-level train/val development split."""
    manifest = load_idrid(idrid_root, check_images=check_images)
    return build_development(
        manifest,
        source="idrid",
        val_frac=val_frac,
        split_seed=split_seed,
        check_images=check_images,
    )


# ---------------------------------------------------------------------------
# torch Dataset + DataLoaders
# ---------------------------------------------------------------------------


class AviScanTrainingDataset(torch.utils.data.Dataset):
    """torch ``Dataset`` over a development manifest.

    Each sample is a dict of tensors:

    - ``image``: ``(3, H, W)`` float32 in [0, 1]
    - ``referral``: scalar int64 (0 = no referral, 1 = referral)
    - ``masks``: ``(4, M, M)`` float32 in [0, 1] (lesion masks)
    - ``available``: ``(4,)`` bool (key-presence availability)
    - ``record_index``: scalar int64
    - ``patient_id``: str
    """

    def __init__(
        self,
        manifest,
        *,
        size: int = 224,
        augment_config=None,
        lesion_mask_size: int = 7,
        cache_images: bool = True,
        aug_base_seed: int = 0,
    ) -> None:
        self.records = list(manifest)
        self.size = int(size)
        self.lesion_mask_size = int(lesion_mask_size)
        self.cache_images = bool(cache_images)
        self.aug_base_seed = int(aug_base_seed)
        self._aug_cfg: Optional[OpticalAugmentationConfig] = None
        if augment_config:
            if isinstance(augment_config, OpticalAugmentationConfig):
                self._aug_cfg = augment_config
            elif isinstance(augment_config, Mapping):
                self._aug_cfg = OpticalAugmentationConfig.from_dict(dict(augment_config))
            else:
                raise TypeError(
                    "augment_config must be an OpticalAugmentationConfig or a dict"
                )
        self._cache: Dict[int, torch.Tensor] = {}

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, index: int) -> Dict[str, Any]:
        record = self.records[index]
        image = self._cache.get(index)
        if image is None:
            if self._aug_cfg is not None:
                arr = preprocess_image(record.image_path, size=self.size, to_tensor=False)
                cfg = dataclasses.replace(self._aug_cfg, seed=self.aug_base_seed + index)
                arr = apply_optical_augmentation(arr, cfg)
                image = torch.from_numpy(np.ascontiguousarray(arr))
            else:
                image = preprocess_image(record.image_path, size=self.size, to_tensor=True)
            if self.cache_images:
                self._cache[index] = image
        lm = load_lesion_masks(record, size=self.lesion_mask_size)
        return {
            "image": image,
            "referral": torch.tensor(int(record.referral_label), dtype=torch.long),
            "masks": lm.masks,
            "available": lm.available,
            "record_index": torch.tensor(int(index), dtype=torch.long),
            "patient_id": record.patient_id or record.image_path,
        }


def make_train_val_loaders(
    train_manifest,
    val_manifest,
    *,
    batch_size: int,
    seed: int,
    augment_config=None,
    size: int = 224,
    lesion_mask_size: int = 7,
    num_workers: int = 0,
    cache_images: bool = True,
) -> Tuple[torch.utils.data.DataLoader, torch.utils.data.DataLoader]:
    """Build training and validation DataLoaders.

    Training is shuffled with a seeded generator for reproducibility; the
    validation loader is deterministic and never augmented.
    """
    train_ds = AviScanTrainingDataset(
        train_manifest,
        size=size,
        augment_config=augment_config,
        lesion_mask_size=lesion_mask_size,
        cache_images=cache_images,
    )
    val_ds = AviScanTrainingDataset(
        val_manifest,
        size=size,
        augment_config=None,
        lesion_mask_size=lesion_mask_size,
        cache_images=cache_images,
    )
    generator = torch.Generator().manual_seed(seed)
    train_loader = torch.utils.data.DataLoader(
        train_ds,
        batch_size=batch_size,
        shuffle=True,
        generator=generator,
        num_workers=num_workers,
        drop_last=False,
    )
    val_loader = torch.utils.data.DataLoader(
        val_ds,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        drop_last=False,
    )
    return train_loader, val_loader
