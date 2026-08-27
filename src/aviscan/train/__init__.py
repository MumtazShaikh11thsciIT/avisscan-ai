"""Phase 7: training pipeline for the AviScan referral model.

Provides configuration, an IDRiD-only training dataset with patient-level
splitting, referral + Pecten lesion losses, the training/validation loop,
checkpointing, and a CLI entry point. Messidor-2 is strictly excluded from
training/development data.
"""

from .checkpoint import CheckpointError, load_checkpoint, save_checkpoint
from .config import TrainConfig, TrainConfigError
from .dataset import (
    AviScanTrainingDataset,
    DevelopmentData,
    TrainingDataError,
    assert_no_duplicates,
    assert_no_patient_leakage,
    assert_source_purity,
    build_development,
    build_idrid_development_manifest,
    guard_messidor2_excluded,
    lesion_coverage,
    make_train_val_loaders,
    report_class_distribution,
)
from .losses import combined_referral_lesion_loss, pos_weight_from_counts, referral_loss
from .loop import run_training, seed_everything, train_epoch, validate_epoch

__all__ = [
    "AviScanTrainingDataset",
    "DevelopmentData",
    "TrainingDataError",
    "assert_no_duplicates",
    "assert_no_patient_leakage",
    "assert_source_purity",
    "build_development",
    "build_idrid_development_manifest",
    "guard_messidor2_excluded",
    "lesion_coverage",
    "make_train_val_loaders",
    "report_class_distribution",
    "TrainConfig",
    "TrainConfigError",
    "combined_referral_lesion_loss",
    "pos_weight_from_counts",
    "referral_loss",
    "CheckpointError",
    "load_checkpoint",
    "save_checkpoint",
    "run_training",
    "seed_everything",
    "train_epoch",
    "validate_epoch",
]
