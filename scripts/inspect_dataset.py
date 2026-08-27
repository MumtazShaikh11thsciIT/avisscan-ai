#!/usr/bin/env python
"""Dataset inspection and validation report for AviScan.

Usage:
    python scripts/inspect_dataset.py idrid <root> [--check-images]
    python scripts/inspect_dataset.py messidor2 <root> [--check-images]
    python scripts/inspect_dataset.py messidor2 <root> --patient-id-pattern <regex> [--check-images]
"""

import argparse
import sys
from pathlib import Path

from aviscan.data.loading import ImageLoadError
from aviscan.data.split import split_manifest
from aviscan.data.validation import validate_manifest, find_patient_leakage, detect_duplicates
from aviscan.logging import setup_logging

setup_logging(level="INFO")


def _print_report(dataset_name, manifest, check_images):
    print(f"\n{'=' * 60}")
    print(f"  Dataset: {dataset_name}")
    print(f"  Records: {len(manifest)}")
    print(f"  Sources: {manifest.sources()}")
    print(f"{'=' * 60}")

    # Counts
    summary = manifest.summary()
    print(f"\n  Total records:        {summary['total']}")

    patient_ids = manifest.patient_ids()
    print(f"  Patient/subject keys: {len(patient_ids)}")
    if len(patient_ids) > 0 and len(patient_ids) < len(manifest):
        print(f"  Images per subject:   {len(manifest) / len(patient_ids):.1f} avg")

    # Class distribution
    if summary["by_referral_label"]:
        print(f"\n  Referral label distribution:")
        print(f"    No referral (0): {summary['by_referral_label'].get(0, 0)}")
        print(f"    Referral (1):    {summary['by_referral_label'].get(1, 0)}")

    # Original label distribution
    orig_labels = {}
    for rec in manifest:
        if rec.original_label is not None:
            orig_labels[rec.original_label] = orig_labels.get(rec.original_label, 0) + 1
    if orig_labels:
        print(f"\n  Original label distribution:")
        for grade in sorted(orig_labels):
            print(f"    Grade {grade}: {orig_labels[grade]}")

    # Split distribution
    if summary["by_split"]:
        print(f"\n  Split distribution:")
        for split_name, count in sorted(summary["by_split"].items()):
            print(f"    {split_name}: {count}")

    # Lesion mask coverage (IDRiD)
    has_lesions = sum(1 for r in manifest if r.metadata.get("has_lesion_annotations"))
    if has_lesions > 0:
        print(f"\n  Lesion annotations:   {has_lesions} records ({100 * has_lesions / len(manifest):.0f}%)")
        # Count per lesion type
        type_counts = {}
        for rec in manifest:
            masks = rec.metadata.get("lesion_masks", {})
            for lesion_type in masks:
                type_counts[lesion_type] = type_counts.get(lesion_type, 0) + 1
        if type_counts:
            print("    Per type:")
            for lt in sorted(type_counts):
                print(f"      {lt}: {type_counts[lt]}")

    # External validation check
    ext_count = sum(1 for r in manifest if r.metadata.get("external_validation"))
    if ext_count > 0:
        print(f"\n  External validation:  {ext_count} records tagged")
        non_test = sum(1 for r in manifest if r.metadata.get("external_validation") and r.split != "test")
        if non_test:
            print(f"  ** WARNING: {non_test} external records are NOT split='test' **")

    # Validation
    print(f"\n  --- Validation ---")
    report = validate_manifest(manifest, check_images=check_images)
    image_issues = 0
    label_issues = 0
    for issue in report.issues:
        if issue.code in ("missing_image", "missing_image_path", "corrupt_image"):
            image_issues += 1
        elif issue.code in ("missing_label", "invalid_label", "label_mismatch", "invalid_original_label"):
            label_issues += 1

    print(f"  Image issues:  {image_issues}")
    print(f"  Label issues:  {label_issues}")

    # Duplicates
    dupes = detect_duplicates(manifest)
    if dupes:
        print(f"  Duplicate paths: {len(dupes)}")
        for path, indices in dupes[:5]:
            print(f"    {path}: records {indices}")
    else:
        print(f"  Duplicate paths: 0")

    # Patient leakage (only meaningful if splits are assigned)
    leakage = find_patient_leakage(manifest)
    if leakage:
        print(f"  Patient leakage: {len(leakage)} patient(s) span multiple splits")
        for key, splits in leakage[:5]:
            print(f"    {key}: {splits}")
    else:
        print(f"  Patient leakage: none detected")

    # DME coverage (IDRiD)
    dme_count = sum(1 for r in manifest if r.metadata.get("dme_grade") is not None)
    if dme_count > 0:
        print(f"\n  DME grades:    {dme_count} records")

    print(f"\n{'=' * 60}")
    print(f"  Report complete")
    print(f"{'=' * 60}\n")


def main():
    parser = argparse.ArgumentParser(description="AviScan dataset inspection")
    parser.add_argument("dataset", choices=["idrid", "messidor2"], help="Dataset name")
    parser.add_argument("root", type=str, help="Root directory of the dataset")
    parser.add_argument("--check-images", action="store_true", help="Check image readability")
    parser.add_argument("--patient-id-pattern", type=str, default=None,
                        help="Regex pattern for patient ID extraction (Messidor-2 only)")
    args = parser.parse_args()

    root = Path(args.root)
    if not root.is_dir():
        print(f"Error: {root} is not a directory or does not exist", file=sys.stderr)
        sys.exit(1)

    try:
        if args.dataset == "idrid":
            from aviscan.data.datasets import load_idrid
            manifest = load_idrid(root, check_images=args.check_images)
            _print_report("IDRiD", manifest, args.check_images)

        elif args.dataset == "messidor2":
            from aviscan.data.datasets import load_messidor2
            kwargs = {}
            if args.patient_id_pattern:
                kwargs["patient_id_pattern"] = args.patient_id_pattern
            manifest = load_messidor2(root, check_images=args.check_images, mark_test=True, **kwargs)
            _print_report("Messidor-2", manifest, args.check_images)

    except (FileNotFoundError, ValueError, NotADirectoryError) as e:
        print(f"Error: {e}", file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()
