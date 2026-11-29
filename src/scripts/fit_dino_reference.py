"""Fit the DINO-only normal reference bundle from reviewed OK camera triplets."""

import argparse
import csv
import hashlib
import os
from pathlib import Path
import tempfile

import numpy as np
from PIL import Image, ImageOps
import torch

if __package__:
    from .modular_pipeline import dino_classifier as dino
else:
    from modular_pipeline import dino_classifier as dino


def normal_splits(group_ids):
    """Reproduce the 20 deterministic three-fold reference/calibration assignments."""
    if len(group_ids) < 63:
        raise ValueError("At least 63 distinct reviewed OK bottles are needed for this protocol.")
    if len(set(group_ids)) != len(group_ids) or any(not isinstance(g, str) or not g.strip() or g.strip() != g for g in group_ids):
        raise ValueError("Use a unique, nonempty canonical string ID for each physical bottle.")
    banks, calibrations = [], []
    indices = range(len(group_ids))
    for repeat in range(dino.REPEATS):
        prefix = "20261125-normal-only" if repeat == 0 else f"20261125-normal-only-repeat-{repeat}:"

        def ranked(i, role):
            return hashlib.sha256((prefix + role + group_ids[i]).encode()).digest()

        ordered = sorted(indices, key=lambda i: ranked(i, "fold"))
        for fold in range(dino.FOLDS):
            available = [i for position, i in enumerate(ordered) if position % dino.FOLDS != fold]
            eligible = sorted(available, key=lambda i: ranked(i, f"bank{fold}"))
            calibrations.append(eligible[:dino.CALIBRATION_SIZE])
            banks.append(eligible[dino.CALIBRATION_SIZE:dino.CALIBRATION_SIZE + dino.BANK_SIZE])
    return (np.asarray(banks).reshape(dino.REPEATS, dino.FOLDS, dino.BANK_SIZE),
            np.asarray(calibrations).reshape(dino.REPEATS, dino.FOLDS, dino.CALIBRATION_SIZE))


def calibration_cutoffs(features, banks, calibrations):
    """Maximum camera-mean, nearest-reference cosine distance among the 14 held-out normals."""
    normal = features.astype(np.float64, copy=False)
    thresholds = np.empty((dino.REPEATS, dino.FOLDS))
    for index in np.ndindex(thresholds.shape):
        calibration = normal[calibrations[index]]
        bank = normal[banks[index]]
        similarities = np.einsum("icd,jcd->cij", calibration, bank, optimize=True)
        thresholds[index] = (1.0 - similarities.max(axis=-1)).mean(axis=0).max()
    return thresholds


def metadata(format_name):
    return {"format": np.asarray(format_name), "weights_sha256": np.asarray(dino.WEIGHTS_SHA256),
            "descriptor": np.asarray(dino.DESCRIPTOR), "camera_order": np.asarray(dino.CAMERAS)}


def read_reviewed_manifest(manifest, weights, source_dir, device):
    with manifest.open(encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        required = {"bottle_id", "visual_label", *dino.CAMERAS}
        if not required <= set(reader.fieldnames or []):
            raise ValueError("Expected CSV columns bottle_id,visual_label,front,back_left,back_right.")
        rows = list(reader)
    if any((row["visual_label"] or "").strip().upper() != "OK" for row in rows):
        raise ValueError("Provide only development bottles reviewed as lecturer visual OK.")
    if any(not row[camera] for row in rows for camera in dino.CAMERAS):
        raise ValueError("Every reviewed bottle needs paths for all three cameras.")
    groups = [row["bottle_id"] for row in rows]
    normal_splits(groups)  # Check size and identity before opening model assets.
    encoder = dino.DinoEncoder(weights, source_dir, device)
    features, hashes = [], []
    for row in rows:
        crops = {}
        triplet_hashes = []
        for camera in dino.CAMERAS:
            with Image.open(manifest.parent / row[camera]) as image:
                crop = ImageOps.exif_transpose(image).convert("RGB")
            triplet_hashes.append(hashlib.sha256(crop.tobytes()).hexdigest())
            crops[camera] = crop
        features.append(encoder.encode(crops))
        hashes.append(triplet_hashes)
    return {**metadata(dino.FEATURE_FORMAT), "group_ids": np.asarray(groups),
            "visual_labels": np.asarray(["OK"] * len(groups)), "image_sha256": np.asarray(hashes),
            "features": np.stack(features)}


def fit_reference(features, output):
    """Export a single self-contained, path-independent NPZ. Replace it only after a complete write."""
    dino.check_metadata(features, dino.FEATURE_FORMAT)
    group_ids, embeddings = dino.validate_ok_triplets(features)
    banks, calibrations = normal_splits(group_ids)
    cutoffs = calibration_cutoffs(embeddings, banks, calibrations)
    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=output.parent, delete=False) as file:
        temp = Path(file.name)
    try:
        with temp.open("wb") as file:
            np.savez_compressed(file, **metadata(dino.REFERENCE_FORMAT), group_ids=features["group_ids"],
                                visual_labels=features["visual_labels"], image_sha256=features["image_sha256"],
                                features=embeddings, bank_indices=banks, calibration_indices=calibrations,
                                thresholds=cutoffs, fitted_sha256=np.asarray(
                                    dino.fitted_digest(embeddings, banks, calibrations, cutoffs)))
        os.replace(temp, output)
    finally:
        temp.unlink(missing_ok=True)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    sources = parser.add_mutually_exclusive_group(required=True)
    sources.add_argument("--manifest", type=Path, help="Reviewed OK triplets CSV; paths are relative to its directory.")
    sources.add_argument("--features", type=Path, help="Previously extracted matching gass.dino_ok_triplets.v1 NPZ.")
    parser.add_argument("--weights", type=Path, help="Local dinov2_vits14_pretrain.pth for CSV extraction.")
    parser.add_argument("--source-dir", type=Path, help="Local pinned DINOv2 source for CSV extraction.")
    parser.add_argument("--device", default="cpu", help="Torch device for extracting reference features.")
    parser.add_argument("--output", type=Path, required=True, help="Portable fitted reference bundle (NPZ).")
    args = parser.parse_args(argv)
    if args.manifest:
        if not args.weights or not args.source_dir:
            parser.error("--manifest requires both --weights and --source-dir")
        if args.output.resolve() in {args.manifest.resolve(), args.weights.resolve()}:
            parser.error("--output must be separate from the fitting inputs")
        if args.device == "cpu":
            torch.set_num_threads(2)
        fit_reference(read_reviewed_manifest(args.manifest, args.weights, args.source_dir, args.device), args.output)
    else:
        if args.output.resolve() == args.features.resolve():
            parser.error("--output must be separate from --features")
        with np.load(args.features, allow_pickle=False) as features:
            fit_reference(features, args.output)
    print(f"Wrote DINO OK reference bundle to {args.output}")


if __name__ == "__main__":
    main()
