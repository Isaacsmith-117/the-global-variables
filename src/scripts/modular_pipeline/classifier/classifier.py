"""DINOv2 nearest-OK-reference visual classifier for three camera views."""

import hashlib
import importlib
from pathlib import Path
import sys

import numpy as np
from PIL import Image, ImageOps
import torch
from torchvision.transforms.functional import normalize, pil_to_tensor

from ..pipeline_config import (
    CAMERA_INSPECTION_ORDER, CLASSIFIER_IMAGE_SIZE,
    CLASSIFIER_NORMALIZE_MEAN, CLASSIFIER_NORMALIZE_STD,
)

CAMERAS = CAMERA_INSPECTION_ORDER

SOURCE_REVISION = "7764ea0f912e53c92e82eb78a2a1631e92725fc8"
SOURCE_SHA256 = "2c20f583de9311c2e4f0aac31cdd0c60b0d78fb98615ca5e3871a9dcbb9a62e1"
WEIGHTS_SHA256 = "b938bf1bc15cd2ec0feacfe3a1bb553fe8ea9ca46a7e1d8d00217f29aef60cd9"
DESCRIPTOR = "dinov2_vits14.cls.l2.rgb224_bilinear_black.imagenet.v1"
REFERENCE_FORMAT = "gass.dino_nearest_mean.v1"
FEATURE_FORMAT = "gass.dino_ok_triplets.v1"
REPEATS, FOLDS = 20, 3
BANK_SIZE, CALIBRATION_SIZE = 28, 14


def preprocess(image):
    image = ImageOps.exif_transpose(image)
    image = ImageOps.pad(image.convert("RGB"), (CLASSIFIER_IMAGE_SIZE, CLASSIFIER_IMAGE_SIZE),
                         method=Image.Resampling.BILINEAR, color=(0, 0, 0))
    tensor = pil_to_tensor(image).float() / 255
    return normalize(tensor, CLASSIFIER_NORMALIZE_MEAN, CLASSIFIER_NORMALIZE_STD)


def _check_descriptor(features):
    if features.dtype.kind != "f" or features.shape[-2:] != (len(CAMERAS), 384):
        raise ValueError("Expected floating-point [front, back_left, back_right] × 384 descriptors.")
    lengths = np.linalg.norm(features, axis=-1)
    if not np.allclose(lengths, 1.0, rtol=0, atol=1e-5):
        raise ValueError("DINO descriptors must be finite and L2-normalized.")


def check_metadata(data, expected_format):
    expected = {"format": expected_format, "descriptor": DESCRIPTOR, "weights_sha256": WEIGHTS_SHA256}
    required = set(expected) | {"camera_order", "features", "group_ids", "visual_labels", "image_sha256"}
    if expected_format == REFERENCE_FORMAT:
        required.update(("bank_indices", "calibration_indices", "thresholds", "fitted_sha256"))
    missing = required.difference(data.keys())
    if missing:
        raise ValueError(f"DINO archive is missing {', '.join(sorted(missing))}.")
    if any(data[key].shape != () or data[key].item() != value for key, value in expected.items()):
        raise ValueError("Incompatible DINO archive format, descriptor or checkpoint.")
    if data["camera_order"].tolist() != list(CAMERAS):
        raise ValueError(f"DINO archive camera order must be {CAMERAS}.")


def _load_backbone(source_dir, weights_path):
    root = Path(source_dir).resolve()
    digest = hashlib.sha256()
    files = sorted([root / "hubconf.py", *(root / "dinov2").rglob("*.py")])
    for path in files:
        digest.update(path.relative_to(root).as_posix().encode() + b"\0" + hashlib.sha256(path.read_bytes()).digest())
    if digest.hexdigest() != SOURCE_SHA256:
        raise ValueError(f"Expected the unmodified local DINOv2 source at revision {SOURCE_REVISION}.")
    with Path(weights_path).open("rb") as checkpoint:
        if hashlib.file_digest(checkpoint, "sha256").hexdigest() != WEIGHTS_SHA256:
            raise ValueError("Unexpected DINOv2 weights. Use the distilled dinov2_vits14_pretrain.pth backbone.")
        checkpoint.seek(0)
        state = torch.load(checkpoint, map_location="cpu", weights_only=True)
    for name, module in tuple(sys.modules.items()):
        if name == "dinov2" or name.startswith("dinov2."):
            filename = getattr(module, "__file__", None)
            if filename is None or not Path(filename).resolve().is_relative_to(root):
                raise ValueError("Another DINOv2 source is already imported. Load the pinned source in a fresh process.")
    sys.path.insert(0, str(root))
    try:
        hub = importlib.import_module("dinov2.hub.backbones")
        model = hub.dinov2_vits14(pretrained=False)
    finally:
        sys.path.remove(str(root))
    model.load_state_dict(state, strict=True)
    return model.eval().requires_grad_(False)


def _rgb_image(crop):
    if isinstance(crop, Image.Image):
        return crop
    if isinstance(crop, np.ndarray):
        if crop.dtype != np.uint8 or crop.ndim != 3 or crop.shape[2] != 3 or min(crop.shape[:2]) == 0:
            raise ValueError("Provide nonempty uint8 RGB camera crops.")
        return Image.fromarray(crop)
    with Image.open(crop) as image:
        return image.copy()


class DinoEncoder:
    """Extract one L2-normalized, layer-normalized final class token per camera."""

    def __init__(self, weights_path, source_dir, device="cpu"):
        if device == "auto":
            from ..video_parser.video_parser import select_device
            device = select_device()
        self.device = device
        self.model = _load_backbone(source_dir, weights_path).to(self.device)

    @torch.inference_mode()
    def encode(self, crops):
        if set(crops) != set(CAMERAS) or any(crop is None for crop in crops.values()):
            raise ValueError("Provide all three matched camera views.")
        images = torch.stack([preprocess(_rgb_image(crops[camera])) for camera in CAMERAS])
        tokens = self.model.forward_features(images.to(self.device))["x_norm_clstoken"]
        features = torch.nn.functional.normalize(tokens, dim=-1).cpu().numpy()
        _check_descriptor(features)
        return features


def fitted_digest(features, banks, calibrations, thresholds):
    """Identify the fitted arrays in wire order without fitting again at startup."""
    digest = hashlib.sha256()
    for array, dtype in ((features, "<f8"), (banks, "<i8"), (calibrations, "<i8"), (thresholds, "<f8")):
        digest.update(np.ascontiguousarray(array, dtype=dtype).tobytes())
    return digest.hexdigest()


def validate_ok_triplets(data):
    group_ids = data["group_ids"]
    features = data["features"]
    if group_ids.ndim != 1 or group_ids.dtype.kind != "U" or features.shape != (len(group_ids), 3, 384):
        raise ValueError("Expected one ID and three DINO camera descriptors per bottle.")
    _check_descriptor(features)
    if data["visual_labels"].tolist() != ["OK"] * len(group_ids):
        raise ValueError("Reference fitting requires an explicit lecturer visual OK for every bottle.")
    hashes = data["image_sha256"]
    if hashes.shape != (len(group_ids), 3) or hashes.dtype.kind != "U":
        raise ValueError("Expected a source RGB SHA-256 per camera and bottle.")
    unique = set(hashes.ravel())
    if len(unique) != hashes.size or any(len(x) != 64 or set(x) - set("0123456789abcdef") for x in unique):
        raise ValueError("Expected distinct valid RGB SHA-256 values for all reference images.")
    return group_ids.tolist(), features


class DinoReference:
    """Portable OK references and calibrated thresholds. No images or paths needed at inference."""

    def __init__(self, bundle_path):
        with np.load(bundle_path, allow_pickle=False) as data:
            check_metadata(data, REFERENCE_FORMAT)
            groups, features = validate_ok_triplets(data)
            self.banks = data["bank_indices"]
            calibrations = data["calibration_indices"]
            self.thresholds = data["thresholds"]
            if (self.banks.shape != (REPEATS, FOLDS, BANK_SIZE) or self.banks.dtype.kind not in "iu"
                    or self.banks.min() < 0 or self.banks.max() >= len(groups)
                    or calibrations.shape != (REPEATS, FOLDS, CALIBRATION_SIZE)
                    or self.thresholds.shape != (REPEATS, FOLDS) or not np.isfinite(self.thresholds).all()):
                raise ValueError("Invalid reference-bank indices or calibration thresholds.")
            if fitted_digest(features, self.banks, calibrations, self.thresholds) != data["fitted_sha256"].item():
                raise ValueError("Reference features, membership or thresholds differ from the fitted bundle.")
            self.features = features.astype(np.float64, copy=False)

    def nok_votes(self, triplet):
        if triplet.shape != (3, 384):
            raise ValueError("Expected exactly three 384-dimensional camera features.")
        _check_descriptor(triplet)
        similarity = np.einsum("cd,ncd->cn", triplet, self.features)
        camera_distances = 1.0 - similarity[:, self.banks].max(axis=-1)
        fold_votes = camera_distances.mean(axis=0) > self.thresholds
        return int((fold_votes.sum(axis=1) >= 2).sum())


class DinoBottleClassifier:
    """DINO-only visual OK/NOK, with strict repeat majority and no defect-type output."""

    def __init__(self, bundle_path, weights_path, source_dir, device="cpu"):
        self.reference = DinoReference(bundle_path)
        self.encoder = DinoEncoder(weights_path, source_dir, device)

    def predict(self, crops, bottle_id=None):
        votes = self.reference.nok_votes(self.encoder.encode(crops))
        return {"bottle_id": bottle_id, "status": "NOK" if votes > REPEATS // 2 else "OK",
                "reasons": [], "decision_source": "dino_nearest_mean",
                "dino_nok_votes": votes, "dino_total_votes": REPEATS}

    def warmup(self):
        """Initialize on-device kernels with a synthetic triplet before a timed passage."""
        self.predict(dict.fromkeys(CAMERAS, Image.new("RGB", (224, 224))))


__all__ = [
    "BANK_SIZE", "CALIBRATION_SIZE", "CAMERAS", "DESCRIPTOR", "DinoBottleClassifier",
    "DinoEncoder", "DinoReference", "FEATURE_FORMAT", "FOLDS", "REFERENCE_FORMAT",
    "REPEATS", "SOURCE_REVISION", "SOURCE_SHA256", "WEIGHTS_SHA256", "check_metadata",
    "fitted_digest", "preprocess", "validate_ok_triplets",
]
