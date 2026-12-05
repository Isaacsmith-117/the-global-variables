"""YOLO field localization and small PP-OCRv6 text recognition on RGB bottle crops."""

import ast
import math
import os
import platform
import string
from pathlib import Path

import cv2
import numpy as np

FIELDS = ("approval_until_date", "tare_kg")  # YOLO class order
NATIVE_WIDTHS = (128, 160, 192, 224)
SIDE = 416
HEIGHT = 48
BATCH = 6
ALPHABET = string.punctuation + string.digits + string.ascii_uppercase + string.ascii_lowercase + "°±·º–−，．"


def _session(path, coreml):
    import onnxruntime as ort

    if not path.is_file():
        raise FileNotFoundError(f"Missing fast OCR model {path}. Run prepare_fast_ocr_models first.")
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 1 if coreml else 2
    opts.inter_op_num_threads = 1
    opts.add_session_config_entry("session.intra_op.allow_spinning", "0")
    opts.add_session_config_entry("session.inter_op.allow_spinning", "0")
    providers = ["CPUExecutionProvider"]
    if coreml:
        cache = Path(os.environ.get("XDG_CACHE_HOME") or Path.home() / ".cache") / "gass" / "fast-ocr"
        cache.mkdir(parents=True, exist_ok=True)
        providers.insert(0, ("CoreMLExecutionProvider", {
            "ModelFormat": "MLProgram", "MLComputeUnits": "CPUAndNeuralEngine",
            "RequireStaticInputShapes": "1", "ModelCacheDirectory": str(cache),
        }))
    session = ort.InferenceSession(str(path), opts, providers=providers)
    if coreml and session.get_providers()[0] != "CoreMLExecutionProvider":
        raise RuntimeError(f"Unable to start Core ML for {path.name}")
    return session


def _fields(detector, rgb, limit=1):
    """Return up to limit valid boxes per field, best first, in original image pixels."""
    if rgb.ndim != 3 or rgb.shape[2] != 3 or not rgb.size or rgb.dtype != np.uint8:
        raise ValueError("Expected a nonempty uint8 RGB bottle image")
    h, w = rgb.shape[:2]
    scale = min(SIDE / h, SIDE / w)
    rw, rh = max(1, round(w * scale)), max(1, round(h * scale))
    left, top = (SIDE - rw) // 2, (SIDE - rh) // 2
    pixels = np.full((SIDE, SIDE, 3), 114, dtype=np.uint8)
    pixels[top:top + rh, left:left + rw] = cv2.resize(rgb, (rw, rh))
    tensor = np.ascontiguousarray(pixels.transpose(2, 0, 1)[None], dtype=np.float32) / 255
    predictions = detector.run(None, {"images": tensor})[0][0].T
    labels = predictions[:, 4:].argmax(axis=1)
    found = []
    for label, field in enumerate(FIELDS):
        rows = predictions[(labels == label) & (predictions[:, 4 + label] > .01)]
        if not len(rows):
            continue
        scores = rows[:, 4 + label]
        boxes = rows[:, :4].copy()  # xywh from center to top-left
        boxes[:, :2] -= boxes[:, 2:] / 2
        keep = cv2.dnn.NMSBoxes(boxes.tolist(), scores.tolist(), .01, .70)
        count = 0
        for index in keep:
            x, y, bw, bh = boxes[index]
            xs = (np.array([x, rows[index, 0] + bw / 2]) - left) / np.float32(rw / w)
            ys = (np.array([y, rows[index, 1] + bh / 2]) - top) / np.float32(rh / h)
            x0, x1 = xs.clip(0, w).astype(int)
            y0, y1 = ys.clip(0, h).astype(int)
            if x0 < x1 and y0 < y1:
                found.append({"field": field, "field_confidence": float(scores[index]),
                              "box": [int(x0), int(y0), int(x1), int(y1)]})
                count += 1
                if count == limit:
                    break
    return found


def _decode(matrix, characters):
    """Collapse adjacent CTC repeats and blank tokens."""
    indices = matrix.argmax(axis=1)
    keep = (indices != 0) & np.r_[True, indices[1:] != indices[:-1]]
    text = "".join(characters[i] for i in indices[keep])
    confidence = matrix[np.arange(len(indices)), indices][keep]
    return text, float(confidence.mean()) if confidence.size else 0.0


class FastOCRModels:
    """One resident detector/recognizer pair, with fixed-width graphs on Apple silicon."""

    def __init__(self, model_dir):
        import onnxruntime as ort

        folder = Path(model_dir)
        coreml = (platform.system() == "Darwin" and platform.machine() == "arm64"
                  and "CoreMLExecutionProvider" in ort.get_available_providers())
        self.backend = "coreml" if coreml else "cpu"
        self.detector = _session(folder / "fields.onnx", coreml)
        labels = self.detector.get_modelmeta().custom_metadata_map.get("names", "{}")
        detector_input = self.detector.get_inputs()[0]
        if (ast.literal_eval(labels) != dict(enumerate(FIELDS)) or detector_input.name != "images"
                or detector_input.shape != [1, 3, SIDE, SIDE]
                or self.detector.get_outputs()[0].shape != [1, 6, 3549]):
            raise ValueError("Expected the 416-pixel approval-year/tare detector")
        self.reader = _session(folder / "reader.onnx", False)
        alphabet = self.reader.get_modelmeta().custom_metadata_map.get("character", "")
        self.chars = ["", *alphabet.split("\n"), " "]
        spec = self.reader.get_inputs()[0]
        output_shape = self.reader.get_outputs()[0].shape
        if (spec.name != "x" or len(spec.shape) != 4 or spec.shape[1:3] != [3, HEIGHT]
                or isinstance(spec.shape[0], int) or isinstance(spec.shape[3], int)
                or alphabet.split("\n") != list(ALPHABET)
                or len(output_shape) != 3 or output_shape[-1] != len(self.chars)):
            raise ValueError("Expected the dynamic small PP-OCRv6 recognition model")
        self.native = {}
        if coreml:
            for width in NATIVE_WIDTHS:
                session = _session(folder / f"reader-{width}.onnx", True)
                spec = session.get_inputs()[0]
                if (spec.name != "x" or spec.shape != [BATCH, 3, HEIGHT, width]
                        or session.get_outputs()[0].shape != [BATCH, width // 8, len(self.chars)]
                        or session.get_modelmeta().custom_metadata_map.get("character") != alphabet):
                    raise ValueError(f"Incompatible {width}-pixel fast OCR recognizer")
                self.native[width] = session

    def warmup(self):
        """Compile and exercise all inference paths before the first passage."""
        self.detect({"warmup": np.zeros((SIDE, SIDE, 3), dtype=np.uint8)})
        for width in (*self.native, 256):
            self.recognize([np.zeros((HEIGHT, width, 3), dtype=np.uint8)])

    def detect(self, images, *, limit=1):
        return {camera: _fields(self.detector, rgb, limit) for camera, rgb in images.items()}

    def recognize(self, patches):
        if not patches:
            return []
        widths = [max(8, min(768, math.ceil(HEIGHT * im.shape[1] / im.shape[0]))) for im in patches]
        width = max(128, math.ceil(max(widths) / 32) * 32)
        native = width in self.native
        session = self.native.get(width, self.reader)
        results = []
        for start in range(0, len(patches), BATCH):
            batch = patches[start:start + BATCH]
            tensor = np.zeros((BATCH if native else len(batch), 3, HEIGHT, width), np.float32)
            for i, im in enumerate(batch):
                n = widths[start + i]
                bgr = cv2.resize(im[:, :, ::-1], (n, HEIGHT)).astype(np.float32)
                tensor[i, :, :, :n] = bgr.transpose(2, 0, 1) / 127.5 - 1
            scores = session.run(None, {"x": tensor})[0]
            results.extend(_decode(matrix, self.chars) for matrix in scores[:len(batch)])
        return results
