"""Standalone OCR and OCR-field selection for the modular pipeline."""

import argparse
import json
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageOps

try:
    from .ocr_values import LIMITS, parse_candidates, parse_value, plausible_value, select_fields, unit_score
    from .pipeline_config import (
        OCR_ENLARGE_BELOW, OCR_FIELDS, OCR_GREEN,
        OCR_PAD, OCR_PROPOSAL_CONFIDENCE, OCR_SCALE, OCR_YELLOW,
    )
except ImportError:
    from ocr_values import LIMITS, parse_candidates, parse_value, plausible_value, select_fields, unit_score
    from pipeline_config import (
        OCR_ENLARGE_BELOW, OCR_FIELDS, OCR_GREEN,
        OCR_PAD, OCR_PROPOSAL_CONFIDENCE, OCR_SCALE, OCR_YELLOW,
    )

CONFIG_PATH = Path(__file__).with_name("ocr_selection.json")


def load_selection(path=None):
    config = json.loads(Path(path or CONFIG_PATH).read_text(encoding="utf-8"))
    if not isinstance(config, dict) or set(config) != {"alpha", "fields"} or not unit_score(config["alpha"]):
        raise ValueError("Selection config needs alpha in [0, 1] and fields.")
    if not isinstance(config["fields"], dict) or not config["fields"]:
        raise ValueError("Selection config needs at least one field.")
    for name, limits in config["fields"].items():
        if (not name.endswith(("_kg", "_date")) or not isinstance(limits, dict)
                or set(limits) != LIMITS
                or any(value is not None and not unit_score(value) for value in limits.values())):
            raise ValueError("Invalid selection limits for the OCR field.")
    if set(config["fields"]) != set(OCR_FIELDS):
        raise ValueError("Standalone OCR selection must contain tare_kg and approval_until_date.")
    return config


def field_candidates(field, readings, indices, box, confidence, source):
    text, spans = "", []
    for index in indices:
        token = readings[index]
        start = len(text)
        text += token["text"] + " "
        spans.append((start, len(text) - 1, index))
    candidates = []
    for parsed in parse_candidates(field, text):
        used = [index for start, end, index in spans if start < parsed["end"] and end > parsed["start"]]
        points = np.concatenate([readings[index]["box"] for index in used])
        candidates.append({"field": field, "value": parsed["value"], "value_text": parsed["value_text"],
                           "text": text.strip(), "box": box,
                           "value_box": [*points.min(axis=0).tolist(), *points.max(axis=0).tolist()],
                           "field_confidence": float(confidence),
                           "ocr_confidence": min(readings[index]["confidence"] for index in used),
                           "reading_indices": used, "source": source,
                           "engine": readings[used[0]]["engine"]})
    return candidates


def enhance(rgb):
    grey = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    grey = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(grey)
    scale = OCR_SCALE if max(grey.shape) < OCR_ENLARGE_BELOW else 1
    return cv2.resize(grey, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC), scale


class BottleOCR:
    """Load EasyOCR and optional field/PARSeq readers once per run."""

    def __init__(self, device="cpu", fields=None, selection=None):
        import easyocr
        self.reader = easyocr.Reader(["en"], gpu=False if device == "cpu" else device, verbose=False)
        self.device = device
        self.selection = selection if selection is not None else load_selection()
        self.fields = None
        if fields:
            from doctr.models import recognition_predictor
            from ultralytics import YOLO
            self.fields = YOLO(str(fields))
            self.second = recognition_predictor("parseq", pretrained=True)

    def text(self, rgb, x0=0, y0=0, source="whole_crop"):
        tokens = []
        image, scale = enhance(rgb)
        for box, text, confidence in self.reader.readtext(image, detail=1):
            points = np.asarray(box, dtype=float) / scale + (x0, y0)
            tokens.append({"text": text, "confidence": float(confidence),
                           "box": points.tolist(), "source": source, "engine": "easyocr"})
        return tokens

    def read(self, image):
        image = ImageOps.exif_transpose(image).convert("RGB")
        rgb = np.array(image)
        height, width = rgb.shape[:2]
        result = {"image_size": [width, height], "readings": self.text(rgb),
                  "proposals": [], "candidates": [], "fields": {}}
        if self.fields is None:
            return result
        centres = [np.mean(token["box"], axis=0) for token in result["readings"]]
        found = self.fields.predict(image, device=self.device,
                                    conf=OCR_PROPOSAL_CONFIDENCE, verbose=False)[0]
        detections = zip(found.boxes.conf.tolist(), found.boxes.cls.tolist(), found.boxes.xyxy.tolist())
        for confidence, cls, (x1, y1, x2, y2) in sorted(detections, reverse=True):
            name = found.names[int(cls)]
            x1, y1 = max(0, int(x1)), max(0, int(y1))
            x2, y2 = min(width, int(x2)), min(height, int(y2))
            if x2 <= x1 or y2 <= y1:
                continue
            box = [x1, y1, x2, y2]
            left, top = max(0, x1 - OCR_PAD), max(0, y1 - OCR_PAD)
            right, bottom = min(width, x2 + OCR_PAD), min(height, y2 + OCR_PAD)
            tokens = self.text(rgb[top:bottom, left:right], left, top, "field_region")
            text, score = self.second([np.ascontiguousarray(rgb[top:bottom, left:right])])[0]
            tokens.append({"text": text, "confidence": float(score), "source": "field_region",
                           "engine": "parseq", "box": [[left, top], [right, top],
                           [right, bottom], [left, bottom]]})
            indices = list(range(len(result["readings"]), len(result["readings"]) + len(tokens)))
            result["readings"] += tokens
            result["proposals"].append({"field": name, "box": box, "field_confidence": float(confidence),
                                        "reading_indices": indices})
            for engine_indices in (indices[:-1], indices[-1:]):
                result["candidates"] += field_candidates(name, result["readings"], engine_indices,
                                                          box, confidence, "field_region")
            inside = [index for index, (x, y) in enumerate(centres)
                      if x1 <= x < x2 and y1 <= y < y2]
            result["candidates"] += field_candidates(name, result["readings"], inside,
                                                      box, confidence, "whole_crop")
        if result["proposals"]:
            result["fields"] = select_fields({"image": result}, self.selection)
        return result


def reselect(document, config):
    if document.get("ocr_reader") == "ppocr_v6_small":
        raise ValueError("Fast OCR uses its own camera voting. Replay it on the original bottle crops.")
    def update_view(view):
        view["fields"] = select_fields({"image": view}, config) if view["proposals"] else {}

    if "images" in document:
        for result in document["images"]:
            update_view(result)
        if document.get("same_bottle"):
            document["fields"] = select_fields({r["image_path"]: r for r in document["images"]}, config)
    elif "predictions" in document:
        for result in document["predictions"]:
            if "ocr" in result:
                for view in result["ocr"].values():
                    update_view(view)
                result["ocr_fields"] = select_fields(result["ocr"], config, result["crops"])
    else:
        raise ValueError("Expected standalone images or three-camera predictions.")
    document["ocr_selection"] = config
    return document


def main(argv=None):
    parser = argparse.ArgumentParser(description="Read tare and approval markings from bottle crops.")
    parser.add_argument("images", type=Path, nargs="+")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--fields", type=Path)
    parser.add_argument("--selection-config", type=Path)
    parser.add_argument("--same-bottle", action="store_true")
    parser.add_argument("--device", choices=("cpu", "mps", "cuda:0"), default="cpu")
    args = parser.parse_args(argv)
    selection = load_selection(args.selection_config)
    ocr = BottleOCR(args.device, args.fields, selection)
    results = []
    for path in args.images:
        with Image.open(path) as image:
            results.append({"image_path": str(path), **ocr.read(image)})
    document = {"ocr_selection": selection, "same_bottle": args.same_bottle, "images": results}
    if args.same_bottle:
        document["fields"] = select_fields({r["image_path"]: r for r in results}, selection)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(document, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return document


__all__ = ["BottleOCR", "load_selection", "select_fields", "parse_candidates", "parse_value"]
