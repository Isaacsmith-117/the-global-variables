"""Read the marked fields across track positions and corroborate uncertain weights."""

from collections import defaultdict
from math import ceil
from pathlib import Path

import cv2
import numpy as np

if __package__:
    from .ocr_values import marking_key
    from .fast_ocr import FastBottleOCR, _number, combine_position_fields
    from .fast_ocr_models import HEIGHT, _decode, _session
    from .pipeline_config import CAMERA_INSPECTION_ORDER, OCR_FIELDS, OCR_PAD
else:
    from ocr_values import marking_key
    from fast_ocr import FastBottleOCR, _number, combine_position_fields
    from fast_ocr_models import HEIGHT, _decode, _session
    from pipeline_config import CAMERA_INSPECTION_ORDER, OCR_FIELDS, OCR_PAD


class PeerRecognizer:
    """The English PP-OCRv5 recognizer checks the primary reader's original crop."""

    def __init__(self, path):
        self.reader = _session(Path(path), False)
        alphabet = self.reader.get_modelmeta().custom_metadata_map["character"]
        self.characters = ["", *alphabet.splitlines(), " "]

    def recognize(self, patches):
        if not patches:
            return []
        widths = [max(8, min(600, ceil(HEIGHT * im.shape[1] / im.shape[0]))) for im in patches]
        tensor = np.zeros((len(patches), 3, HEIGHT, max(320, max(widths))), np.float32)
        for i, (patch, width) in enumerate(zip(patches, widths, strict=True)):
            bgr = cv2.resize(patch[:, :, ::-1], (width, HEIGHT)).astype(np.float32)
            tensor[i, :, :, :width] = bgr.transpose(2, 0, 1) / 127.5 - 1
        matrices = self.reader.run(None, {"x": tensor})[0]
        return [_decode(matrix, self.characters) for matrix in matrices]


def field_patch(rgb, box, mode):
    """Adjust both edges of a detector box; keep the crop inside the bottle image."""
    x, y, right, bottom = box
    if mode == "raw":
        left_pad = top_pad = OCR_PAD
    else:
        width, height = right - x, bottom - y
        horizontal, vertical = {"trim": (-.08, -.08), "wide": (.22, .03), "tall": (.08, .30)}[mode]
        left_pad, top_pad = horizontal * width, vertical * height
    return rgb[max(0, round(y - top_pad)):round(bottom + top_pad),
               max(0, round(x - left_pad)):round(right + left_pad)]


def _resolve_tare_tie(field):
    """Keep an observed weight when every equally supported reading agrees at tenths."""
    alternatives = field["alternatives"]
    if field["status"] != "ambiguous" or not alternatives or "exposures" not in alternatives[0]:
        return field
    first = alternatives[0]
    tied = [a for a in alternatives if a["exposures"] == first["exposures"]
            and len(a["support_views"]) == len(first["support_views"])]
    if len(tied) > 1 and len({marking_key("tare_kg", a["value"]) for a in tied}) == 1:
        winner = min(tied, key=lambda a: a["value"])
        return dict(field, status="accepted", value=winner["value"], best=winner["observations"][0])
    return field


def _quality(row):
    return (row["ocr_confidence"] + .32 * row["field_confidence"]
            + .12 * row["labeled"] - .035 * (row["rank"] - 1))


def independent_votes(weighted_readings):
    """Pick the best reading per physical image and the most supported exact value."""
    by_image = {}
    by_value = defaultdict(dict)
    for quality, row in weighted_readings:
        image = row["camera"], row["frame"]
        if image not in by_image or quality > by_image[image][0]:
            by_image[image] = quality, row
        values = by_value[row["value"]]
        values[image] = max(values.get(image, 0), quality)
    value = min(by_value, key=lambda v: (-len(by_value[v]), -sum(by_value[v].values()), float(v)))
    return value, sorted(by_image.values(), key=lambda item: item[0], reverse=True)


def _rank_candidate(rows):
    value, best_per_image = independent_votes((_quality(row), row) for row in rows)
    quality, strongest = best_per_image[0]
    cameras = sorted({row["camera"] for _, row in best_per_image})
    score = (quality + .52 * (min(len(best_per_image), 4) - 1) + .46 * (len(cameras) - 1)
             + .11 * sum(q for q, _ in best_per_image[1:3])
             + .06 * (len({r["method"] for r in rows}) > 1))
    best_match = max((row for row in rows if row["value"] == value), key=_quality)
    return dict(value=value, score=score, exposures=len(best_per_image), support_views=cameras,
                strongest_confidence=strongest["ocr_confidence"], best=best_match,
                observations=[r for _, r in best_per_image])


def _recover_field(field, readings):
    groups = defaultdict(list)
    for row in readings:
        if row["field_confidence"] >= .02 and row["ocr_confidence"] >= .52:
            key = marking_key(field, row["value"])
            groups[key].append(row)
    if not groups:
        return None
    ranked = sorted((_rank_candidate(rows) for rows in groups.values()), key=lambda c: c["score"], reverse=True)
    top = ranked[0]
    margin = top["score"] - (ranked[1]["score"] if len(ranked) > 1 else 0)
    if (top["exposures"] >= 2 and margin > .21
            and (len(top["support_views"]) >= 2 or top["strongest_confidence"] >= .76)):
        return dict(status="accepted", value=top["value"], best=top["best"],
                    alternatives=ranked, margin=margin, source="field_consensus")
    return None


def _conflicting_tare(value, readings):
    exposures = defaultdict(set)
    for row in readings:
        if row["field_confidence"] >= .02 and row["ocr_confidence"] >= .45:
            exposures[marking_key("tare_kg", row["value"])].add((row["camera"], row["frame"]))
    selected = marking_key("tare_kg", value)
    return len(exposures[selected]) <= 1 and any(abs(alt - selected) >= 5 for alt in exposures)


def _select_fields(fields, observations):
    result = dict(fields)
    result["tare_kg"] = _resolve_tare_tie(result["tare_kg"])
    for field in OCR_FIELDS:
        readings = [row for row in observations if row["field"] == field]
        if result[field]["value"] is None:
            result[field] = _recover_field(field, readings) or result[field]
        value = result[field]["value"]
        if field == "tare_kg" and value is not None and _conflicting_tare(value, readings):
            result[field] = dict(result[field], status="conflict", value=None)
    return result


class CautiousBottleOCR(FastBottleOCR):
    """Three positions with alternate field crops and a single-image tare conflict check."""

    def __init__(self, models, peer):
        super().__init__(models)
        self.peer = peer

    def _alternate_reads(self, images, boxes, proposals, position):
        batches = defaultdict(list)
        for camera, image in images.items():
            for field in OCR_FIELDS:
                candidates = [p for p in proposals[camera] if p["field"] == field]
                for rank, region in enumerate(candidates, 1):
                    modes = ("peer", "trim", "wide", "tall") if rank == 1 else ("raw",)
                    for mode in modes:
                        patch = field_patch(image, region["box"], "raw" if mode == "peer" else mode)
                        if patch.size:
                            batches[rank, mode].append((camera, region, patch))

        readings = []
        # Preserve batch shape per transform and proposal rank. Padding a narrow
        # line to the width of an unrelated crop can change a recognizer's text.
        for (rank, mode), batch in batches.items():
            recognizer = self.peer if mode == "peer" else self.models
            texts = recognizer.recognize([patch for _, _, patch in batch])
            for (camera, region, _), (text, confidence) in zip(batch, texts, strict=True):
                value, labeled, punctuation = _number(text, region["field"])
                if value is not None:
                    location = boxes[camera]
                    readings.append(dict(region, position=position, rank=rank, method=mode,
                                         camera=camera, view=camera, frame=location["frame"],
                                         track_id=location["track_id"], bottle_box=location["box"],
                                         text=text, value=value, labeled=labeled, stamp_punctuation=punctuation,
                                         field_confidence=round(region["field_confidence"], 6),
                                         ocr_confidence=round(confidence, 6),
                                         engine="ppocrv5" if mode == "peer" else "ppocrv6_small",
                                         source="alternate_field_region"))
        return readings

    def read_fields(self, crops, boxes, samples):
        """Return the normal passage result plus numeric observations for selective retries."""
        if set(crops) != set(CAMERA_INSPECTION_ORDER):
            raise ValueError("Selective OCR needs front, back_left and back_right crossing crops.")
        positions = {}
        native = []
        alternate = []
        for position, (images, locations) in {"middle": (crops, boxes), **samples}.items():
            if not images:
                continue
            rgb = {cam: np.asarray(images[cam].convert("RGB")) for cam in CAMERA_INSPECTION_ORDER if cam in images}
            proposals = self.models.detect(rgb, limit=3)
            first = {}
            for camera, regions in proposals.items():
                best_boxes = {}
                for region in regions:
                    best_boxes.setdefault(region["field"], region)
                first[camera] = list(best_boxes.values())
            views, fields = self._read_images(rgb, locations, first)
            native.extend(dict(row, rank=1, position=position) for view in views.values() for row in view["candidates"])
            alternate.extend(self._alternate_reads(rgb, locations, proposals, position))
            positions[position] = dict(boxes=locations, views=views, fields=fields)
        fields = combine_position_fields({p: sample["fields"] for p, sample in positions.items()})
        readings = native + alternate
        return dict(ocr_status="complete", ocr=positions.pop("middle")["views"], ocr_samples=positions,
                    ocr_fields=_select_fields(fields, readings)), readings
