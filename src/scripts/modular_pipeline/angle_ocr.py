"""Confirm unresolved field readings using other views of the same tracked bottle."""

import math
from collections import defaultdict
from typing import NamedTuple

import cv2
import numpy as np

if __package__:
    from .ocr_values import marking_key
    from .cautious_ocr import field_patch, independent_votes
    from .fast_ocr import _number
    from .passage_crops import _read_box
    from .pipeline_config import VIDEO_CAMERAS
else:
    from ocr_values import marking_key
    from cautious_ocr import field_patch, independent_votes
    from fast_ocr import _number
    from passage_crops import _read_box
    from pipeline_config import VIDEO_CAMERAS


# Fractions of the camera width, interleaved with the three original OCR positions.
ANGLE_POSITIONS = (.17, .25, .355, .425, .575, .645, .75, .83)


def _track_views(group, anchors, width, height, start, end):
    """Choose one unused, valid track observation near each image position."""
    if width <= 0 or height <= 0 or not anchors:
        return []
    unique = group[~group.frame.duplicated(keep=False)]
    candidates = []
    for row in unique.itertuples(index=False):
        frame = int(row.frame)
        if not start <= frame < end or any(abs(frame - prior) <= 2 for prior in anchors):
            continue
        x1, y1, x2, y2 = int(row.x1), int(row.y1), int(row.x2), int(row.y2)
        if min(width, x2) - max(0, x1) < 60 or min(height, y2) - max(0, y1) < 60:
            continue
        candidates.append(((x1 + x2) / (2 * width), row))

    chosen = {}
    if candidates:
        for target in ANGLE_POSITIONS:
            position, row = min(candidates, key=lambda pair: (abs(pair[0] - target), pair[1].frame))
            if abs(position - target) <= .06:
                chosen[int(row.frame)] = row
    return [chosen[frame] for frame in sorted(chosen)]


def _mark_quality(image):
    """Prefer sharp, legible strokes with few clipped highlights or shadows."""
    gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
    h, w = gray.shape
    gray = cv2.resize(gray, (max(24, min(160, round(w * 40 / h))), 40), interpolation=cv2.INTER_AREA)
    dx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
    dy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
    edge = float(np.sqrt(dx * dx + dy * dy).mean())
    clipped = float(((gray <= 8) | (gray >= 247)).mean())
    low, high = np.percentile(gray, [10, 90])
    return math.log1p(edge) * (1 - .65 * clipped) + .009 * min(110, high - low)


class _Region(NamedTuple):
    quality: float
    frame: int
    detection: float
    image: np.ndarray
    box: list


def _two_views(regions):
    chosen = []
    for region in sorted(regions, key=lambda item: item.quality, reverse=True):
        if all(abs(region.frame - other.frame) >= 3 for other in chosen):
            chosen.append(region)
            if len(chosen) == 2:
                break
    return sorted(chosen, key=lambda item: item.frame)


def _recognize_views(models, regions):
    batch = defaultdict(list)
    for (camera, field), candidates in regions.items():
        for _, frame, detection, image, box in _two_views(candidates):
            raw = field_patch(image, box, "raw")
            gray = cv2.cvtColor(raw, cv2.COLOR_RGB2GRAY)
            gray = cv2.createCLAHE(clipLimit=1.6, tileGridSize=(4, 4)).apply(gray)
            patches = (raw, field_patch(image, box, "wide"), field_patch(image, box, "trim"),
                       cv2.cvtColor(gray, cv2.COLOR_GRAY2RGB))
            for patch in patches:
                h, w = patch.shape[:2]
                if min(h, w) >= 4:
                    # Batch only equal input widths to preserve each crop's padding and reader backend.
                    width = max(128, min(768, math.ceil(48 * w / h / 32) * 32))
                    batch[width].append((camera, field, frame, detection, patch))

    reads = []
    for jobs in batch.values():
        outputs = models.recognize([job[-1] for job in jobs])
        for (camera, field, frame, detection, _), (text, confidence) in zip(jobs, outputs, strict=True):
            value, labeled, _ = _number(text, field)
            if value is not None:
                reads.append(dict(field=field, camera=camera, frame=frame, value=value,
                                  labeled=labeled, ocr_confidence=round(confidence, 5),
                                  field_confidence=detection, source="extra_angle"))
    return reads


def _confirm(field, readings):
    """Count each camera/frame once per value and require fresh independent support."""
    bins = defaultdict(list)
    for row in readings:
        if row["field"] != field or row["value"] is None or row["field_confidence"] < .025:
            continue
        fresh = row.get("source") == "extra_angle"
        confidence = row["ocr_confidence"]
        if confidence < (.58 if fresh else .56):
            continue
        key = marking_key(field, row["value"])
        quality = confidence + .28 * row["field_confidence"] + .13 * row["labeled"]
        bins[key].append((quality, row))

    candidates = []
    for reads in bins.values():
        value, best = independent_votes(reads)
        cameras = {row["camera"] for _, row in best}
        strength = sum(min(score, 1.25) for score, _ in best[:5]) + .52 * (len(cameras) - 1)
        enough = len(best) >= 2 and any(row.get("source") == "extra_angle" and row["ocr_confidence"] >= .73
                                        for _, row in best)
        candidates.append((strength, enough, value))

    if not candidates:
        return None
    candidates.sort(key=lambda result: result[0], reverse=True)
    strength, enough, value = candidates[0]
    runner_up = candidates[1][0] if len(candidates) > 1 else 0
    return value if enough and strength - runner_up > .31 else None


def read_angles(models, fields, observations, position_boxes, passage, last_frame):
    """Return supported readings for requested blanks and the latest aligned frame examined."""
    last = last_frame
    if not fields:
        return {}, last
    deadline = last_frame + math.floor(passage.fps)
    regions = defaultdict(list)
    for (index, _, _), group in zip(passage.crossings, passage.groups, strict=True):
        camera = VIDEO_CAMERAS[index]
        capture = passage.captures[index]
        offset = passage.offsets[index]
        anchors = [boxes[camera]["frame"] for boxes in position_boxes.values() if camera in boxes]
        rows = _track_views(group, anchors, int(capture.get(cv2.CAP_PROP_FRAME_WIDTH)),
                            int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT)), passage.start + offset,
                            min(passage.end, deadline + 1) + offset)
        for row in rows:
            last = max(last, int(row.frame) - offset)
            crop = _read_box(capture, row)
            if crop is None:
                continue
            image, _ = crop
            for proposal in models.detect({camera: image})[camera]:
                field, box = proposal["field"], proposal["box"]
                if field not in fields:
                    continue
                raw = field_patch(image, box, "raw")
                if min(raw.shape[:2]) < 5:
                    continue
                detector_score = round(proposal["field_confidence"], 5)
                quality = round(_mark_quality(raw), 5) + 1.6 * detector_score
                regions[camera, field].append(_Region(quality, int(row.frame), detector_score, image, box))
    readings = [*observations, *_recognize_views(models, regions)]
    values = {}
    for field in fields:
        value = _confirm(field, readings)
        if value is not None:
            values[field] = value
    return values, last
