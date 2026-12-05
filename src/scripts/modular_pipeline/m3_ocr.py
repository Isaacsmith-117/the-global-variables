"""YOLO field localization and small PP-OCRv6 text recognition on bottle crops."""

from collections import defaultdict
from datetime import date
import re
import unicodedata

import cv2
import numpy as np

from .pipeline_config import CAMERA_INSPECTION_ORDER, OCR_FIELDS, OCR_PAD, TARE_TOLERANCE_KG


NUMERIC = re.compile(r"[0-9]+(?:\s*[.,/-]\s*[0-9]+)*")
DECIMAL = re.compile(r"(?<![\d.,])([0-9]{1,2}[.,][0-9]{1,2})(?![\d.,])")
STAMP_DECIMAL = re.compile(r"(?<![\d.,:])([0-9]{1,2}[:;][0-9]{1,2})(?![\d.,:])")
YEAR = re.compile(r"(?<!\d)(20[0-9]{2})(?!\d)")
TARE_LABEL = re.compile(r"(?:TARR?A|TARE|TW)[:=]?[+-]?$")
OTHER_WEIGHT = re.compile(r"(?:NETT?O?|PROPAAN|BUTAAN|PROPANE?|BUTANE?)[:=]?$")
TARE_RANGE_KG = (5.0, 25.0)
MIN_DATE_YEAR = 2000
MAX_DATE_YEAR = 2040


def parse_value(field, text):
    """Return one normalized, unambiguous tare or approval date/year."""
    values = set()
    if field == "tare_kg":
        for match in DECIMAL.finditer(text):
            value = float(match[1].replace(",", "."))
            if TARE_RANGE_KG[0] <= value <= TARE_RANGE_KG[1]:
                values.add(value)
        if not values and re.fullmatch(r"\s*\d{1,2}\s*", text):
            value = float(text)
            if TARE_RANGE_KG[0] <= value <= TARE_RANGE_KG[1]:
                values.add(value)
    elif field == "approval_until_date":
        for match in NUMERIC.finditer(text):
            raw = re.sub(r"\s+", "", match.group())
            try:
                if re.fullmatch(r"(?:19|20)\d{2}", raw):
                    value = raw
                elif re.fullmatch(r"(?:19|20)\d{2}-\d{2}-\d{2}", raw):
                    value = date.fromisoformat(raw).isoformat()
                else:
                    parts = re.split(r"[/.-]", raw)
                    if len(parts) != 2:
                        continue
                    year, month = parts if len(parts[0]) == 4 else parts[::-1]
                    year = int(year)
                    if year < 100:
                        year += 1900 if year >= 50 else 2000
                    date(year, int(month), 1)
                    value = f"{year}-{int(month):02d}"
                if MIN_DATE_YEAR <= int(value[:4]) <= MAX_DATE_YEAR:
                    values.add(value)
            except ValueError:
                continue
    return next(iter(values)) if len(values) == 1 else None


def plausible_value(field, value):
    """Check normalized values before they can qualify for station clearance."""
    if field == "tare_kg":
        return type(value) in (int, float) and TARE_RANGE_KG[0] <= value <= TARE_RANGE_KG[1]
    if field == "approval_until_date":
        return value is not None and parse_value(field, str(value)) == str(value)
    return False


def _number(text, field):
    """Read a printed decimal or year. Reject conflicting values within one patch."""
    text = unicodedata.normalize("NFKC", text).upper().replace(" ", "").replace("·", ".")
    malformed_dates = []
    if field == "approval_until_date":
        malformed_dates = [token.span() for token in NUMERIC.finditer(text)
                           if not token.group().isdigit() and parse_value(field, token.group()) is None]
    for pattern in ((DECIMAL, STAMP_DECIMAL) if field == "tare_kg" else (YEAR,)):
        found = {}
        for match in pattern.finditer(text):
            before, after = text[:match.start()], text[match.end():]
            labeled = bool(TARE_LABEL.search(before) or re.match(r"K[G6]", after))
            if field == "tare_kg":
                if OTHER_WEIGHT.search(before) or after.startswith(("L", "BAR")):
                    continue
                if not TARE_LABEL.search(before) and re.match(r"(?:K[G6])?NET", after):
                    continue
                if pattern is STAMP_DECIMAL and not labeled:
                    continue
                value = float(re.sub(r"[,;:]", ".", match[1]))
            else:
                if before.endswith("UN") or (re.search(r"[A-Z]$", before) and after[:1].isalpha()):
                    continue
                if any(start <= match.start() < end for start, end in malformed_dates):
                    continue
                value = match[1]
            if plausible_value(field, value):
                found[value] = found.get(value, False) or labeled
        if found:
            if len(found) == 1:
                value, labeled = next(iter(found.items()))
                return value, labeled, pattern is STAMP_DECIMAL
            break
    return None, False, False


def _evidence_score(row):
    return row["ocr_confidence"] + .14 * row["labeled"] + .10 * row["field_confidence"]


def _select(readings, field, mode):
    """Rank distinct values. Only independent cameras and distinct transforms earn bonuses."""
    groups = defaultdict(list)
    for row in readings:
        if row["field"] != field or row["value"] is None:
            continue
        if mode == "raw" and row["method"] != "raw":
            continue
        if mode == "screen" and row["stamp_punctuation"]:
            continue
        groups[row["value"]].append(row)
    alternatives = []
    for value, rows in groups.items():
        eligible = [row for row in rows if row["ocr_confidence"] >= .5
                    and (mode == "screen" or row["field_confidence"] >= .10)]
        if not eligible:
            continue
        cameras = sorted({row["view"] for row in eligible})
        labeled = any(row["labeled"] for row in eligible)
        strong = max(row["ocr_confidence"] for row in eligible) >= .85
        if mode == "supported" and len(cameras) == 1 and not (strong or (field == "tare_kg" and labeled)):
            continue
        modes = len({row["method"] for row in eligible})
        eligible.sort(key=_evidence_score, reverse=True)
        score = _evidence_score(eligible[0]) + .36 * (len(cameras) - 1) + .08 * (modes - 1)
        alternatives.append(dict(value=value, score=score, support_views=cameras, observations=eligible))

    alternatives.sort(key=lambda alternative: (alternative["score"], alternative["value"]), reverse=True)
    best = alternatives[0] if alternatives else None
    status = "accepted" if best else ("low_confidence" if groups else "missing")
    margin = best["score"] - alternatives[1]["score"] if len(alternatives) > 1 else None
    if margin is not None and margin < .075:
        close = [alternative for alternative in alternatives if best["score"] - alternative["score"] < .075]
        values = [alternative["value"] for alternative in close]
        cameras = {camera for alternative in close for camera in alternative["support_views"]}
        if (field != "tare_kg" or mode == "screen" or len(cameras) < 2
                or max(values) - min(values) > TARE_TOLERANCE_KG + 1e-9):
            status = "ambiguous"
    return dict(status=status, value=best["value"] if status == "accepted" else None, margin=margin,
                best=best["observations"][0] if best else None, alternatives=alternatives)


def _tilt(image, degrees):
    height, width = image.shape[:2]
    transform = cv2.getRotationMatrix2D((width / 2, height / 2), degrees, 1)
    cosine, sine = abs(transform[0, 0]), abs(transform[0, 1])
    out_width = max(1, round(width * cosine + height * sine))
    out_height = max(1, round(height * cosine + width * sine))
    transform[:, 2] += [(out_width - width) / 2, (out_height - height) / 2]
    aligned = cv2.warpAffine(image, transform, (out_width, out_height), borderMode=cv2.BORDER_REPLICATE)
    margin = int(out_height * .17)
    return aligned[margin:out_height - margin] if margin else aligned


def _contrast(image):
    gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
    gray = cv2.createCLAHE(clipLimit=2.5, tileGridSize=(6, 4)).apply(gray)
    return cv2.cvtColor(gray, cv2.COLOR_GRAY2RGB)


class BottleOCR:
    """Read tare and approval markings from one matched three-camera bottle."""

    def __init__(self, models):
        self.models = models

    @classmethod
    def from_directory(cls, directory):
        from .ocr_init import FastOCRModels
        models = FastOCRModels(directory)
        models.warmup()
        return cls(models)

    def read_bottle(self, crops, boxes=None):
        if set(crops) != set(CAMERA_INSPECTION_ORDER):
            raise ValueError("OCR needs front, back_left and back_right crops from one bottle.")
        images = {camera: np.asarray(crops[camera].convert("RGB")) for camera in CAMERA_INSPECTION_ORDER}
        proposals = self.models.detect(images)
        regions = []
        for camera, image in images.items():
            for region in sorted(proposals[camera], key=lambda proposal: OCR_FIELDS.index(proposal["field"])):
                x, y, right, bottom = region["box"]
                patch = image[max(0, y - OCR_PAD):bottom + OCR_PAD,
                              max(0, x - OCR_PAD):right + OCR_PAD]
                evidence = dict(region, view=camera, camera=camera,
                                engine="ppocrv6_small", source="field_region")
                if boxes is not None:
                    box = boxes[camera]
                    evidence.update(frame=box["frame"], track_id=box["track_id"], bottle_box=box["box"])
                regions.append((evidence, patch, "raw"))

        readings = []

        def read_stage(batch):
            texts = self.models.recognize([patch for _, patch, _ in batch]) if batch else []
            for (region, _, method), (text, confidence) in zip(batch, texts, strict=True):
                value, labeled, punctuation = _number(text, region["field"])
                readings.append(dict(region, method=method, text=text, ocr_confidence=confidence,
                                     value=value, labeled=labeled, stamp_punctuation=punctuation))

        read_stage(regions)
        missing = {field for field in OCR_FIELDS if _select(readings, field, "screen")["value"] is None}
        retry = [(region, patch) for region, patch, _ in regions if region["field"] in missing]
        if retry:
            read_stage([(region, _contrast(patch), "contrast") for region, patch in retry])
            angled = []
            for region, patch in retry:
                if (region["field"] == "tare_kg" and region["field_confidence"] >= .15
                        and patch.shape[0] > .48 * patch.shape[1]):
                    for angle in (-34, 34):
                        angled.append((region, _tilt(patch, angle), f"tilt{angle}"))
            read_stage(angled)

        views = {}
        for camera, image in images.items():
            seen = [reading for reading in readings if reading["view"] == camera]
            views[camera] = dict(image_size=[image.shape[1], image.shape[0]], proposals=proposals[camera],
                                 readings=seen, candidates=[reading for reading in seen
                                                            if reading["value"] is not None])
        tare = _select(readings, "tare_kg", "raw")
        if tare["value"] is None:
            tare = _select(readings, "tare_kg", "supported")
        fields = {
            "tare_kg": tare,
            "approval_until_date": _select(readings, "approval_until_date", "supported"),
        }
        return views, fields


__all__ = ["BottleOCR", "NUMERIC", "parse_value", "plausible_value"]
