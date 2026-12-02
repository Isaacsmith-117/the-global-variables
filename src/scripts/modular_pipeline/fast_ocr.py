"""Read tare and approval year from three bottle crops with the small PP-OCRv6 reader."""

from collections import defaultdict
import re
import unicodedata

import cv2
import numpy as np

if __package__:
    from .ocr_values import NUMERIC, parse_value, plausible_value
    from .pipeline_config import CAMERA_INSPECTION_ORDER, OCR_FIELDS, OCR_PAD, TARE_TOLERANCE_KG
else:
    from ocr_values import NUMERIC, parse_value, plausible_value
    from pipeline_config import CAMERA_INSPECTION_ORDER, OCR_FIELDS, OCR_PAD, TARE_TOLERANCE_KG


DECIMAL = re.compile(r"(?<![\d.,])([0-9]{1,2}[.,][0-9]{1,2})(?![\d.,])")
STAMP_DECIMAL = re.compile(r"(?<![\d.,:])([0-9]{1,2}[:;][0-9]{1,2})(?![\d.,:])")
YEAR = re.compile(r"(?<!\d)(20[0-9]{2})(?!\d)")
TARE_LABEL = re.compile(r"(?:TARR?A|TARE|TW)[:=]?[+-]?$")
OTHER_WEIGHT = re.compile(r"(?:NETT?O?|PROPAAN|BUTAAN|PROPANE?|BUTANE?)[:=]?$")


def _number(text, field):
    """Read a printed decimal or year. Reject conflicting values within one patch."""
    text = unicodedata.normalize("NFKC", text).upper().replace(" ", "").replace("·", ".")
    malformed_dates = []
    if field == "approval_until_date":
        malformed_dates = [t.span() for t in NUMERIC.finditer(text)
                           if not t.group().isdigit() and parse_value(field, t.group()) is None]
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
        eligible = [r for r in rows if r["ocr_confidence"] >= .5
                    and (mode == "screen" or r["field_confidence"] >= .10)]
        if not eligible:
            continue
        cameras = sorted({r["view"] for r in eligible})
        labeled = any(r["labeled"] for r in eligible)
        strong = max(r["ocr_confidence"] for r in eligible) >= .85
        if mode == "supported" and len(cameras) == 1 and not (strong or (field == "tare_kg" and labeled)):
            continue
        modes = len({r["method"] for r in eligible})
        eligible.sort(key=_evidence_score, reverse=True)
        score = _evidence_score(eligible[0]) + .36 * (len(cameras) - 1) + .08 * (modes - 1)
        alternatives.append(dict(value=value, score=score, support_views=cameras, observations=eligible))

    alternatives.sort(key=lambda a: (a["score"], a["value"]), reverse=True)
    best = alternatives[0] if alternatives else None
    status = "accepted" if best else ("low_confidence" if groups else "missing")
    margin = best["score"] - alternatives[1]["score"] if len(alternatives) > 1 else None
    if margin is not None and margin < .075:
        close = [a for a in alternatives if best["score"] - a["score"] < .075]
        values = [a["value"] for a in close]
        cameras = {c for a in close for c in a["support_views"]}
        if (field != "tare_kg" or mode == "screen" or len(cameras) < 2
                or max(values) - min(values) > TARE_TOLERANCE_KG + 1e-9):
            status = "ambiguous"
    return dict(status=status, value=best["value"] if status == "accepted" else None, margin=margin,
                best=best["observations"][0] if best else None, alternatives=alternatives)


def combine_position_fields(position_fields):
    """Vote on each printed field using one vote per camera exposure, irrespective of transforms."""
    fields = {}
    for field in OCR_FIELDS:
        middle = position_fields["middle"][field]
        evidence = defaultdict(dict)
        for readings in position_fields.values():
            reading = readings[field]
            value = reading["value"]
            if value is None:
                continue
            winner = next(a for a in reading["alternatives"] if a["value"] == value)
            for row in winner["observations"]:
                image = (row["camera"], row["frame"])
                evidence[value].setdefault(image, row)

        if not evidence:
            fields[field] = middle
            continue
        ranked = []
        for value, images in evidence.items():
            cameras = sorted({camera for camera, _ in images})
            ranked.append(dict(value=value, exposures=len(images), support_views=cameras,
                               observations=list(images.values())))

        def support(candidate):
            return candidate["exposures"], len(candidate["support_views"])

        ranked.sort(key=support, reverse=True)
        top = ranked[0]
        if len(ranked) > 1 and support(top) == support(ranked[1]):
            status = "ambiguous"
        else:
            status = "accepted"
        fields[field] = dict(status=status, value=top["value"] if status == "accepted" else None,
                             best=top["observations"][0], alternatives=ranked)
    return fields


def _tilt(image, degrees):
    h, w = image.shape[:2]
    transform = cv2.getRotationMatrix2D((w / 2, h / 2), degrees, 1)
    cosine, sine = abs(transform[0, 0]), abs(transform[0, 1])
    width, height = max(1, round(w * cosine + h * sine)), max(1, round(h * cosine + w * sine))
    transform[:, 2] += [(width - w) / 2, (height - h) / 2]
    aligned = cv2.warpAffine(image, transform, (width, height), borderMode=cv2.BORDER_REPLICATE)
    margin = int(height * .17)
    return aligned[margin:height-margin] if margin else aligned


def _contrast(image):
    gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
    gray = cv2.createCLAHE(clipLimit=2.5, tileGridSize=(6, 4)).apply(gray)
    return cv2.cvtColor(gray, cv2.COLOR_GRAY2RGB)


class FastBottleOCR:
    def __init__(self, models):
        self.models = models

    def read_bottle(self, crops, boxes=None, *, can_retry=None):
        """Read both fields from one passage and retain the camera evidence behind each result."""
        if set(crops) != set(CAMERA_INSPECTION_ORDER):
            raise ValueError("Fast OCR needs front, back_left and back_right crops from one bottle.")
        images = {camera: np.asarray(crops[camera].convert("RGB"))
                  for camera in CAMERA_INSPECTION_ORDER}
        return self._read_images(images, boxes, self.models.detect(images), can_retry=can_retry)

    def _read_images(self, images, boxes, proposals, *, can_retry=None):
        regions = []
        for camera, image in images.items():
            # The detector returns one best box per field. Preserve the benchmark batch order.
            for region in sorted(proposals[camera], key=lambda p: OCR_FIELDS.index(p["field"])):
                x, y, right, bottom = region["box"]
                patch = image[max(0, y-OCR_PAD):bottom+OCR_PAD, max(0, x-OCR_PAD):right+OCR_PAD]
                evidence = dict(region, view=camera, camera=camera, engine="ppocrv6_small", source="field_region")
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
        # Use the simple raw-only vote to decide which fields need image enhancement.
        missing = {f for f in OCR_FIELDS if _select(readings, f, "screen")["value"] is None}
        retry = [(r, im) for r, im, _ in regions if r["field"] in missing]
        if retry and (can_retry is None or can_retry()):
            read_stage([(r, _contrast(im), "contrast") for r, im in retry])
            if can_retry is None or can_retry():
                angled = []
                for region, patch in retry:
                    if (region["field"] == "tare_kg" and region["field_confidence"] >= .15
                            and patch.shape[0] > .48 * patch.shape[1]):
                        for angle in (-34, 34):
                            angled.append((region, _tilt(patch, angle), f"tilt{angle}"))
                read_stage(angled)

        views = {}
        for camera, image in images.items():
            seen = [r for r in readings if r["view"] == camera]
            views[camera] = dict(image_size=[image.shape[1], image.shape[0]], proposals=proposals[camera],
                                 readings=seen, candidates=[r for r in seen if r["value"] is not None])
        tare = _select(readings, "tare_kg", "raw")
        if tare["value"] is None:
            tare = _select(readings, "tare_kg", "supported")
        return views, {"tare_kg": tare, "approval_until_date": _select(readings, "approval_until_date", "supported")}
