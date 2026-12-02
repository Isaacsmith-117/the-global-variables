"""Recover unresolved bottle markings from printed lines across the upper bottle."""

from collections import Counter, defaultdict
from dataclasses import dataclass
import math
import re

import cv2
import numpy as np

if __package__:
    from .ocr_values import MIN_DATE_YEAR, MAX_DATE_YEAR, TARE_RANGE_KG, marking_key
else:
    from ocr_values import MIN_DATE_YEAR, MAX_DATE_YEAR, TARE_RANGE_KG, marking_key


TARE = "tare_kg"
YEAR = "approval_until_date"
# The two panels overlap so a stamp that crosses the center is still read as a line.
PANELS = ((.01, .58), (.42, .99))
MEAN = np.float32([.485, .456, .406])
STD = np.float32([.229, .224, .225])
PRODUCT = re.compile(r"NET(?:T?O)?|PRO[PFB]|B[UI]T[MAH]?A|BUT?MAN|CAPACIT|MENGSEL|LITRE|BRUTO|WATER")
TARE_PRODUCT = re.compile(r"NET(?:T?O)?|PROPA|BUTA|MENGSEL|CAPACIT|WATER|LITRE|BRUTO")
MANUFACTURE = re.compile(r"MFG|FABRIC|PROD(?:UC|UIT)")
TARE_MARK = re.compile(r"T[AE][RBP][RAE]{1,2}|TARR|TARE|TAR[AE]|TARR?A|TAR:|^TW")
YEAR_MARK = re.compile(r"P[1IL][5S][YV]|(?<![A-Z])EXP(?:IRY)?|UNTIL|VALID")
REGISTRATION = re.compile(r"(?:[.,]\d{1,2})\s*K[G6E]\s*[-/]?\s*(?:20\d|P15)")
WEIGHT_YEAR = re.compile(r"K[G6E][^A-Z]{0,5}(?:19[89]|20\d)\d")
WEIGHT = re.compile(r"(?<![\d.,])((?:[1-9]|1\d|2[0-5])\.\d{1,2})(?![\d.,])")
DATE = re.compile(r"(?<!\d)(20\d{2})(?!\d)")
TARE_CONTEXT = {"registration", "period", "tare_mark", "accepted_year", "year_mark"}
YEAR_CONTEXT = {"registration", "period", "tare_mark", "accepted_tare", "year_mark", "un"}


@dataclass(frozen=True)
class _Line:
    position: str
    camera: str
    frame: int
    x: float
    y: float
    height: float
    text: str
    confidence: float

    @property
    def view(self):
        return self.camera, self.frame


@dataclass(frozen=True)
class _Evidence:
    line: _Line
    value: float
    label: bool
    context: bool
    unit: bool
    near_box: bool


def _unwrap(rgb):
    height, width = rgb.shape[:2]
    angles = 1.4 * np.linspace(-1., 1., width, dtype=np.float32)
    source_x = np.clip(.5 * width + .5 * width * np.sin(angles), 0, width - 1)
    yy, xx = np.indices((height, width), np.float32)
    xx[:] = source_x
    color = cv2.remap(rgb, xx, yy, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    gray = cv2.cvtColor(color, cv2.COLOR_RGB2GRAY)
    small = cv2.resize(gray, (max(1, width // 8), max(1, height // 8)), interpolation=cv2.INTER_AREA)
    background = cv2.resize(cv2.GaussianBlur(small, (0, 0), 2.), (width, height))
    return color, cv2.addWeighted(gray, 2.4, background, -2., 65), source_x


def _panel_input(gray, panel):
    height, width = gray.shape
    x, y = int(width * panel[0]), int(height * .12)
    crop = gray[y:max(y + 1, int(height * .76)), x:max(x + 1, int(width * panel[1]))]
    h, w = crop.shape
    scale = min(640 / w, 480 / h)
    resized_w, resized_h = max(1, round(w * scale)), max(1, round(h * scale))
    resized = cv2.resize(crop, (resized_w, resized_h), interpolation=cv2.INTER_AREA)
    equalized = cv2.createCLAHE(clipLimit=2.1, tileGridSize=(8, 6)).apply(resized)
    pixels = cv2.addWeighted(resized, .38, equalized, .62, 0).astype(np.float32)
    tensor = np.zeros((3, 480, 640), np.float32)
    tensor[:, :resized_h, :resized_w] = ((pixels[:, :, None] / 255 - MEAN) / STD).transpose(2, 0, 1)
    return tensor, (x, y, resized_w, resized_h, w / resized_w, h / resized_h)


def _line_boxes(probability, geometry, shape):
    x, y, resized_w, resized_h, scale_x, scale_y = geometry
    height, width = shape[:2]
    heat = probability[:resized_h, :resized_w]
    contours, _ = cv2.findContours(np.uint8(heat > .17), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    for contour in contours:
        if cv2.contourArea(contour) < 5:
            continue
        left, top, w, h = cv2.boundingRect(contour)
        mask = np.zeros((h, w), np.uint8)
        cv2.drawContours(mask, [contour - [left, top]], 0, 1, -1)
        confidence = cv2.mean(heat[top:top+h, left:left+w], mask)[0]
        if confidence < .30:
            continue
        points = np.float32(contour.reshape(-1, 2) * [scale_x, scale_y] + [x, y])
        corners = cv2.boxPoints(cv2.minAreaRect(points))
        center = corners.mean(axis=0)
        along, across = corners[2] - corners[1], corners[1] - corners[0]
        if np.linalg.norm(across) > np.linalg.norm(along):
            along, across = across, along
        length, thickness = float(np.linalg.norm(along)), float(np.linalg.norm(across))
        if min(length, thickness) < 1:
            continue
        along = along / length
        if along[0] < 0:
            along = -along
        if not (.018 * width < length < .67 * width and .003 * height < thickness < .10 * height
                and length / thickness > 1.05 and abs(along[1]) < .92):
            continue
        score = (confidence + .17 * math.exp(-abs(center[1] / height - .53) / .21)
                 + .12 * math.exp(-abs(math.log(length / width / .11))))
        along_pad = along * (length + thickness * 1.04) / 2
        across_pad = np.array([-along[1], along[0]]) * (thickness * 1.72 + 2) / 2
        yield score, np.float32([center - along_pad - across_pad, center + along_pad - across_pad,
                                 center + along_pad + across_pad, center - along_pad + across_pad])


def _overlap(a, b):
    area, _ = cv2.intersectConvexConvex(a, b)
    return area / max(1., min(abs(cv2.contourArea(a)), abs(cv2.contourArea(b))))


def _straighten(color, quad):
    width = max(6, int(np.linalg.norm(quad[1] - quad[0])))
    height = max(3, int(np.linalg.norm(quad[3] - quad[0])))
    target = np.float32([(0, 0), (width-1, 0), (width-1, height-1), (0, height-1)])
    return cv2.warpPerspective(color, cv2.getPerspectiveTransform(quad, target), (width, height),
                               borderMode=cv2.BORDER_REPLICATE)


def _numbers(text, field):
    compact = re.sub(r"\s+", "", text.upper().replace("·", ".").replace(",", "."))
    if field == YEAR:
        values = [int(m[1]) for m in DATE.finditer(compact) if not compact[:m.start()].endswith("UN")]
    else:
        values = []
        for match in WEIGHT.finditer(compact):
            before, after = compact[:match.start()], compact[match.end():]
            value = float(match[1])
            if (value >= 5 and not TARE_PRODUCT.search(before[-12:]) and not TARE_PRODUCT.match(after)
                    and not re.match(r"L|BAR|MPA|M3", after)):
                values.append(value)
    return values if len(set(values)) == 1 else []


def _tags(text, accepted):
    tags = set()
    stripped = re.sub(r"[^A-Z0-9]", "", text)
    for name, match in (("product", PRODUCT.search(text)), ("manufacture", MANUFACTURE.search(text)),
                        ("year_mark", YEAR_MARK.search(text)), ("tare_mark", TARE_MARK.search(text)),
                        ("registration", REGISTRATION.search(text) or WEIGHT_YEAR.search(text)),
                        ("period", re.search(r"P[1IL][5S][YV]", stripped)),
                        ("un", re.search(r"UN[1IL]96[5S]|N1965", stripped))):
        if match:
            tags.add(name)
    for field, tag in ((TARE, "accepted_tare"), (YEAR, "accepted_year")):
        if accepted[field] is None:
            continue
        values = _numbers(text, field)
        if field == YEAR and not values:
            # One substituted glyph can locate an already accepted year, never create a new year.
            for token in re.findall(r"(?<![A-Z0-9])2[0O][0-9OZSBIL]{2}(?![A-Z0-9])", text):
                if sum(ch.isalpha() for ch in token) == 1:
                    values.append(int(token.translate(str.maketrans("OZSBIL", "025811"))))
        if any(marking_key(field, value) == marking_key(field, accepted[field]) for value in values):
            tags.add(tag)
    return tags


def _in_field(line, box):
    if box is None:
        return False
    x, y, right, bottom = box
    dx, dy = .2 * (right - x), .6 * (bottom - y)
    return x - dx <= line.x <= right + dx and y - dy <= line.y <= bottom + dy


def _candidates(lines, field, accepted, regions):
    by_view = defaultdict(list)
    for line in lines:
        if line.confidence > .55:
            by_view[line.view].append(line)
    candidates = defaultdict(list)
    is_tare = field == TARE
    for same_view in by_view.values():
        labels = [(line, _tags(line.text.upper().replace(" ", ""), accepted)) for line in same_view]
        for line in same_view:
            if line.confidence < .64:
                continue
            values = _numbers(line.text, field)
            if not values:
                continue
            near = set()
            for other, tags in labels:
                height = max(line.height, other.height)
                if abs(other.y - line.y) < 1.9 * height and abs(other.x - line.x) < 9 * height:
                    near.update(tags)
            text = line.text.upper().replace(" ", "")
            if is_tare:
                label = bool(TARE_MARK.search(text) or REGISTRATION.search(text))
                unit = bool(re.search(r"K[G6]", re.sub(r"[^A-Z0-9]", "", text)))
                unrelated = "product" in near
            else:
                label = bool(YEAR_MARK.search(text) or REGISTRATION.search(text) or WEIGHT_YEAR.search(text))
                unit = bool(re.fullmatch(r"\W*20[0-9]{2}\W*", text))
                unrelated = "manufacture" in near
            if unrelated and not label:
                continue
            context = label or bool(near & (TARE_CONTEXT if is_tare else YEAR_CONTEXT))
            near_box = _in_field(line, regions.get((line.position, line.camera, field)))
            for value in values:
                candidates[marking_key(field, value)].append(_Evidence(line, value, label, context, unit, near_box))
    return candidates


def _choose(candidates, field_views, field):
    ranked = []
    for key, hits in candidates.items():
        views = {hit.line.view for hit in hits}
        cameras = {camera for camera, _ in views}
        confidence = max(hit.line.confidence for hit in hits)
        labels = len({hit.line.view for hit in hits if hit.label})
        contexts = len({hit.line.view for hit in hits if hit.context})
        unit = any(hit.unit for hit in hits)
        near_box = any(hit.near_box for hit in hits)
        seen = field_views.get((field, key), set())
        corroborated = bool(seen and len(views | seen) >= 2)
        repeated = len(views) >= 2 and confidence >= .78
        if not ((corroborated and confidence >= .77 and (contexts or near_box or unit))
                or (repeated and (labels or (contexts and (unit or len(cameras) >= 2))))):
            continue
        score = (1.35 * len(views) + .36 * len(cameras) + min(labels, 3) + .55 * min(contexts, 2)
                 + .55 * unit + .8 * corroborated + .4 * near_box + confidence)
        counts = Counter(hit.value for hit in hits)
        value = min(counts, key=lambda val: (-counts[val], val))
        ranked.append((score, value))
    ranked.sort(reverse=True)
    if not ranked or len(ranked) > 1 and ranked[0][0] - ranked[1][0] <= .40:
        return None
    value = ranked[0][1]
    limits = TARE_RANGE_KG if field == TARE else (MIN_DATE_YEAR, MAX_DATE_YEAR)
    return value if limits[0] <= value <= limits[1] else None


class BroadOCR:
    """Search wider panels using the resident small reader and a generic text-line detector."""

    def __init__(self, detector_session, recognize):
        self.detector = detector_session
        self.recognize = recognize

    def _lines(self, images, boxes, position):
        if not images:
            return []
        unwrapped = {cam: _unwrap(np.asarray(image)) for cam, image in images.items()}
        proposals = defaultdict(list)
        for panel in PANELS:
            inputs = [_panel_input(gray, panel) for _, gray, _ in unwrapped.values()]
            maps = self.detector.run(None, {"x": np.stack([tensor for tensor, _ in inputs])})[0]
            for (cam, (color, _, _)), (_, geometry), heat in zip(unwrapped.items(), inputs, maps, strict=True):
                proposals[cam].extend(_line_boxes(heat[0], geometry, color.shape))
        patches = []
        for cam, found in proposals.items():
            color, _, source_x = unwrapped[cam]
            seen = []
            for _, quad in sorted(found, key=lambda item: -item[0]):
                if any(_overlap(quad, old) > .55 for old in seen):
                    continue
                seen.append(quad)
                original = quad.copy()
                original[:, 0] = np.interp(quad[:, 0], np.arange(len(source_x)), source_x)
                original = original.round(1).astype(float)
                x, y = original.mean(axis=0)
                height = max(4., np.linalg.norm(original[0] - original[3]))
                patches.append((_straighten(color, quad), (position, cam, boxes[cam]["frame"], x, y, height)))
                if len(seen) == 12:
                    break
        # The recognizer selects a network width per batch, so preserve aspect-ratio grouping.
        patches.sort(key=lambda pair: pair[0].shape[1] / pair[0].shape[0])
        lines = []
        for offset in range(0, len(patches), 6):
            group = patches[offset:offset+6]
            predictions = self.recognize([patch for patch, _ in group])
            for (_, location), (text, confidence) in zip(group, predictions, strict=True):
                lines.append(_Line(*location, text, round(confidence, 5)))
        return lines

    def read(self, images, boxes, fields, result, readings):
        """Return a value or None for each requested field. Distinct images can corroborate a line."""
        if not fields:
            return {}
        accepted = {field: result["ocr_fields"][field]["value"] for field in (TARE, YEAR)}
        views = {"middle": result["ocr"]}
        views.update({p: sample["views"] for p, sample in result["ocr_samples"].items()})
        regions = {}
        for position, cameras in views.items():
            for cam, evidence in cameras.items():
                for proposal in evidence["proposals"]:
                    regions.setdefault((position, cam, proposal["field"]), proposal["box"])
        field_views = defaultdict(set)
        for r in readings:
            if r["value"] is not None and r["ocr_confidence"] >= .67 and r["field_confidence"] >= .025:
                key = marking_key(r["field"], r["value"])
                field_views[r["field"], key].add((r["camera"], r["frame"]))
        lines = [line for p, views in images.items() for line in self._lines(views, boxes[p], p)]
        return {f: _choose(_candidates(lines, f, accepted, regions), field_views, f) for f in fields}
