"""Numeric parsing and field selection shared by the modular and original readers."""

from datetime import date
from decimal import Decimal
import re

NUMERIC = re.compile(r"[0-9]+(?:\s*[.,/-]\s*[0-9]+)*")
NUMBER_EDGES = tuple(".,/+-")
TARE_LABELS = {"t", "tw", "tara", "tarra", "tare"}
WEIGHT_LABEL = re.compile(r"\b(?:tw|tara|tarra|tare|netto|net|butaan|propaan|butane|propane)\b", re.I)
LIMITS = {"min_field_confidence", "min_ocr_confidence", "min_margin"}
MIN_DATE_YEAR = 2000  # older stamped dates, e.g. manufacture years, are not candidates (#37)
MAX_DATE_YEAR = 2040  # recordings are from 2025 and an approval lasts at most 15 years
TARE_RANGE_KG = (5.0, 25.0)  # plausible tare of these cylinders; other values are misreads


def marking_key(field, value):
    """Compare tare readings at tenths of a kilogram and approval years exactly."""
    return int(Decimal(str(value)) * 10) if field == "tare_kg" else int(value)


def parse_candidates(field, text):
    """Keep whole numeric spans; never recover a valid fragment of malformed text."""
    candidates = []
    previous_end = 0
    for match in NUMERIC.finditer(text):
        before, after = text[:match.start()], text[match.end():]
        context = text[previous_end:match.start()]
        previous_end = match.end()
        if before.rstrip().endswith(NUMBER_EDGES) or after.lstrip().startswith(NUMBER_EDGES):
            continue
        raw = re.sub(r"\s+", "", match.group())
        value = None
        if field.endswith("_kg") and re.fullmatch(r"\d{1,2}(?:[.,]\d{1,2})?", raw):
            attached_label = re.search(r"[a-z]+$", before, re.I)
            if after[:1].isalpha() and not re.match(r"kg\b", after, re.I):
                continue
            labels = WEIGHT_LABEL.findall(context)
            label = attached_label.group().lower() if attached_label else (labels[-1].lower() if labels else None)
            if label and label not in TARE_LABELS:
                continue
            if re.match(r"\s*(?:l\b|lit(?:er|re))", after, re.I):
                continue
            if not label and re.match(r"\s*(?:kg\s+)?net(?:to)?\b", after, re.I):
                continue
            value = float(raw.replace(",", ".")) or None
            if value is not None and not TARE_RANGE_KG[0] <= value <= TARE_RANGE_KG[1]:
                continue
        elif field.endswith("_date"):
            if before[-1:].isalnum() or after[:1].isalnum() or re.search(r"\bun\s*$", before, re.I):
                continue  # e.g. UN1965 and serial numbers
            parts = re.split(r"[/.-]", raw)
            try:
                if len(parts) == 1 and re.fullmatch(r"(?:19|20)\d{2}", raw):
                    value = raw
                elif len(parts) == 2:
                    year, month = parts if len(parts[0]) == 4 else parts[::-1]
                    if len(year) in (2, 4) and 1 <= len(month) <= 2:
                        year = int(year)
                        if year < 100:
                            year += 1900 if year >= 50 else 2000
                        date(year, int(month), 1)
                        if 1900 <= year <= 2099:
                            value = f"{year}-{int(month):02d}"
                elif re.fullmatch(r"(?:19|20)[0-9]{2}-[0-9]{2}-[0-9]{2}", raw):
                    value = date.fromisoformat(raw).isoformat()
            except ValueError:
                pass
            if value is not None and not MIN_DATE_YEAR <= int(value[:4]) <= MAX_DATE_YEAR:
                value = None  # the raw text stays in the readings for review
        if value is not None:
            candidates.append({"value": value, "start": match.start(), "end": match.end(),
                               "value_text": match.group()})
    return candidates


def parse_value(field, text):
    """Compatibility helper: only return an unambiguous normalized value."""
    values = {candidate["value"] for candidate in parse_candidates(field, text)}
    return next(iter(values)) if len(values) == 1 else None


def unit_score(value):
    return (isinstance(value, (int, float)) and not isinstance(value, bool)
            and 0 <= value <= 1)


def plausible_value(field, value):
    """Validate a normalized field, including values from older saved candidates."""
    if field.endswith("_kg"):
        return type(value) in (int, float) and TARE_RANGE_KG[0] <= value <= TARE_RANGE_KG[1]
    if field.endswith("_date"):
        return value is not None and parse_value(field, str(value)) == str(value)
    return False


def select_fields(views, config, provenance=None):
    """Gate observations, group equal values, then rank by the best eligible observation.

    Scores are ranking heuristics, not probabilities. Repeated reads by one engine get no
    vote bonus. A value read by both EasyOCR and PARSeq is agreed: it skips the OCR
    confidence minimum, because EasyOCR can be confidently wrong, and ranks before values
    that are not agreed. Only engines with a qualifying field box can corroborate a value.
    The caller supplies provenance for the matched bottle views.
    """
    selected = {}
    for field, limits in config["fields"].items():
        configured = all(value is not None for value in limits.values())
        groups = {}
        for view_name, view in views.items():
            for candidate in view["candidates"]:
                if candidate["field"] != field or candidate["value"] is None:
                    continue
                field_score, text_score = candidate["field_confidence"], candidate["ocr_confidence"]
                if any(score is not None and not unit_score(score) for score in (field_score, text_score)):
                    raise ValueError("Candidate confidence must be finite and in [0, 1].")
                scored = field_score is not None and text_score is not None
                score = field_score ** config["alpha"] * text_score ** (1 - config["alpha"]) if scored else None
                observation = {**candidate, "view": view_name, "score": score}
                if provenance is not None:
                    crop = provenance[view_name]
                    observation.update(camera=view_name, frame=crop["frame"], track_id=crop["track_id"],
                                       bottle_box=crop["box"])
                if "image_path" in view:
                    observation["image_path"] = view["image_path"]
                groups.setdefault(candidate["value"], []).append(observation)
        alternatives = []
        for value, observations in groups.items():
            supporting_engines = {
                c.get("engine", "easyocr") for c in observations
                if not configured or (c["field_confidence"] is not None
                                      and c["field_confidence"] >= limits["min_field_confidence"])
            }
            agreed = len(supporting_engines) > 1
            plausible = plausible_value(field, value)
            for c in observations:
                c["qualified"] = (plausible and configured and c["score"] is not None
                                  and c["field_confidence"] >= limits["min_field_confidence"]
                                  and (agreed or c["ocr_confidence"] >= limits["min_ocr_confidence"]))
            observations.sort(key=lambda c: (c["qualified"], c["score"] if c["score"] is not None else -1), reverse=True)
            best = observations[0]
            alternatives.append({"value": value, "score": best["score"], "qualified": best["qualified"],
                                 "agreed": agreed, "support_views": sorted({c["view"] for c in observations}),
                                 "observations": observations})
            if not plausible:
                alternatives[-1]["rejection_reason"] = "out_of_range"
        alternatives.sort(key=lambda c: (c["qualified"], c["agreed"], c["score"] if c["score"] is not None else -1),
                          reverse=True)
        eligible = [c for c in alternatives if c["qualified"]]
        # An agreed value outranks unagreed ones; the margin compares values of the same kind.
        rivals = [c for c in eligible[1:] if c["agreed"] == eligible[0]["agreed"]]
        margin = eligible[0]["score"] - rivals[0]["score"] if rivals else None
        if not alternatives:
            status = "missing"
        elif all(c.get("rejection_reason") == "out_of_range" for c in alternatives):
            status = "out_of_range"
        elif not configured:
            status = "unconfigured"
        elif not any(c["score"] is not None for c in alternatives):
            status = "unscored"
        elif not eligible:
            status = "low_confidence"
        elif margin is not None and (margin <= 0 or margin < limits["min_margin"]):
            status = "ambiguous"
        else:
            status = "accepted"
        selected[field] = {"value": eligible[0]["value"] if status == "accepted" else None,
                           "status": status, "margin": margin,
                           "best": alternatives[0]["observations"][0] if alternatives else None,
                           "alternatives": alternatives}
    return selected
