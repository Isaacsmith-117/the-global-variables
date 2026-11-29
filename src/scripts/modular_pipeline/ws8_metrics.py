"""Score linked bottle passages against the three Workshop 8 grading metrics."""

import re
from decimal import Decimal, InvalidOperation
from math import sqrt

import pandas as pd

TARE_KG_COLUMNS = ("tarra", "Pr_Tare_KG", "tare_kg_prediction")


def _decimal_kg(value):
    try:
        tare = Decimal(str(value).strip().replace(",", "."))
    except InvalidOperation:
        return None
    return tare if tare.is_finite() else None


def _tare_kg(value):
    tare = _decimal_kg(value)
    return tare if tare is not None and tare > 0 else None


def _tenths_of_kg(tare):
    return int(tare * 10)


def _workbook_tare_kg(value):
    tare = _decimal_kg(value)
    if tare is not None:
        return _tenths_of_kg(tare) / 10
    if isinstance(value, str):
        # Preserve uncertain or alternative readings, e.g. 10.68?/11.25.
        return re.sub(r"(?<![\w.,])(\d+[.,]\d)\d+(?=\s*(?:[?/]|$))", r"\1", value)
    return value


def _rmse(errors):
    return sqrt(errors.pow(2).mean()) if errors.notna().any() else "N/A"


def score_ws8(rows):
    """Return the annotated Results rows and a Metric/Value/Basis summary."""
    result = rows.drop(columns=["verified_tare_kg", "verified_tare_kg_prediction"], errors="ignore").copy()
    missing = pd.Series(None, index=rows.index, dtype=object)
    method = rows.get("match_method", missing)
    matched = method.isin(("sequence", "bottle_id", "timestamp"))
    unmatched = method.isin(("unmatched_reference",))
    presented = int((matched | unmatched).sum())

    # Older exports can omit passage metadata. When present, require a synchronized
    # crossing in the actual clip. Missing OCR can still trigger a real station PUSH.
    eligible = matched.copy()
    if "matching_status_prediction" in rows:
        status = rows["matching_status_prediction"].astype("string").str.strip().str.lower()
        eligible &= status.isin(["matched"])
    if "crossing_in_clip_prediction" in rows:
        in_clip = rows["crossing_in_clip_prediction"].astype("string").str.strip().str.lower()
        eligible &= in_clip.isin(["true", "1", "1.0"])

    action = rows.get("station_action_prediction", missing).astype("string").str.strip().str.upper()
    operator = rows.get("Primagaz_status", missing).astype("string").str.strip().str.upper()
    push = eligible & action.isin(("PUSH",))
    fill = eligible & action.isin(("FILL",))
    operator_push = operator.isin(("NOK",))
    operator_fill = operator.isin(("OK",))
    tp = int((push & operator_push).sum())
    fp = int((push & operator_fill).sum())
    fn = int((fill & operator_push).sum())
    tn = int((fill & operator_fill).sum())
    f3_denominator = 10 * tp + 9 * fn + fp

    tare_read = eligible.copy()
    if "tare_status_prediction" in rows:
        status = rows["tare_status_prediction"].astype("string").str.strip().str.lower()
        tare_read &= status.isin(["accepted"])
    predicted = rows.get("tare_kg_prediction", missing).where(tare_read).map(_tare_kg)
    reference = rows.get("tarra", missing).map(_tare_kg)
    pairs = pd.DataFrame({"ai": predicted, "lecturer": reference}).dropna()
    # Use decimal kilograms for the safety threshold and the full-precision baseline.
    errors = ((pairs["ai"] - pairs["lecturer"]) * 1000).astype(float).reindex(rows.index)
    # An integer count of tenths discards all digits beyond the first decimal place.
    truncated_errors_g = pd.Series(
        [(_tenths_of_kg(ai) - _tenths_of_kg(ref)) * 100 for ai, ref in pairs.itertuples(index=False, name=None)],
        index=pairs.index, dtype=float,
    )
    result["tare_error_g"] = errors
    assessable = fill & errors.notna()
    result["dangerous_fill"] = pd.Series(pd.NA, index=rows.index, dtype="boolean")
    result.loc[push, "dangerous_fill"] = False
    result.loc[assessable, "dangerous_fill"] = errors[assessable] >= 500
    dangerous = int(result["dangerous_fill"].sum())

    # A run with only PUSH actions can have zero dangerous fills. A run with FILLs
    # but no assessable FILL cannot establish even one outcome for those actions.
    danger_observed = assessable.any() or (push.any() and not fill.any())
    match_counts = method.value_counts()
    match_evidence = ", ".join(
        f"{label} {match_counts.get(key, 0)}"
        for key, label in (("sequence", "Sequence"), ("bottle_id", "bottle ID"), ("timestamp", "timestamp"))
    )
    summary = [
        ("Observed dangerous fills (%)", dangerous / presented if danger_observed else "N/A",
         "Observed dangerous FILLs / all presented bottles. Provisional lower bound when actions or FILL tares are missing."),
        ("PUSH F3", 10 * tp / f3_denominator if f3_denominator else "N/A",
         "10 TP / (10 TP + 9 FN + FP) on matched station and operator actions. Operator NOK is positive."),
        ("Tare RMSE (g)", _rmse(truncated_errors_g),
         "Both AI and lecturer tares truncated to 0.1 kg before computing each difference in grams, including PUSH."),
        ("Full-precision tare RMSE (g)", _rmse(errors),
         "Same bottle pairs using the original AI and lecturer tares in kilograms, with errors measured in grams."),
        ("Presented bottles", presented, "Matched and unmatched reference bottles in this evaluation."),
        ("Matched bottles", int(matched.sum()), "Scores assume these prediction-to-reference matches are correct."),
        ("Match evidence", match_evidence, "Ordinal bottle IDs link by order only. Scores remain provisional until identity is verified."),
        ("Unmatched references", int(unmatched.sum()), "Presented bottles without a linked prediction."),
        ("Extra predictions", int(method.isin(("unmatched_prediction",)).sum()), "Predictions without a reference, excluded from scoring."),
        ("Unknown station actions", int((eligible & ~(push | fill)).sum()), "Eligible passages without PUSH or FILL."),
        ("Unscored PUSH references", presented - tp - fp - fn - tn, "Presented bottles without an eligible passage and a known pair of station and operator actions."),
        ("Station FILLs", int(fill.sum()), "All matched FILLs, including those with unknown tare error."),
        ("Assessable FILLs", int(assessable.sum()), "Matched FILLs with numeric AI and lecturer tares."),
        ("FILLs with unknown tare error", int((fill & ~assessable).sum()), "Matched FILLs missing a numeric AI or lecturer tare."),
        ("Dangerous fills", dangerous, "Matched FILLs with AI tare at least 500 g above lecturer tare."),
        ("FILLs exactly +500 g", int((fill & errors.eq(500)).sum()), "This evaluation counts exactly +500 g as dangerous. A strict >500 g rule excludes these FILLs."),
        ("PUSH TP", tp, "Station PUSH, operator NOK."),
        ("PUSH FP", fp, "Station PUSH, operator OK."),
        ("PUSH FN", fn, "Station FILL, operator NOK."),
        ("PUSH TN", tn, "Station FILL, operator OK."),
        ("Paired tares", int(errors.count()), "Matched bottles with numeric AI and lecturer tares."),
        ("AI tare readings", int(predicted.count()), "Matched bottles with a numeric AI tare."),
    ]
    for column in TARE_KG_COLUMNS:
        if column in result:
            result[column] = result[column].map(_workbook_tare_kg, na_action="ignore")
    return result, pd.DataFrame(summary, columns=["Metric", "Value", "Basis"])
