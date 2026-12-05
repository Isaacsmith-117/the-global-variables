"""Link modular-pipeline bottle results to a ground-truth Excel workbook."""

import argparse
from collections import Counter
from decimal import Decimal, InvalidOperation
import json
from math import sqrt
import re
from pathlib import Path

import pandas as pd

try:
    from openpyxl.styles import Alignment, Font, PatternFill
except ImportError as error:
    raise SystemExit("Install openpyxl to export results.xlsx.") from error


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


def _approval_year(value):
    text = str(value).strip()
    match = re.fullmatch(r"(20\d{2})(?:\.0+)?", text)
    if match is None:
        return None
    year = int(match[1])
    return year if 2000 <= year <= 2040 else None


def _workbook_tare_kg(value):
    tare = _decimal_kg(value)
    if tare is not None:
        return _tenths_of_kg(tare) / 10
    if isinstance(value, str):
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
    lecturer_classification = (
        rows.get("classification", missing).astype("string").str.strip().str.upper()
    )
    push = eligible & action.isin(("PUSH",))
    fill = eligible & action.isin(("FILL",))
    final_status = rows.get("status_prediction", missing).astype("string").str.strip().str.upper()
    incomplete = eligible & final_status.eq("INCOMPLETE")
    operator_push = operator.isin(("NOK",))
    operator_fill = operator.isin(("OK",))
    lecturer_push = lecturer_classification.isin(("NOK",))
    tp = int((push & operator_push).sum())
    fp = int((push & operator_fill).sum())
    fn = int((fill & operator_push).sum())
    matched_operator_pushes = int((eligible & operator_push).sum())
    lecturer_pushes_caught = int((push & lecturer_push).sum())
    matched_lecturer_pushes = int((eligible & lecturer_push).sum())
    f3_denominator = 10 * tp + 9 * fn + fp

    tare_read = eligible.copy()
    if "tare_status_prediction" in rows:
        status = rows["tare_status_prediction"].astype("string").str.strip().str.lower()
        tare_read &= status.isin(["accepted"])
    predicted = rows.get("tare_kg_prediction", missing).where(tare_read).map(_tare_kg)
    reference = rows.get("tarra", missing).map(_tare_kg)
    normalized_predicted_tare = predicted.map(
        lambda value: _tenths_of_kg(value) if value is not None else None
    )
    normalized_reference_tare = reference.map(
        lambda value: _tenths_of_kg(value) if value is not None else None
    )
    tare_pairs = pd.DataFrame({
        "prediction": normalized_predicted_tare,
        "reference": normalized_reference_tare,
    }).dropna()
    correct_tares = int(tare_pairs["prediction"].eq(tare_pairs["reference"]).sum())

    approval_read = eligible.copy()
    if "approval_status_prediction" in rows:
        status = rows["approval_status_prediction"].astype("string").str.strip().str.lower()
        approval_read &= status.isin(["accepted"])
    predicted_year = rows.get("approval_until_year_prediction", missing).where(approval_read)
    reference_year = rows.get("year", missing)
    normalized_predicted_year = predicted_year.map(_approval_year)
    normalized_reference_year = reference_year.map(_approval_year)
    year_pairs = pd.DataFrame({
        "prediction": normalized_predicted_year,
        "reference": normalized_reference_year,
    }).dropna()
    correct_years = int(year_pairs["prediction"].eq(year_pairs["reference"]).sum())

    pairs = pd.DataFrame({"ai": predicted, "lecturer": reference}).dropna()
    # Use decimal kilograms for the safety threshold and the full-precision baseline.
    errors = ((pairs["ai"] - pairs["lecturer"]) * 1000).astype(float).reindex(rows.index)
    # An integer count of tenths discards all digits beyond the first decimal place.
    truncated_errors_g = pd.Series(
        [(_tenths_of_kg(ai) - _tenths_of_kg(ref)) * 100
         for ai, ref in pairs.itertuples(index=False, name=None)],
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
    summary = [
        ("Observed dangerous fills (%)", dangerous / presented if danger_observed else "N/A",
         "Observed dangerous FILLs / all presented bottles. Provisional lower bound when actions or FILL tares are missing."),
        ("PUSH F3", 10 * tp / f3_denominator if f3_denominator else "N/A",
         "10 TP / (10 TP + 9 FN + FP) on matched station and operator actions. Operator NOK is positive."),
        ("Tare RMSE (g)", _rmse(truncated_errors_g),
         "Both AI and lecturer tares truncated to 0.1 kg before computing each difference in grams, including PUSH."),
        ("Bottles predicted FILL", int(fill.sum()),
         "Eligible matched, in-clip bottles with station_action FILL."),
        ("Bottles predicted PUSH", int(push.sum()),
         "Eligible matched, in-clip bottles with station_action PUSH."),
        ("Bottles predicted INCOMPLETE", int(incomplete.sum()),
         "Eligible matched, in-clip bottles whose final predicted status is INCOMPLETE; this may overlap PUSH."),
        ("Primagaz pushes caught", f"{tp} / {matched_operator_pushes}",
         "Station PUSHes / Primagaz NOK decisions among eligible matched, in-clip bottles."),
        ("Lecturer pushes caught", f"{lecturer_pushes_caught} / {matched_lecturer_pushes}",
         "Station PUSHes / lecturer classification NOK decisions among eligible matched, in-clip bottles."),
        ("Tares correctly identified", f"{correct_tares} / {len(tare_pairs)}",
         "Exact matches after truncating accepted prediction and lecturer tare values to 0.1 kg; denominator includes only valid, available pairs."),
        ("Approval years correctly identified", f"{correct_years} / {len(year_pairs)}",
         "Exact matches of accepted, valid four-digit prediction and lecturer years; denominator includes only available pairs."),
    ]
    for column in TARE_KG_COLUMNS:
        if column in result:
            result[column] = result[column].map(_workbook_tare_kg, na_action="ignore")
    return result, pd.DataFrame(summary, columns=["Metric", "Value", "Basis"])


def _clean_key(value):
    if value is None or pd.isna(value):
        return None
    text = str(value).strip()
    if not text:
        return None
    try:
        number = Decimal(text)
    except InvalidOperation:
        return text.casefold() if any(char.isalnum() for char in text) else None
    return number if number.is_finite() else None


def _find_column(frame, names):
    normalized = {re.sub(r"[^a-z0-9]+", "", str(column).lower()): column
                  for column in frame.columns}
    for name in names:
        key = re.sub(r"[^a-z0-9]+", "", name.lower())
        if key in normalized:
            return normalized[key]
    return None


def _read_run_metadata(bottles_path):
    metadata_path = bottles_path.parent / "predictions.json"
    if not metadata_path.is_file():
        return None
    try:
        return json.loads(metadata_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None


def _key_column(frame, names):
    name = _find_column(frame, names)
    if name is None:
        return pd.Series(None, index=frame.index, dtype=object)
    return frame[name].map(_clean_key)


def _prediction_seconds(predictions, origin, fps, start_frame):
    seconds = pd.Series(float("nan"), index=predictions.index)
    for name in ("timestamp_seconds", "time_seconds", "ready_time_seconds", "prediction_time_seconds"):
        column = _find_column(predictions, (name,))
        if column is not None:
            seconds = seconds.fillna(pd.to_numeric(predictions[column], errors="coerce"))
    if pd.notna(origin):
        for name in ("timestamp", "Time"):
            column = _find_column(predictions, (name,))
            if column is not None:
                absolute = pd.to_datetime(predictions[column], errors="coerce", utc=True)
                seconds = seconds.fillna((absolute - origin).dt.total_seconds())
    column = _find_column(predictions, ("ready_frame", "frame", "ready frame"))
    if column is not None and fps is not None and fps > 0:
        frames = pd.to_numeric(predictions[column], errors="coerce")
        seconds = seconds.fillna((frames - start_frame) / fps)
    return seconds


def _unique_keys(values):
    values = values.dropna().drop_duplicates(keep=False)
    return dict(zip(values, values.index))


def _match_passages(references, predictions, time_tolerance):
    """Reserve stronger identifiers throughout the workbook before using weaker evidence."""
    matches = {}
    used = set()

    def sequences_conflict(ref, pred):
        left = references.at[ref, "sequence"]
        right = predictions.at[pred, "sequence"]
        return pd.notna(left) and pd.notna(right) and left != right

    for key in ("sequence", "bottle_id"):
        ref_keys = _unique_keys(references[key].drop(index=list(matches)))
        pred_keys = _unique_keys(predictions[key].drop(index=list(used)))
        for value in ref_keys.keys() & pred_keys.keys():
            ref, pred = ref_keys[value], pred_keys[value]
            if key == "bottle_id" and sequences_conflict(ref, pred):
                continue
            matches[ref] = (pred, key)
            used.add(pred)

    # Clock proximity can resolve independently numbered bottles. It cannot override
    # an identifier that points elsewhere or distinguish competing nearby passages.
    shared_ids = set(references["bottle_id"].dropna()) & set(predictions["bottle_id"].dropna())
    ref_times = references["seconds"].drop(index=list(matches)).dropna()
    pred_times = predictions["seconds"].drop(index=list(used)).dropna()
    candidates = []
    for ref, seconds in ref_times.items():
        nearby = pred_times[(pred_times - seconds).abs() <= time_tolerance]
        ref_id = references.at[ref, "bottle_id"]
        for pred in nearby.index:
            pred_id = predictions.at[pred, "bottle_id"]
            if sequences_conflict(ref, pred):
                continue
            if pd.notna(ref_id) and pd.notna(pred_id) and ref_id != pred_id:
                if ref_id in shared_ids or pred_id in shared_ids:
                    continue
            candidates.append((ref, pred))
    ref_count = Counter(ref for ref, _ in candidates)
    pred_count = Counter(pred for _, pred in candidates)
    for ref, pred in candidates:
        if ref_count[ref] == 1 and pred_count[pred] == 1:
            matches[ref] = (pred, "timestamp")
    return matches


def evaluate(ground_truth_path, bottles_path, output_path, fps=None,
             time_tolerance=3.0, time_offset=0.0):
    ground_truth = pd.read_excel(ground_truth_path)
    predictions = pd.read_csv(bottles_path)
    ref_keys = pd.DataFrame({
        "sequence": _key_column(ground_truth, ("Sequence", "cylinder_sequence")),
        "bottle_id": _key_column(ground_truth, ("id", "bottle_id")),
    })
    time_column = _find_column(ground_truth, ("Time", "timestamp"))
    times = pd.Series(pd.NaT, index=ground_truth.index, dtype="datetime64[ns, UTC]")
    if time_column is not None:
        times = pd.to_datetime(ground_truth[time_column], errors="coerce", utc=True)
    valid_times = times.dropna()
    origin = valid_times.iloc[0] if not valid_times.empty else pd.NaT
    ref_keys["seconds"] = (times - origin).dt.total_seconds() + time_offset

    metadata = _read_run_metadata(Path(bottles_path)) or {}
    pred_keys = pd.DataFrame({
        "sequence": _key_column(predictions, ("Sequence", "bottle_sequence", "cylinder_sequence")),
        "bottle_id": _key_column(predictions, ("bottle_id", "id")),
        "seconds": _prediction_seconds(predictions, origin, fps or metadata.get("fps"),
                                       metadata.get("start_frame") or 0),
    })
    matches = _match_passages(ref_keys, pred_keys, time_tolerance)

    # The lecturer sheet includes unnumbered notes containing only tare values.
    presented = ref_keys.notna().any(axis=1)
    if "Primagaz_status" in ground_truth:
        presented |= ground_truth["Primagaz_status"].astype("string").str.strip().str.upper().isin(["OK", "NOK"])
    methods = ["unmatched_reference" if present else None for present in presented]
    result = ground_truth.copy()
    if not predictions.empty:
        source_rows = {ref: pred for ref, (pred, _) in matches.items()}
        prediction_order = [source_rows.get(ref) for ref in ground_truth.index]
        linked = predictions.reindex(prediction_order).set_axis(ground_truth.index)
        result = pd.concat([ground_truth, linked.add_suffix("_prediction")], axis=1)
        for ref, (_, method) in matches.items():
            methods[ref] = method
        remaining = predictions.drop(index=list(source_rows.values()))
        result = pd.concat([result, remaining.add_suffix("_prediction")], ignore_index=True)
        methods.extend(["unmatched_prediction"] * len(remaining))

    result["match_method"] = methods
    result, metrics = score_ws8(result)
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    with pd.ExcelWriter(output_path, engine="openpyxl") as writer:
        metrics.to_excel(writer, index=False, sheet_name="Metrics")
        summary = writer.sheets["Metrics"]
        summary.freeze_panes = "B2"
        summary.column_dimensions["A"].width = 34
        summary.column_dimensions["B"].width = 22
        summary.column_dimensions["C"].width = 76
        for cell in summary[1]:
            cell.fill = PatternFill(fill_type="solid", fgColor="224455")
            cell.font = Font(bold=True, color="FFFFFF")
        for name, value, basis in list(summary.rows)[1:]:
            for cell in (name, value, basis):
                cell.alignment = Alignment(vertical="center", wrap_text=True)
            summary.row_dimensions[name.row].height = 32
            if "RMSE" in name.value and name.value.endswith("(g)"):
                value.number_format = "0.00"
            elif name.value == "Observed dangerous fills (%)":
                value.number_format = "0.00%"
            elif name.value == "PUSH F3":
                value.number_format = "0.000"
            if value.number_format != "General":
                value.font = Font(bold=True, color="184A58")
        result.to_excel(writer, index=False, sheet_name="Results")
        worksheet = writer.sheets["Results"]

        operator = result.get("Primagaz_status", pd.Series(None, index=result.index, dtype=object))
        action = result.get("station_action_prediction", pd.Series(None, index=result.index, dtype=object))
        eligible = result["match_method"].isin(("sequence", "bottle_id", "timestamp"))
        if "matching_status_prediction" in result:
            eligible &= (result["matching_status_prediction"].astype("string").str.strip().str.lower()
                         .eq("matched"))
        if "crossing_in_clip_prediction" in result:
            in_clip = result["crossing_in_clip_prediction"].astype("string").str.strip().str.lower()
            eligible &= in_clip.isin(("true", "1", "1.0"))
        disagreement = (
            eligible
            & operator.astype("string").str.strip().str.upper().eq("NOK")
            & action.astype("string").str.strip().str.upper().eq("FILL")
        ).fillna(False)
        prediction_columns = [
            column for column in result.columns
            if str(column).endswith("_prediction")
        ]
        ground_truth_width = len(ground_truth.columns)
        last_row = worksheet.max_row
        if ground_truth_width:
            ground_truth_header = PatternFill(fill_type="solid", fgColor="4472C4")
            ground_truth_stripe = PatternFill(fill_type="solid", fgColor="FFDDEBF7")
            for column_index in range(1, ground_truth_width + 1):
                cell = worksheet.cell(row=1, column=column_index)
                cell.fill = ground_truth_header
                cell.font = Font(color="FFFFFF", bold=True)
            if last_row >= 2:
                for row_number in range(2, last_row + 1, 2):
                    for column_index in range(1, ground_truth_width + 1):
                        worksheet.cell(row=row_number, column=column_index).fill = ground_truth_stripe

        if prediction_columns:
            prediction_start = ground_truth_width + 1
            prediction_header = PatternFill(fill_type="solid", fgColor="548235")
            prediction_stripe = PatternFill(fill_type="solid", fgColor="FFE2F0D9")
            for column_index in range(prediction_start, worksheet.max_column + 1):
                cell = worksheet.cell(row=1, column=column_index)
                cell.fill = prediction_header
                cell.font = Font(color="FFFFFF", bold=True)
            if last_row >= 2:
                for row_number in range(2, last_row + 1, 2):
                    for column_index in range(prediction_start, worksheet.max_column + 1):
                        worksheet.cell(row=row_number, column=column_index).fill = prediction_stripe

        red_fill = PatternFill(fill_type="solid", fgColor="FFFFC7CE")
        for row_number, is_disagreement in enumerate(disagreement.to_numpy(), start=2):
            if is_disagreement:
                for cell in worksheet[row_number]:
                    cell.fill = red_fill

        for column_index, column_name in enumerate(result.columns, start=1):
            if column_name in TARE_KG_COLUMNS:
                letter = worksheet.cell(row=1, column=column_index).column_letter
                for cell in worksheet[letter][1:]:
                    cell.number_format = "0.0"
            if column_name in prediction_columns:
                values = [str(value) for value in result[column_name].dropna().tolist()]
                max_length = max([len(str(column_name)), *[len(value) for value in values]])
                worksheet.column_dimensions[worksheet.cell(row=1, column=column_index).column_letter].width = min(max_length + 2, 45)

        worksheet.freeze_panes = "A2"
        worksheet.auto_filter.ref = worksheet.dimensions

        for column_index, column_name in enumerate(result.columns, start=1):
            if column_name not in prediction_columns:
                letter = worksheet.cell(row=1, column=column_index).column_letter
                values = [str(value) for value in result[column_name].dropna().head(200).tolist()]
                max_length = max([len(str(column_name)), *[len(value) for value in values]])
                worksheet.column_dimensions[letter].width = min(max_length + 2, 45)

    return output_path


def main(argv=None):
    parser = argparse.ArgumentParser(
        description="Link bottle.csv predictions to a ground-truth workbook."
    )
    parser.add_argument("--bottles", "-b", required=True, type=Path,
                        help="Path to bottles.csv")
    parser.add_argument("--ground-truth", "-g", required=True, type=Path,
                        help="Path to the ground-truth XLSX")
    parser.add_argument("--output", "-o", type=Path,
                        default=Path("results.xlsx"), help="Output XLSX")
    parser.add_argument("--fps", type=float,
                        help="FPS for ready_frame timestamp matching; defaults to sibling predictions.json")
    parser.add_argument("--time-tolerance", type=float, default=3.0,
                        help="Maximum seconds between GT and prediction timestamps")
    parser.add_argument("--time-offset", type=float, default=0.0,
                        help="Prediction-time offset in seconds relative to the first ground-truth timestamp")
    args = parser.parse_args(argv)

    if args.time_tolerance < 0:
        parser.error("--time-tolerance must be non-negative")

    if not args.bottles.is_file():
        parser.error(f"Bottle CSV not found: {args.bottles}")
    if not args.ground_truth.is_file():
        parser.error(f"Ground-truth workbook not found: {args.ground_truth}")

    output = evaluate(
        args.ground_truth,
        args.bottles,
        args.output,
        fps=args.fps,
        time_tolerance=args.time_tolerance,
        time_offset=args.time_offset,
    )
    print(f"Results: {output}")
    return output


if __name__ == "__main__":
    main()
