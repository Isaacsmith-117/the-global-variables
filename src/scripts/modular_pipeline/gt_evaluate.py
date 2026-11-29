"""Link modular-pipeline bottle results to a ground-truth Excel workbook."""

import argparse
from collections import Counter
from decimal import Decimal, InvalidOperation
import json
import re
from pathlib import Path

import pandas as pd

if __package__:
    from .ws8_metrics import TARE_KG_COLUMNS, score_ws8
else:
    from ws8_metrics import TARE_KG_COLUMNS, score_ws8

try:
    from openpyxl.formatting.rule import Rule
    from openpyxl.styles.differential import DifferentialStyle
    from openpyxl.styles import Font, PatternFill
    from openpyxl.utils import get_column_letter
    from openpyxl.styles import Alignment, Font, PatternFill
except ImportError as error:
    raise SystemExit("Install openpyxl to export results.xlsx.") from error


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

        prediction_columns = [
            column for column in result.columns
            if str(column).endswith("_prediction")
        ]
        ground_truth_width = len(ground_truth.columns)
        last_row = worksheet.max_row
        if ground_truth_width:
            ground_truth_header = PatternFill(fill_type="solid", fgColor="4472C4")
            ground_truth_stripe = PatternFill(bgColor="FFDDEBF7")
            for column_index in range(1, ground_truth_width + 1):
                cell = worksheet.cell(row=1, column=column_index)
                cell.fill = ground_truth_header
                cell.font = Font(color="FFFFFF", bold=True)
            if last_row >= 2:
                ground_truth_range = (
                    f"A2:{get_column_letter(ground_truth_width)}{last_row}")
                worksheet.conditional_formatting.add(
                    ground_truth_range,
                    Rule(type="expression", formula=["MOD(ROW(),2)=0"],
                         dxf=DifferentialStyle(fill=ground_truth_stripe)),
                )

        if prediction_columns:
            prediction_start = ground_truth_width + 1
            prediction_header = PatternFill(fill_type="solid", fgColor="548235")
            prediction_stripe = PatternFill(bgColor="FFE2F0D9")
            for column_index in range(prediction_start, worksheet.max_column + 1):
                cell = worksheet.cell(row=1, column=column_index)
                cell.fill = prediction_header
                cell.font = Font(color="FFFFFF", bold=True)
            if last_row >= 2:
                prediction_range = (
                    f"{get_column_letter(prediction_start)}2:"
                    f"{get_column_letter(worksheet.max_column)}{last_row}")
                worksheet.conditional_formatting.add(
                    prediction_range,
                    Rule(type="expression", formula=["MOD(ROW(),2)=0"],
                         dxf=DifferentialStyle(fill=prediction_stripe)),
                )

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
