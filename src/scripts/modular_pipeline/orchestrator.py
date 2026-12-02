"""Orchestrate detection, OCR, visual classification and final bottle decisions."""

import argparse
import json
import sys
from contextlib import closing, nullcontext
from datetime import date
from functools import partial
from pathlib import Path
from time import perf_counter

import pandas as pd

try:
    from .selective_ocr import SelectiveBottleOCR
    from .passage_crops import PassageFrames, TrackingCapture
    from .m1_video_parser import VideoParser, match_crossings
    from .m3_ocr import BottleOCR, load_selection, plausible_value, select_fields
    from .m2_classifier import BottleClassifier
    from .station_decision import station_decision
    from .timed_ocr import TimedOCR
    from .pipeline_config import (
        DEFAULT_VIDEOS, DEVICE_CHOICES,
        PROJECT_ROOT, RUNS_DIR, VIDEO_CAMERAS,
    )
except ImportError:
    # Direct execution: python src/scripts/modular_pipeline/orchestrator.py
    local_dir = str(Path(__file__).resolve().parent)
    if local_dir not in sys.path:
        sys.path.insert(0, local_dir)
    from selective_ocr import SelectiveBottleOCR
    from passage_crops import PassageFrames, TrackingCapture
    from m1_video_parser import VideoParser, match_crossings
    from m3_ocr import BottleOCR, load_selection, plausible_value, select_fields
    from m2_classifier import BottleClassifier
    from station_decision import station_decision
    from timed_ocr import TimedOCR
    from pipeline_config import (
        DEFAULT_VIDEOS, DEVICE_CHOICES,
        PROJECT_ROOT, RUNS_DIR, VIDEO_CAMERAS,
    )

import torch


def select_device():
    if torch.backends.mps.is_available():
        return "mps"
    if torch.cuda.is_available():
        return "cuda:0"
    return "cpu"


DEFAULT_VIDEOS = [
    PROJECT_ROOT / "data" / "primagaz_vids" / "14_55" / f"14_55_{name}_cropped.mp4"
    for name in VIDEO_CAMERAS
]


def inspect_crossings(classifier, captures, tracks, events, offsets, start, end, ocr=None,
                      *, passages=None, include_outside=False, finalize=None, fast_ocr=None,
                      selective_ocr=None):
    """Inspect the same chronological crossing records that supply the overlay IDs."""
    if passages is None:
        passages = match_crossings(events, offsets)
    fps = None
    if selective_ocr is not None:
        import cv2
        fps = captures[0].get(cv2.CAP_PROP_FPS)
        if fps <= 0:
            raise ValueError("Selective OCR needs the recording frame rate")
        captures = [TrackingCapture(capture) for capture in captures]
    by_track = [dict(tuple(frame_tracks.groupby("track_id"))) for frame_tracks in tracks]
    predictions = {}
    for bottle_id, passage in enumerate(passages, start=1):
        observations = sorted(passage.observations)
        groups = [by_track[camera][track] for camera, track, _ in observations]
        if not (include_outside and passage.status != "matched"):
            if all(int(group.frame.max()) - offsets[camera] < start
                   for group, (camera, _, _) in zip(groups, observations)):
                continue
            if all(int(group.frame.min()) - offsets[camera] >= end
                   for group, (camera, _, _) in zip(groups, observations)):
                continue

        aligned = [frame - offsets[camera] for camera, _, frame in observations]
        result = {"bottle_id": bottle_id, "status": "INCOMPLETE", "reasons": [],
                  "ready_frame": max(aligned)}
        result["matching_status"] = passage.status
        result["crossing_in_clip"] = start <= result["ready_frame"] < end
        result["crossings"] = {VIDEO_CAMERAS[camera]: {"track_id": track, "frame": frame}
                               for camera, track, frame in observations}
        started = perf_counter()
        if passage.status == "missing_camera":
            result["error"] = "A crossing is missing in one or more cameras."
        elif passage.status == "ambiguous":
            result["error"] = "Camera correspondence is ambiguous; this track was kept separately."
        else:
            frames = PassageFrames(captures, groups, observations, offsets, start, end, fps)
            crops, boxes = frames.at("middle")
            if len(crops) == len(VIDEO_CAMERAS):
                if classifier is not None:
                    result.update(classifier.predict(crops, bottle_id))
                else:
                    result["status"] = "NOT_CHECKED"
                result["crops"] = boxes
                if selective_ocr is not None:
                    result.update(selective_ocr.read_passage(crops, boxes, frames))
                elif fast_ocr is not None:
                    result.update(fast_ocr.inspect(crops, boxes, started))
                elif ocr is not None:
                    result["ocr"] = {camera: ocr.read(image) for camera, image in crops.items()}
                    result["ocr_fields"] = select_fields(result["ocr"], ocr.selection, boxes)
            else:
                result["error"] = "Could not read three usable crops."
        if finalize is not None:
            result.update(finalize(result))
        if finalize is not None or fast_ocr is not None or selective_ocr is not None:
            result["inspection_seconds"] = perf_counter() - started
        predictions[bottle_id] = result
    return predictions


def make_final_decision(prediction, current_year=None):
    """Combine a visual decision with accepted, plausible OCR fields."""
    current_year = current_year or date.today().year
    visual_status = prediction.get("status", "INCOMPLETE")
    fields = prediction.get("ocr_fields", {})

    def accepted(field):
        reading = fields.get(field, {})
        status, value = reading.get("status", "not_checked"), reading.get("value")
        if status == "accepted" and not plausible_value(field, value):
            status = "out_of_range"
        return (value if status == "accepted" else None), status

    tare_value, tare_status = accepted("tare_kg")
    approval_value, approval_status = accepted("approval_until_date")
    approval_year = int(str(approval_value)[:4]) if approval_value is not None else None
    approval_valid = approval_year >= current_year if approval_year is not None else None

    if visual_status == "NOK":
        final_status = "NOK"
    elif visual_status == "INCOMPLETE":
        final_status = "INCOMPLETE"
    elif approval_valid is False:
        final_status = "NOK"
    elif tare_status != "accepted" or approval_status != "accepted":
        final_status = "INCOMPLETE"
    elif visual_status == "OK" and tare_value is not None and approval_valid is True:
        final_status = "OK"
    else:
        final_status = "INCOMPLETE"

    return {
        "final_status": final_status,
        "tare_kg": tare_value,
        "approval_until_year": approval_year,
        "approval_valid": approval_valid,
        "tare_status": tare_status,
        "approval_status": approval_status,
    }


def inspection_in_clip(prediction, start, end):
    crossing = prediction["ready_frame"]
    return start <= crossing and prediction.get("ocr_last_frame", crossing) < end


def inspect_counts(predictions, frame, start):
    completed = [prediction for prediction in predictions.values()
                 if inspection_in_clip(prediction, start, frame + 1)]
    return {
        status: sum(prediction["status"] == status for prediction in completed)
        for status in ("OK", "NOK", "INCOMPLETE")
    }


def export_bottle_csv(output, predictions, *, dino=False):
    """Write one flattened row per bottle."""
    rows = []
    station_columns = ["station_action", "inspection_complete", "inspection_year", "decision_source",
                       "dino_nok_votes", "dino_total_votes", "inspection_seconds"]
    for bottle_id in sorted(predictions):
        prediction = predictions[bottle_id]
        final = prediction if "final_status" in prediction else make_final_decision(prediction)
        rows.append({
            "bottle_id": bottle_id,
            "status": final["final_status"],
            "visual_status": prediction.get("status", "INCOMPLETE"),
            "visual_reasons": "; ".join(prediction.get("reasons", [])),
            "tare_kg": final["tare_kg"],
            "tare_status": final["tare_status"],
            "approval_until_year": final["approval_until_year"],
            "approval_status": final["approval_status"],
            "approval_valid": final["approval_valid"],
            "ready_frame": prediction.get("ready_frame"),
            "error": prediction.get("error", ""),
            "matching_status": prediction.get("matching_status"),
            "crossing_in_clip": prediction.get("crossing_in_clip"),
        })
        if dino:
            rows[-1].update({name: prediction.get(name) for name in station_columns})
            rows[-1]["decision_messages"] = json.dumps(prediction["decision_messages"], ensure_ascii=False)
    columns = ["bottle_id", "status", "visual_status", "visual_reasons", "tare_kg", "tare_status",
               "approval_until_year", "approval_status", "approval_valid", "ready_frame", "error",
               "matching_status", "crossing_in_clip"]
    if dino:
        columns.extend([*station_columns, "decision_messages"])
    frame = pd.DataFrame(rows, columns=columns)
    csv_path = Path(output) / "bottles.csv"
    frame.to_csv(csv_path, index=False)
    return csv_path


def main(argv=None):
    parser = argparse.ArgumentParser(description="Full three-camera modular GASS pipeline.")
    parser.add_argument("--weights", type=Path,
                        default=PROJECT_ROOT / "src" / "models" / "cosminCloud101Epochs.pt")
    parser.add_argument("--videos", type=Path, nargs=3, default=DEFAULT_VIDEOS,
                        help="Three videos ordered back_left back_right front")
    parser.add_argument("--output", type=Path, default=RUNS_DIR / "modular_pipeline")
    parser.add_argument("--classifier", type=Path)
    parser.add_argument("--dino-reference", type=Path, help="Local frozen three-camera DINO reference bundle.")
    parser.add_argument("--dino-weights", type=Path, help="Local DINOv2 ViT-S/14 encoder weights.")
    parser.add_argument("--dino-source", type=Path, help="Local pinned DINOv2 source directory.")
    parser.add_argument("--camera-offsets", type=int, nargs=3, metavar=("BACK_LEFT", "BACK_RIGHT", "FRONT"),
                        help="Calibrated crossing offsets in frames relative to back_left (zero).")
    parser.add_argument("--inspection-year", type=int,
                        help="Recording year for approval checks. DINO needs this year to authorize FILL.")
    parser.add_argument("--binary-classifier", type=Path)
    parser.add_argument("--binary-aggregation", choices=("max", "mean"))
    parser.add_argument("--nok-threshold", type=float)
    readers = parser.add_mutually_exclusive_group()
    readers.add_argument("--ocr", action="store_true", help="Use the existing EasyOCR reader.")
    readers.add_argument("--fast-ocr", type=Path, metavar="MODEL_DIR",
                         help="Use the small PP-OCRv6 reader for tare and approval year.")
    readers.add_argument("--selective-ocr", type=Path, metavar="MODEL_DIR",
                         help="Read multiple views and retry unresolved markings with wider OCR or another angle.")
    parser.add_argument("--ocr-fields", type=Path)
    parser.add_argument("--ocr-selection-config", type=Path)
    parser.add_argument("--demo-dirt", action="store_true")
    parser.add_argument("--tracks-dir", type=Path)
    parser.add_argument("--device", choices=DEVICE_CHOICES, default="auto")
    parser.add_argument("--start-seconds", type=float, default=0)
    parser.add_argument("--seconds", type=float)
    parser.add_argument("--retrack", action="store_true")
    parser.add_argument("--no-display", action="store_true")
    args = parser.parse_args(argv)

    dino_paths = (args.dino_reference, args.dino_weights, args.dino_source)
    dino = all(dino_paths)
    if any(dino_paths) and not dino:
        parser.error("Provide --dino-reference, --dino-weights and --dino-source together.")
    if dino and (args.classifier or args.binary_classifier or args.demo_dirt):
        parser.error("Select either the DINO or checkpoint-based visual classifier.")
    if dino and args.camera_offsets is None:
        parser.error("DINO requires --camera-offsets BACK_LEFT BACK_RIGHT FRONT with BACK_LEFT equal to 0.")
    if args.camera_offsets is not None and args.camera_offsets[0] != 0:
        parser.error("The first --camera-offsets value must be zero (back_left is the reference).")
    if args.inspection_year is not None and not 1000 <= args.inspection_year <= 9999:
        parser.error("--inspection-year requires a four-digit year.")
    if dino and not args.dino_source.is_dir():
        parser.error(f"DINO source directory missing: {args.dino_source}")
    if dino and (args.start_seconds < 0 or (args.seconds is not None and args.seconds <= 0)):
        parser.error("Start must be nonnegative and clip duration must be positive.")

    if (args.binary_aggregation is not None or args.nok_threshold is not None) and not args.binary_classifier:
        parser.error("--binary-aggregation and --nok-threshold require --binary-classifier.")
    if args.nok_threshold is not None and not 0 <= args.nok_threshold <= 1:
        parser.error("--nok-threshold must be finite and between 0 and 1.")
    if args.demo_dirt and not args.classifier:
        raise SystemExit("--demo-dirt requires --classifier.")
    if args.binary_classifier and (not args.classifier or args.demo_dirt):
        raise SystemExit("--binary-classifier requires --classifier and cannot use --demo-dirt.")
    if (args.ocr_fields or args.ocr_selection_config) and not args.ocr:
        raise SystemExit("--ocr-fields and --ocr-selection-config require --ocr.")
    model_dir = args.selective_ocr or args.fast_ocr
    if model_dir and not model_dir.is_dir():
        parser.error(f"OCR model directory missing: {model_dir}")
    ocr_enabled = args.ocr or model_dir is not None

    device = select_device() if args.device == "auto" else args.device
    try:
        selection = load_selection(args.ocr_selection_config) if args.ocr else None
    except (OSError, ValueError) as error:
        raise SystemExit(str(error)) from error

    optional = [path for path in (args.classifier, args.binary_classifier, args.ocr_fields,
                                  args.dino_reference, args.dino_weights) if path]
    for path in [args.weights, *args.videos, *optional]:
        if not path.is_file():
            raise SystemExit(f"File missing: {path}")

    args.output.mkdir(parents=True, exist_ok=True)
    if any((args.output / name).exists() for name in ("output.mp4", "predictions.json", "bottles.csv")):
        raise SystemExit("Output already exists; choose a new --output folder.")

    fast_ocr = selective_ocr = None
    if model_dir:
        try:
            if args.selective_ocr:
                selective_ocr = SelectiveBottleOCR.from_directory(model_dir)
            else:
                fast_ocr = TimedOCR.from_directory(args.fast_ocr)
        except ModuleNotFoundError as error:
            if error.name != "onnxruntime":
                raise
            raise SystemExit("Install requirements-ocr-fast.txt in this Python environment.") from error
        except (OSError, ValueError) as error:
            raise SystemExit(str(error)) from error

    parser_stage = VideoParser()
    prefix_seconds = args.seconds if args.start_seconds == 0 and args.camera_offsets is None else None
    prepared = parser_stage.prepare(args.weights, args.videos, args.output, args.tracks_dir, args.retrack,
                                    device, max_seconds=prefix_seconds,
                                    camera_offsets=args.camera_offsets)
    predictor = None
    ocr = None

    if dino:
        if __package__:
            from .dino_classifier import DinoBottleClassifier
        else:
            from dino_classifier import DinoBottleClassifier
        if device == "cpu":
            torch.set_num_threads(2)
        predictor = DinoBottleClassifier(args.dino_reference, args.dino_weights, args.dino_source, device=device)
        predictor.warmup()

    if args.classifier:
        predictor = BottleClassifier(
            args.classifier, device, demo_dirt=args.demo_dirt,
            binary_checkpoint=args.binary_classifier,
            binary_aggregation=args.binary_aggregation or "max",
            nok_threshold=args.nok_threshold,
        )
    if args.ocr:
        try:
            ocr = BottleOCR(device, args.ocr_fields, selection)
        except ModuleNotFoundError as error:
            if error.name not in ("easyocr", "doctr"):
                raise
            raise SystemExit("Install requirements-ocr.txt in this Python environment.") from error

    start = prepared["start"]
    start = max(start, round(args.start_seconds * prepared["fps"]))
    end = prepared["end"]
    if args.seconds is not None:
        end = min(end, start + round(args.seconds * prepared["fps"]))
    if dino and start >= end:
        raise SystemExit("Requested clip has no synchronized frames.")

    args._predictor = predictor
    predictions = {}
    if predictor is not None or ocr_enabled:
        print("Inspecting matched bottle triplets...", flush=True)
        finalize = partial(station_decision, ocr_enabled=ocr_enabled, inspection_year=args.inspection_year) if dino else None
        started = perf_counter()
        with closing(fast_ocr) if fast_ocr is not None else nullcontext():
            predictions = inspect_crossings(predictor, prepared["captures"], prepared["tracks"],
                                            prepared["events"], prepared["offsets"], start, end, ocr,
                                            passages=prepared["passages"], finalize=finalize, fast_ocr=fast_ocr,
                                            selective_ocr=selective_ocr,
                                            include_outside=args.start_seconds == 0 and args.seconds is None)
        inspection_elapsed = perf_counter() - started
        print(f"Prepared {len(predictions)} bottle results.", flush=True)

    if not dino:
        for prediction in predictions.values():
            prediction.update(make_final_decision(prediction, args.inspection_year))

    # The video may display the final OCR decision only after its last exposure arrives.
    overlay = predictions
    if selective_ocr is not None:
        overlay = {i: dict(p, ready_frame=p.get("ocr_last_frame", p["ready_frame"]))
                   for i, p in predictions.items() if p["crossing_in_clip"]}
    output_video, _, final_end = parser_stage.render(args.videos, prepared, overlay,
                                                     args.output, args)

    for prediction in predictions.values():
        prediction["crossing_in_clip"] = inspection_in_clip(prediction, start, final_end)

    summary = {
        "checkpoint": str(args.classifier) if args.classifier else None,
        "binary_checkpoint": str(args.binary_classifier) if args.binary_classifier else None,
        "decision_source": f"binary_{predictor.binary_aggregation}" if args.binary_classifier else "reasons" if args.classifier else None,
        "binary_aggregation": predictor.binary_aggregation if args.binary_classifier else None,
        "binary_threshold": predictor.binary_threshold if args.binary_classifier else None,
        "binary_project_policy": predictor.binary_project_policy if args.binary_classifier else None,
        "binary_policy_unverified": predictor.binary_policy_unverified if args.binary_classifier else None,
        "reason_schema_version": predictor.reason_schema_version if args.classifier else None,
        "legacy_reason_schema": predictor.reason_schema_version == 1 if args.classifier else None,
        "reason_order": list(predictor.reason_order) if args.classifier else None,
        "project_policy": predictor.project_policy if args.classifier else None,
        "videos": [str(path) for path in args.videos], "camera_order": list(VIDEO_CAMERAS),
        "offsets": prepared["offsets"], "start_frame": start, "end_frame": final_end,
        "requested_end_frame": end,
        "fps": prepared["fps"], "status_scope": "visual", "ocr_enabled": ocr_enabled,
        "ocr_fields": str(args.ocr_fields) if args.ocr_fields else None,
        "ocr_selection": selection,
        "counts": inspect_counts(predictions, final_end - 1, start) if predictor is not None else None,
        "predictions": list(predictions.values()),
        "mode": "modular three-module pipeline",
    }
    summary["demo_dirt_requested"] = args.demo_dirt
    if fast_ocr is not None:
        summary.update(ocr_reader="ppocr_v6_small", ocr_model_dir=str(args.fast_ocr),
                       ocr_backend=fast_ocr.reader.models.backend, ocr_budget_seconds=fast_ocr.budget_seconds)
    if selective_ocr is not None:
        summary.update(ocr_reader="selective", ocr_model_dir=str(model_dir),
                       ocr_backend=selective_ocr.field_reader.models.backend,
                       ocr_positions=["early", "middle", "late"])
    if dino:
        summary.update(decision_source="dino_nearest_mean", dino_reference=str(args.dino_reference),
                       dino_weights=str(args.dino_weights), dino_source=str(args.dino_source),
                       inspection_year=args.inspection_year, inspection_elapsed_seconds=inspection_elapsed,
                       station_mode="visual_and_ocr" if ocr_enabled else "visual_only")
    (args.output / "predictions.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")

    csv_path = export_bottle_csv(args.output, predictions, dino=dino)
    if predictor is not None:
        print(f"Clip inspection counts: {summary['counts']}")
    else:
        print(f"Bottles crossed: {len(prepared['events'][0])}")
    print(f"Output video: {output_video}")
    print(f"Bottle CSV: {csv_path}")
    return output_video


if __name__ == "__main__":
    main()
