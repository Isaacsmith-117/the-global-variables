"""Orchestrate detection, OCR, visual classification and final bottle decisions."""

import argparse
import json
from datetime import date
from functools import partial
from pathlib import Path
from time import perf_counter

import cv2
import pandas as pd
from PIL import Image

from .video_parser.video_parser import VideoParser, match_crossings
from .ocr.passage import PassageFrames, TrackingCapture
from .ocr.ocr import BottleOCR, plausible_value
from .classifier.classifier import DinoBottleClassifier
from .pipeline_config import (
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
                      *, passages=None, include_outside=False, finalize=None):
    """Inspect the same chronological crossing records that supply the overlay IDs."""
    if passages is None:
        passages = match_crossings(events, offsets)
    fps = None
    if ocr is not None:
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
            if ocr is not None:
                passage_frames = PassageFrames(captures, groups, observations, offsets, start, end, fps)
                crops, boxes = passage_frames.at("middle")
            else:
                crops = {}
                boxes = {}
                for (camera_index, track, frame_index), group in zip(observations, groups):
                    camera = VIDEO_CAMERAS[camera_index]
                    capture = captures[camera_index]
                    rows = group[group.frame == frame_index]
                    if len(rows) != 1:
                        break
                    row = rows.iloc[0]
                    seek_ok = capture.set(cv2.CAP_PROP_POS_FRAMES, frame_index)
                    if not seek_ok:
                        break
                    readable, frame = capture.read()
                    if not readable:
                        break
                    height, width = frame.shape[:2]
                    x1, y1 = max(0, int(row.x1)), max(0, int(row.y1))
                    x2, y2 = min(width, int(row.x2)), min(height, int(row.y2))
                    if x2 <= x1 or y2 <= y1:
                        break
                    crops[camera] = Image.fromarray(cv2.cvtColor(frame[y1:y2, x1:x2], cv2.COLOR_BGR2RGB))
                    boxes[camera] = {"frame": frame_index, "track_id": int(track), "box": [x1, y1, x2, y2]}

            if len(crops) == len(VIDEO_CAMERAS):
                if classifier is not None:
                    result.update(classifier.predict(crops, bottle_id))
                else:
                    result["status"] = "NOT_CHECKED"
                result["crops"] = boxes
                if ocr is not None:
                    result.update(ocr.read_passage(crops, boxes, passage_frames))
            else:
                result["error"] = "Could not read three usable crops."
        if finalize is not None:
            result.update(finalize(result))
        if finalize is not None or ocr is not None:
            result["inspection_seconds"] = perf_counter() - started
        predictions[bottle_id] = result
    return predictions


def make_final_decision(prediction, current_year=None, *, ocr_enabled=False, station_mode=False):
    """Combine visual and OCR evidence; optionally apply DINO station policy."""
    inspection_year = current_year
    if not station_mode:
        current_year = current_year or date.today().year
    visual_status = prediction.get("status", "INCOMPLETE")
    fields = prediction.get("ocr_fields", {})

    def accepted(field):
        reading = fields.get(field, {})
        default_status = "missing" if station_mode and ocr_enabled else "not_checked"
        status, value = reading.get("status", default_status), reading.get("value")
        if status == "accepted" and not plausible_value(field, value):
            status = "invalid" if station_mode else "out_of_range"
        return (value if status == "accepted" else None), status

    tare_value, tare_status = accepted("tare_kg")
    approval_value, approval_status = accepted("approval_until_date")
    approval_year = int(str(approval_value)[:4]) if approval_value is not None else None
    validity_year = inspection_year if station_mode else current_year
    approval_valid = approval_year >= validity_year if approval_year is not None and validity_year is not None else None

    result = {
        "visual_status": visual_status,
        "tare_kg": tare_value,
        "approval_until_year": approval_year,
        "approval_valid": approval_valid,
        "tare_status": tare_status,
        "approval_status": approval_status,
    }
    if not station_mode:
        if visual_status == "NOK" or approval_valid is False:
            result["final_status"] = "NOK"
        elif visual_status == "OK" and tare_value is not None and approval_valid is True:
            result["final_status"] = "OK"
        else:
            result["final_status"] = "INCOMPLETE"
        return result

    messages = []
    if visual_status == "NOK":
        messages.append("Visual inspection NOK. Manual review required.")
    elif visual_status != "OK":
        messages.append(prediction.get("error") or "Visual inspection incomplete.")

    if ocr_enabled:
        if tare_value is None:
            messages.append("Tare could not be verified. Manual reading required.")
        if approval_value is None:
            messages.append("Certification date could not be verified. Manual reading required.")
        elif inspection_year is None:
            messages.append("Inspection year unknown. Approval validity could not be verified.")
        elif approval_valid is False:
            messages.append(f"Certification expired. OCR read {approval_year}.")

    complete = visual_status in ("OK", "NOK") and tare_value is not None and approval_valid is not None
    if messages:
        action = "PUSH"
        final_status = "NOK" if visual_status == "NOK" or approval_valid is False else "INCOMPLETE"
    elif complete:
        action, final_status = "FILL", "OK"
        messages.append("Visual and OCR checks passed.")
    else:
        action, final_status = None, "INCOMPLETE"
        messages.append("Visual OK. OCR disabled. Station clearance was not assessed.")
    result.update(final_status=final_status, station_action=action, inspection_complete=complete,
                  inspection_year=inspection_year, decision_messages=messages)
    return result


def inspect_counts(predictions, frame, start):
    completed = [prediction for prediction in predictions.values()
                 if start <= prediction["ready_frame"] <= frame]
    return {
        status: sum(prediction["status"] == status for prediction in completed)
        for status in ("OK", "NOK", "INCOMPLETE")
    }


def inspection_in_clip(prediction, start, end):
    """Require the crossing and final OCR exposure to be inside the written clip."""
    crossing = prediction["ready_frame"]
    return start <= crossing < end and prediction.get("ocr_last_frame", crossing) < end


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
    columns = ["bottle_id", "status", "visual_status", "tare_kg", "tare_status",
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
                        default=PROJECT_ROOT / "src" / "models" / "detector_weights.pt")
    parser.add_argument("--videos", type=Path, nargs=3, default=DEFAULT_VIDEOS,
                        help="Three videos ordered back_left back_right front")
    parser.add_argument("--output", type=Path, default=RUNS_DIR / "modular_pipeline")
    parser.add_argument("--dino-reference", type=Path, help="Local frozen three-camera DINO reference bundle.")
    parser.add_argument("--dino-weights", type=Path, help="Local DINOv2 ViT-S/14 encoder weights.")
    parser.add_argument("--dino-source", type=Path, help="Local pinned DINOv2 source directory.")
    parser.add_argument("--camera-offsets", type=int, nargs=3, metavar=("BACK_LEFT", "BACK_RIGHT", "FRONT"),
                        help="Calibrated crossing offsets in frames relative to back_left (zero).")
    parser.add_argument("--inspection-year", type=int,
                        help="Recording year for approval checks. DINO needs this year to authorize FILL.")
    parser.add_argument("--ocr", type=Path, metavar="MODEL_DIR",
                        help="Use the prepared PP-OCRv6 model directory for tare and approval year.")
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
    if args.camera_offsets is not None and args.camera_offsets[0] != 0:
        parser.error("The first --camera-offsets value must be zero (back_left is the reference).")
    if args.inspection_year is not None and not 1000 <= args.inspection_year <= 9999:
        parser.error("--inspection-year requires a four-digit year.")
    if dino and not args.dino_source.is_dir():
        parser.error(f"DINO source directory missing: {args.dino_source}")
    if dino and (args.start_seconds < 0 or (args.seconds is not None and args.seconds <= 0)):
        parser.error("Start must be nonnegative and clip duration must be positive.")

    if args.ocr and not args.ocr.is_dir():
        parser.error(f"OCR model directory missing: {args.ocr}")
    ocr_enabled = args.ocr is not None

    device = select_device() if args.device == "auto" else args.device

    optional = [path for path in (args.dino_reference, args.dino_weights) if path]
    for path in [args.weights, *args.videos, *optional]:
        if not path.is_file():
            raise SystemExit(f"File missing: {path}")

    args.output.mkdir(parents=True, exist_ok=True)
    if any((args.output / name).exists() for name in ("output.mp4", "predictions.json", "bottles.csv")):
        raise SystemExit("Output already exists; choose a new --output folder.")

    ocr = None
    if args.ocr:
        try:
            ocr = BottleOCR.from_directory(args.ocr)
        except ModuleNotFoundError as error:
            if error.name != "onnxruntime":
                raise
            raise SystemExit("Install requirements.txt in this Python environment.") from error
        except (OSError, ValueError) as error:
            raise SystemExit(str(error)) from error

    parser_stage = VideoParser()
    prefix_seconds = args.seconds if args.start_seconds == 0 and args.camera_offsets is None else None
    prepared = parser_stage.prepare(args.weights, args.videos, args.output, args.tracks_dir, args.retrack,
                                    device, max_seconds=prefix_seconds,
                                    camera_offsets=args.camera_offsets)
    predictor = None
    if dino:
        if device == "cpu":
            torch.set_num_threads(2)
        predictor = DinoBottleClassifier(args.dino_reference, args.dino_weights, args.dino_source, device=device)
        predictor.warmup()

    start = prepared["start"]
    start = max(start, round(args.start_seconds * prepared["fps"]))
    end = prepared["end"]
    if args.seconds is not None:
        end = min(end, start + round(args.seconds * prepared["fps"]))
    if dino and start >= end:
        raise SystemExit("Requested clip has no synchronized frames.")

    predictions = {}
    if predictor is not None or ocr_enabled:
        print("Inspecting matched bottle triplets...", flush=True)
        finalize = partial(make_final_decision, current_year=args.inspection_year,
                           ocr_enabled=ocr_enabled, station_mode=True) if dino else None
        started = perf_counter()
        predictions = inspect_crossings(predictor, prepared["captures"], prepared["tracks"],
                                        prepared["events"], prepared["offsets"], start, end, ocr,
                                        passages=prepared["passages"], finalize=finalize,
                                        include_outside=args.start_seconds == 0 and args.seconds is None)
        inspection_elapsed = perf_counter() - started
        print(f"Prepared {len(predictions)} bottle results.", flush=True)

    if not dino:
        for prediction in predictions.values():
            prediction.update(make_final_decision(prediction, args.inspection_year,
                                                  ocr_enabled=ocr_enabled))

    overlay = predictions
    if ocr is not None:
        overlay = {bottle_id: dict(prediction,
                                   ready_frame=prediction.get("ocr_last_frame", prediction["ready_frame"]))
                   for bottle_id, prediction in predictions.items() if prediction["crossing_in_clip"]}
    output_video, _, final_end = parser_stage.render(args.videos, prepared, overlay, args.output, args)

    for prediction in predictions.values():
        prediction["crossing_in_clip"] = inspection_in_clip(prediction, start, final_end)

    summary = {
        "decision_source": "dino_nearest_mean" if dino else None,
        "videos": [str(path) for path in args.videos], "camera_order": list(VIDEO_CAMERAS),
        "offsets": prepared["offsets"], "start_frame": start, "end_frame": final_end,
        "requested_end_frame": end,
        "fps": prepared["fps"], "status_scope": "visual", "ocr_enabled": ocr_enabled,
        "counts": inspect_counts(predictions, final_end - 1, start) if predictor is not None else None,
        "predictions": list(predictions.values()),
        "mode": "modular three-module pipeline",
    }
    if ocr is not None:
        summary.update(ocr_reader="selective", ocr_model_dir=str(args.ocr),
                       ocr_backend=ocr.field_reader.models.backend,
                       ocr_positions=["early", "middle", "late"])
    if dino:
        summary.update(dino_reference=str(args.dino_reference),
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
