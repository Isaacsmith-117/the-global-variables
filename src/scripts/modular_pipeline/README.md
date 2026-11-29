# Modular three-camera pipeline

This folder contains a separate, self-contained version of the existing three-camera GASS pipeline. It does not import modules from `src/scripts/`; third-party dependencies and model files are the only external requirements.

## Files

- `m1_video_parser.py`: YOLO/ByteTrack tracking, crossing detection, global bottle matching, RGB crop extraction and `output.mp4` rendering.
- `m2_classifier.py`: visual classifier and optional binary classifier checkpoint loading and three-view inference.
- `m3_ocr.py`: EasyOCR, optional field/PARSeq detection and tare/approval field selection.
- `orchestrator.py`: runs the three modules, combines their evidence, makes the final bottle decision and exports reports.
- `pipeline_config.py`: camera, tracker, crop, rendering, OCR, classifier and reason configuration.
- `ocr_selection.json`: default OCR field-selection thresholds.

## Run

Direct script execution:

```powershell
python src/scripts/modular_pipeline/orchestrator.py --weights path/to/detector.pt --videos back_left.mp4 back_right.mp4 front.mp4 --output src/runs/modular_pipeline --no-display
```

Package-style execution:

```powershell
python -m src.scripts.modular_pipeline.orchestrator --weights path/to/detector.pt --videos back_left.mp4 back_right.mp4 front.mp4 --output src/runs/modular_pipeline --no-display
```

With `--seconds` alone, tracking uses a prefix starting at frame zero, and the track cache name includes its duration. A nonzero `--start-seconds` or explicit camera offsets use the full tracks, with the time options selecting the rendered window. Optional module flags match the existing pipeline:

```text
--classifier <checkpoint>
--binary-classifier <checkpoint>
--ocr
--ocr-fields <field-detector.pt>
--ocr-selection-config <config.json>
--fast-ocr <model-folder>
--tracks-dir <track-csv-folder>
--retrack
--start-seconds <seconds>
--seconds <seconds>
--camera-offsets <back_left> <back_right> <front>
--inspection-year <year of recording>
--device <auto|cpu|mps|cuda:0>
--no-display
```

Without `--camera-offsets`, the pipeline infers camera delays from the ordered crossing sequences. This requires all cameras to have the same number of crossings and the sequences to match unambiguously; otherwise it stops and asks for measured offsets. DINO uses this same inference path and does not require explicit offsets. If inference fails or is wrong, provide `--camera-offsets BACK_LEFT BACK_RIGHT FRONT`: these are source-frame offsets relative to back-left (which must be `0`), in video argument order. With explicit offsets, matching uses the full track files and `--start-seconds` / `--seconds` select the output clip. Each camera crossing belongs to at most one matched bottle. Missing views and ambiguous matches are recorded as incomplete; unresolved observations cannot be counted as distinct physical bottles.

## OCR

Enable OCR with `--ocr`. It runs on each of the three matched camera crops. The first reader is EasyOCR (`easyocr==1.7.2`): `Reader(["en"])` detects text regions and recognizes their text across the whole crop. Before reading, the crop is EXIF-corrected, converted to grayscale, contrast-enhanced with OpenCV CLAHE and enlarged 2× when its largest dimension is below 1000 pixels. The output retains text, confidence scores and crop-relative boxes.

Without `--ocr-fields`, OCR only returns these general text readings. It does not know which text means tare or approval date, so it creates no selected tare/date fields; OCR alone cannot supply the field evidence needed for final clearance.

With `--ocr-fields path/to/field-detector.pt`, the pipeline additionally loads a YOLO field detector through Ultralytics. Its trained class labels identify regions such as `tare_kg` and `approval_until_date`. Each detected region is padded and read by EasyOCR and by PARSeq, a pretrained text-recognition model loaded through docTR (`python-doctr==1.1.0`; its weights are downloaded on first use). Whole-crop EasyOCR readings whose centers fall inside a detected field are also considered, helping recover a value when region-level recognition misses it. This option needs the field-detector checkpoint; it is separate from both the bottle detector and visual-classifier models.

The selection code parses only complete, unambiguous numeric spans. It checks tare values against 5–25 kg and approval dates against years 2000–2040, then combines OCR confidence, field-detection confidence, agreement between EasyOCR and PARSeq, and a configured margin between competing values. Scores are ranking heuristics, not probabilities. Selected fields can be `accepted`, `missing`, `out_of_range`, `unconfigured`, `unscored`, `low_confidence` or `ambiguous`; only accepted, plausible values qualify for the final decision. Configure the per-field thresholds with `--ocr-selection-config`; the bundled `ocr_selection.json` has null thresholds, so it must be replaced with configured values for candidates to be accepted.

Install the OCR dependencies from `requirements-ocr.txt`. The field detector additionally requires Ultralytics, provided by the project’s main dependencies.

## DINO visual classifier

DINO compares each matched bottle with reference bottles that the lecturer marked visually OK. It reports visual `OK` or `NOK` and the number of rejection votes out of 20. A majority of at least 11 votes flags the bottle for review.

Place the fitted reference bundle, the `dinov2_vits14_pretrain.pth` backbone and the local DINOv2 source checkout at revision `7764ea0f912e53c92e82eb78a2a1631e92725fc8` on the machine. [Source checkout](https://github.com/facebookresearch/dinov2/tree/7764ea0f912e53c92e82eb78a2a1631e92725fc8) · [Encoder weights](https://dl.fbaipublicfiles.com/dinov2/dinov2_vits14/dinov2_vits14_pretrain.pth)

The workshop used a reference fitted on 63 visually OK bottles from recording `14_55`. The team bundle has SHA-256 `8cba14702b53215afd6b259db4ed660d4512199ee03ec5aa7e0fa358e756a4db`. If you have that bundle, go straight to the video command. To build one, prepare a CSV with columns `bottle_id,visual_label,front,back_left,back_right`. Use one row per physical bottle, at least 63 distinct development bottles with `visual_label=OK`, and three tight camera crop paths per row. Relative paths are resolved from the CSV directory.

```powershell
python -m src.scripts.fit_dino_reference --manifest data/reviewed_ok.csv --weights data/models/dinov2_vits14_pretrain.pth --source-dir data/models/dinov2 --output data/models/dino-reference.npz --device cpu
```

For a video run, the pipeline infers offsets when the camera crossing sequences align unambiguously. Add `--camera-offsets 0 $rightOffset $frontOffset` if inference fails or produces incorrect matching. Here `--weights` selects the bottle detector and `--dino-weights` selects the visual encoder.

```powershell
python -m src.scripts.modular_pipeline.orchestrator --weights data/models/detector.pt --videos back_left.mp4 back_right.mp4 front.mp4 --dino-reference data/models/dino-reference.npz --dino-weights data/models/dinov2_vits14_pretrain.pth --dino-source data/models/dinov2 --device cpu --output src/runs/dino --no-display
```

From a standalone copy of this folder, run `python fit_dino_reference.py` or `python orchestrator.py` with the same flags. Add `--fast-ocr data/models/fast-ocr --inspection-year YYYY` to reproduce the workshop reader, or use `--ocr` with the legacy reader and its field settings. With OCR disabled, a visual OK alone leaves the station action empty.

Per-bottle `inspection_seconds` starts after matching, just before the runner seeks and decodes the three crop frames. It includes crop extraction, the warmed classifier, optional OCR and the station decision. Model startup, tracking, waiting for cameras, rendering and physical actuation are outside this timer.

## Fast OCR

Add `--fast-ocr data/models/fast-ocr` to the video command to read tare and approval year. It works with DINO, the checkpoint classifier, or OCR alone. For DINO station decisions, also pass `--inspection-year YYYY`. The existing `--ocr` flag selects EasyOCR and accepts the existing field and selection options.

Install the runtime and point the flag at your prepared model folder.

```sh
python -m pip install -r requirements.txt -r requirements-ocr-fast.txt
python -m src.scripts.modular_pipeline.orchestrator --videos back_left.mp4 back_right.mp4 front.mp4 --fast-ocr data/models/fast-ocr --output src/runs/fast-ocr --no-display
```

To build the folder once, use the team's November 19 YOLOv8n **OCR field detector** (`yolov8n-ocr-20261119-141939/weights/best.pt`) and the original small recognizer. The builder checks both input hashes. The resulting folder can be copied to the machine running the inspection. [Download the pinned PP-OCRv6 recognizer](https://www.modelscope.cn/models/RapidAI/RapidOCR/resolve/v3.10.0/onnx/PP-OCRv6/rec/PP-OCRv6_rec_small.onnx)

```sh
python -m pip install onnx==1.23.2
python -m src.scripts.modular_pipeline.prepare_fast_ocr_models --field-weights path/to/ocr-field/weights/best.pt --recognizer path/to/PP-OCRv6_rec_small.onnx --output data/models/fast-ocr
```

The reader locates the two stamps in all three views and retries uncertain text with contrast and rotation. It combines camera readings independently for each field. ONNX Runtime selects Core ML on supported Macs and CPU elsewhere. `predictions.json` records the OCR backend, per-camera readings and field selections.

Fast OCR shares a 2.85-second budget with frame retrieval and visual inspection, starting after camera matching. If the time runs out, it reports `timeout` for both fields and the DINO station sends the bottle for manual review. Models warm up before the first inspection. Time spent waiting for cameras, tracking and physical actuation is outside this budget.

## Final decision

The orchestrator combines evidence with this minimal policy:

- Visual `NOK` or an expired approval year produces final `NOK`.
- Missing or uncertain OCR or visual evidence produces `INCOMPLETE`.
- A visual `OK`, accepted tare and valid approval year produce final `OK`.

The [standalone reread comparison](../compare_second_reads.py) evaluates targeted EasyOCR/PARSeq rereads from saved development caches. The workshop benchmark uses fast OCR.

Both readers use the same tare range (5–25 kg) and approval-year range (2000–2040). Out-of-range saved candidates remain in the evidence and cannot qualify. Pass the recording year with `--inspection-year` for DINO station decisions. Without it, the station cannot verify approval and sends the bottle for review. The legacy status display defaults to the current year.

## Outputs

- `output.mp4`: synchronized 2×2 annotated video.
- `predictions.json`: detailed bottle, module, crop and provenance records.
- `bottles.csv`: one summary row per bottle.

The base CSV columns are `bottle_id`, `status`, `visual_status`, `visual_reasons`, `tare_kg`, `tare_status`, `approval_until_year`, `approval_status`, `approval_valid`, `ready_frame`, `error`, `matching_status`, and `crossing_in_clip`. DINO runs also include `station_action`, `inspection_year`, decision messages, votes and per-bottle inspection time. Results retain every pre-inspected observation. If you press Q early, `end_frame` is the exclusive end of the written video and `requested_end_frame` records the planned bound. The clip counts and `crossing_in_clip` use the written frames.

No `__init__.py` or `__main__.py` is required. Direct execution adds this folder temporarily to `sys.path`; package-style execution uses relative imports.

The output panel also contains a growing `BOTTLE INSPECTIONS (newest first)` table. It appears when each matched bottle becomes ready and shows final status, visual status/reasons, tare, approval year and OCR state. The newest row has a highlighted background and yellow left marker. Long visual reasons are shortened with `...`, and `NOT_CHECKED` is displayed as `UNCHECKED` to keep table columns separated.

## Ground-truth evaluation

Use `gt_evaluate.py` to copy the ground truth into `results.xlsx` and place the best matching bottle data beside each row:

```powershell
python src/scripts/modular_pipeline/gt_evaluate.py --bottles src/runs/modular_pipeline/bottles.csv --ground-truth ground_truth.xlsx --output src/runs/modular_pipeline/results.xlsx
```

The exporter matches unique sequences across the workbook first, then unique bottle IDs. A timestamp can link the remaining rows when each row has only one compatible counterpart within `--time-tolerance` seconds (default 3). FPS comes from the sibling `predictions.json` or `--fps`. Unmatched predictions appear below the reference rows. Prediction columns have the suffix `_prediction` and green backgrounds.

The lecturer’s `classification` describes visible condition, `year` records approval and `tarra` records the tare read from video. `Primagaz_status` records the operator’s selection. `Pr_Tare_KG` and `Pr_tare_gram` come from the filling carousel.

The workbook opens on **Metrics**. It reports the three Workshop 8 scores and the counts behind them.

| Metric | Calculation |
| --- | --- |
| Observed dangerous fills | Number of linked `FILL` actions with predicted tare at least 500 g above lecturer `tarra`, divided by every presented reference bottle. Inspect the unknown and unmatched counts alongside this percentage. Exactly +500 g counts as dangerous and is reported separately. |
| PUSH F3 | Compare `station_action` (PUSH/FILL) with `Primagaz_status` (NOK/OK). Score paired, known actions as `10 × TP / (10 × TP + 9 × FN + FP)`, with PUSH as positive. |
| Tare RMSE in grams | Truncate both the AI and lecturer tare to one decimal place in kilograms, then compute the root mean squared difference in grams. For example, 10.68 kg becomes 10.6 kg. This includes bottles the station pushed. Blanks and uncertain values such as `15.6?` are excluded. |

The scorer uses synchronized passages inside the recorded clip. A partial camera crossing or a prediction prepared outside the clip contributes no station decision or tare error. A bottle pushed because OCR failed still counts as a PUSH. When the CSV includes `tare_status`, only `accepted` readings contribute a tare value. Older exports without these metadata columns use the evidence available. The safety percentage always uses the full count of presented reference bottles.

The Results sheet stores the lecturer, plant and predicted tare weights in kilograms to one decimal place. A value of 10.68 is stored as 10.6, and uncertain entries such as `10.68?` become `10.6?`. The exporter calculates `tare_error_g`, dangerous fills and the full-precision RMSE from the original readings before truncating the kilogram cells.

**Results** shows how each row was matched, signed tare error in grams (prediction minus lecturer), and whether a dangerous fill was observed. A blank flag means the outcome is unknown or the row is outside the evaluation. A bottle ID assigned by order gives a provisional comparison until the physical passage is verified. Unlinked predictions and reference rows containing only tare notes are excluded from the presented-bottle count. A metric displays `N/A` when the available data cannot define it.
