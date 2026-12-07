# Modular three-camera pipeline

This folder contains the modular three-camera GASS pipeline. Run it from the repository as a package. DINO and OCR are both optional; OCR-only and tracking-only runs do not require DINO model files.

## Structure

```mermaid
flowchart TD
    Videos --> Orchestrator
    Orchestrator --> VideoParser[Video parser]
    VideoParser --> OCR
    VideoParser --> Classifier
    OCR --> Decision[Orchestrator: final decision]
    Classifier --> Decision
    Decision --> Action[FILL / PUSH]
```

## Files

The modular pipeline scripts are found in src/scripts/modular_pipeline:
- `video_parser/video_parser.py`: YOLO/ByteTrack tracking, crossing detection, global bottle matching, and video rendering.
- `classifier/classifier.py`: optional DINOv2-based visual classification and three-view voting.
- `ocr/`: selective OCR model inference, field voting, passage crops, and bounded retry strategies.
- `orchestrator.py`: connects the modules, makes the final bottle decision and exports reports.
- `pipeline_config.py`: camera, tracker, crop, rendering and OCR configuration.

The weights and models used are in src/models.

## In a run

With `--seconds` alone, tracking uses a prefix starting at frame zero, and the track cache name includes its duration. A nonzero `--start-seconds` or explicit camera offsets use the full tracks, with the time options selecting the rendered window. Optional pipeline flags:

```text
--dino-reference <reference.npz>
--dino-weights <dinov2-weights.pth>
--dino-source <dinov2-source-folder>
--ocr <model-folder>
--tracks-dir <track-csv-folder>
--retrack
--start-seconds <seconds>
--seconds <seconds>
--camera-offsets <back_left> <back_right> <front>
--inspection-year <year of recording>
--device <auto|cpu|mps|cuda:0>
--no-display
```

Without `--camera-offsets`, the pipeline infers camera delays from the ordered crossing sequences. This requires all cameras to have the same number of crossings and the sequences to match unambiguously; otherwise it exits with an error recommending measured offsets. DINO uses this same inference path and does not require explicit offsets. If inference fails or is wrong, provide `--camera-offsets BACK_LEFT BACK_RIGHT FRONT`: these are source-frame offsets relative to back-left (which must be `0`), in video argument order. With explicit offsets, matching uses the full track files and `--start-seconds` / `--seconds` select the output clip. Each camera crossing belongs to at most one matched bottle. Missing views and ambiguous matches are recorded as incomplete; unresolved observations cannot be counted as distinct physical bottles.

## Selective OCR

OCR is optional and has one mode: pass `--ocr path/to/fast-ocr` to enable the selective reader. The base model bundle contains the field detector and PP-OCRv6 recognizer. Add the pinned `peer.onnx` and `text-lines.onnx` models shown below; startup verifies their SHA-256 hashes. The reader checks early, crossing and late views, rereads alternative field boxes, then uses a wider text-line search for unresolved markings or another tracked camera angle when a plausible reading needs independent support. Conflicting tare values are withheld. Tare values must be 5–25 kg and approval dates must fall in 2000–2040. Without `--ocr`, no OCR inference runs; with DINO enabled, visual OK alone does not authorize FILL.

The reader may inspect up to one additional second of tracked footage for angle confirmation. `predictions.json` records its field evidence, fallback route, inspected frames and last OCR frame. The decision card appears at the top center once that last frame is reached and stays for 1.5 seconds; a newer card replaces it if their display periods overlap. `crossing_in_clip` is false when the crossing or final OCR exposure falls outside the written clip. `inspection_seconds` measures crop retrieval, classification, OCR and the final decision; it is not a timeout. Install the project and OCR dependencies from `requirements.txt` and `requirements-ocr-fast.txt`.

## DINO visual classifier

DINO compares each matched bottle with reference bottles that the lecturer marked visually OK. It reports visual `OK` or `NOK` and the number of rejection votes out of 20. A majority of at least 11 votes flags the bottle for review.

Place the fitted reference bundle, the `dinov2_vits14_pretrain.pth` backbone and a compatible local DINOv2 source directory on the machine. The DINO checks currently work as follows:

- The encoder checkpoint must match the expected SHA-256 and is loaded with `torch.load(..., weights_only=True)`. Strict state-dict loading rejects model architectures with missing or unexpected parameters.
- The reference NPZ is opened with `allow_pickle=False`. The loader checks its format, descriptor, recorded checkpoint hash, camera order, labels, image-hash metadata, feature shapes and normalization. A digest covers the fitted features, bank/calibration indices and thresholds; it detects changes to those arrays, but is not a signature and does not authenticate who created the bundle.
- **The DINOv2 source code is not revision-pinned or hash-verified.** It is imported and executed from the supplied local directory. Strict weight loading checks model compatibility, not source-code trust. A guard also rejects DINOv2 modules already imported from a different directory; it does not verify the source itself. Use a trusted checkout, preferably the tested revision below, and load it in a fresh process if another DINOv2 source was imported earlier.

[Tested source revision](https://github.com/facebookresearch/dinov2/tree/7764ea0f912e53c92e82eb78a2a1631e92725fc8) · [Encoder weights](https://dl.fbaipublicfiles.com/dinov2/dinov2_vits14/dinov2_vits14_pretrain.pth)

The workshop used a reference fitted on 63 visually OK bottles from recording `14_55`. The team bundle has SHA-256 `8cba14702b53215afd6b259db4ed660d4512199ee03ec5aa7e0fa358e756a4db`. If you have that bundle, go straight to the video command. To build one, prepare a CSV with columns `bottle_id,visual_label,front,back_left,back_right`. Use one row per physical bottle, at least 63 distinct development bottles with `visual_label=OK`, and three tight camera crop paths per row. Relative paths are resolved from the CSV directory.

```powershell
python -m src.scripts.helpers.fit_dino_reference --manifest data/reviewed_ok.csv --weights src/models/dinov2_vits14_pretrain.pth --source-dir src/models/dinov2 --output src/models/dino-reference.npz --device cpu
```

For a video run, the pipeline infers offsets when the camera crossing sequences align unambiguously. Add `--camera-offsets 0 $rightOffset $frontOffset` if inference fails or produces incorrect matching. Here `--weights` selects the bottle detector and `--dino-weights` selects the DINO visual encoder. DINO is enabled only when all three DINO resource flags are supplied; omit all three for OCR-only or tracking-only runs.

```powershell
python -m src.scripts.modular_pipeline.orchestrator --weights src/models/detector_weights.pt --videos back_left.mp4 back_right.mp4 front.mp4 --dino-reference src/models/dino-reference.npz --dino-weights src/models/dinov2_vits14_pretrain.pth --dino-source src/models/dinov2 --device cpu --output src/runs/dino --no-display
```

For station decisions, add `--ocr src/models/fast-ocr --inspection-year YYYY` to read the tare and approval year. With OCR disabled, a visual OK alone does not authorize FILL; the station action remains empty.

Per-bottle `inspection_seconds` starts after matching, just before the runner seeks and decodes the three crop frames. It includes crop extraction, the warmed classifier, optional OCR and the station decision. Model startup, tracking, waiting for cameras, rendering and physical actuation are outside this timer.

## OCR model bundle

The same optional OCR flag works with DINO or without a visual classifier. For DINO station decisions, also pass `--inspection-year YYYY`. Users can prepare the bundle once, then pass its directory to `--ocr`.

```sh
python -m pip install -r requirements.txt
python -m src.scripts.modular_pipeline.orchestrator --videos back_left.mp4 back_right.mp4 front.mp4 --ocr src/models/fast-ocr --output src/runs/ocr --no-display
```

To build the folder once, use the team's November 19 YOLOv8n **OCR field detector** (`yolov8n-ocr-20261119-141939/weights/best.pt`) and the original small recognizer. The builder checks both input hashes. The resulting folder can be copied to the machine running the inspection. [Download the pinned PP-OCRv6 recognizer](https://www.modelscope.cn/models/RapidAI/RapidOCR/resolve/v3.10.0/onnx/PP-OCRv6/rec/PP-OCRv6_rec_small.onnx)

```sh
python -m src.scripts.helpers.prepare_fast_ocr_models --field-weights path/to/ocr-field/weights/best.pt --recognizer path/to/PP-OCRv6_rec_small.onnx --output src/models/fast-ocr
```

Download the two pinned retry models into that bundle:

```powershell
$bundle = "src/models/fast-ocr"
$upstream = "https://www.modelscope.cn/models/RapidAI/RapidOCR/resolve/v3.10.0/onnx"
curl.exe -fL "$upstream/PP-OCRv5/rec/en_PP-OCRv5_rec_mobile.onnx" -o "$bundle/peer.onnx"
curl.exe -fL "$upstream/PP-OCRv6/det/PP-OCRv6_det_tiny.onnx" -o "$bundle/text-lines.onnx"
```

ONNX Runtime selects Core ML on supported Macs and CPU elsewhere. Models warm up before inspection begins. Keep model assets and recorded footage outside Git.

## Final decision

The orchestrator combines evidence with this minimal policy:

- Visual `NOK` or an expired approval year produces final `NOK`.
- Missing or uncertain OCR or visual evidence produces `INCOMPLETE`.
- A visual `OK`, accepted tare and valid approval year produce final `OK`.

The modular reader uses the tare range (5–25 kg) and approval-year range (2000–2040). Out-of-range saved candidates remain in the evidence and cannot qualify. Pass the recording year with `--inspection-year` for DINO station decisions. Without it, the station cannot verify approval and sends the bottle for review. The legacy status display defaults to the current year.

## Outputs

- `output.mp4`: synchronized 2×2 annotated video.
- `predictions.json`: detailed bottle, module, crop and provenance records.
- `bottles.csv`: one summary row per bottle.

The base CSV columns are `bottle_id`, `status`, `visual_status`, `tare_kg`, `tare_status`, `approval_until_year`, `approval_status`, `approval_valid`, `ready_frame`, `error`, `matching_status`, and `crossing_in_clip`. DINO runs also include `station_action`, `inspection_year`, decision messages, votes and per-bottle inspection time. Results retain every pre-inspected observation. If you press Q early, `end_frame` is the exclusive end of the written video and `requested_end_frame` records the planned bound. The clip counts and `crossing_in_clip` use the written frames.

Run the modules from the repository root with package-style commands such as `python -m src.scripts.modular_pipeline.orchestrator`.

The output panel also contains a growing `BOTTLE INSPECTIONS (newest first)` table. It appears when each matched bottle becomes ready and shows final status, visual status, tare and approval year. The newest row has a highlighted background and yellow left marker. `NOT_CHECKED` is displayed as `UNCHECKED` to keep table columns separated. The info panel shows station action totals above the table.

## Ground-truth evaluation

Use `gt_evaluate.py` to copy the ground truth into `results.xlsx` and place the best matching bottle data beside each row:

```powershell
python src/scripts/modular_pipeline/gt_evaluator.py --bottles src/runs/modular_pipeline/bottles.csv --ground-truth ground_truth.xlsx --output src/runs/modular_pipeline/results.xlsx
```

The exporter matches unique sequences across the workbook first, then unique bottle IDs. A timestamp can link the remaining rows when each row has only one compatible counterpart within `--time-tolerance` seconds (default 3). FPS comes from the sibling `predictions.json` or `--fps`. Unmatched predictions appear below the reference rows. Prediction columns have the suffix `_prediction` and green backgrounds. A full row is highlighted red when a matched, in-clip bottle was marked NOK by the operator (pushed) but the station action was FILL.

The lecturer’s `classification` describes visible condition, `year` records approval and `tarra` records the tare read from video. `Primagaz_status` records the operator’s selection. `Pr_Tare_KG` and `Pr_tare_gram` come from the filling carousel.

The workbook opens on **Metrics** and keeps a compact summary: the first three rows are the Workshop 8 scores, followed by station-action counts and ratios for Primagaz pushes, lecturer-classified pushes, correctly identified tares, and correctly identified approval years.

| Metric | Calculation |
| --- | --- |
| Observed dangerous fills | Number of linked `FILL` actions with predicted tare at least 500 g above lecturer `tarra`, divided by every presented reference bottle. Inspect the unknown and unmatched counts alongside this percentage. Exactly +500 g counts as dangerous and is reported separately. |
| PUSH F3 | Compare `station_action` (PUSH/FILL) with `Primagaz_status` (NOK/OK). Score paired, known actions as `10 × TP / (10 × TP + 9 × FN + FP)`, with PUSH as positive. |
| Tare RMSE in grams | Truncate both the AI and lecturer tare to one decimal place in kilograms, then compute the root mean squared difference in grams. For example, 10.68 kg becomes 10.6 kg. This includes bottles the station pushed. Blanks and uncertain values such as `15.6?` are excluded. |
| Bottles predicted FILL | Count of eligible matched, in-clip passages whose `station_action` is FILL. |
| Bottles predicted PUSH | Count of eligible matched, in-clip passages whose `station_action` is PUSH. |
| Bottles predicted INCOMPLETE | Count of eligible matched, in-clip passages whose final predicted `status` is INCOMPLETE. This may overlap with PUSH because the station can PUSH an incomplete inspection for manual review. |
| Primagaz pushes caught | `operator NOK` passages for which the station chose PUSH / all operator NOK passages among eligible matched, in-clip bottles. Displayed as `caught / total`, for example `12 / 18`. |
| Lecturer pushes caught | Ground-truth `classification=NOK` passages for which the station chose PUSH / all `classification=NOK` passages among eligible matched, in-clip bottles. Displayed as `caught / total`. |
| Tares correctly identified | Exact matches between accepted predicted tare and lecturer `tarra`, after truncating each to one decimal place in kilograms. Only eligible matched, in-clip rows with valid values on both sides count toward the total. |
| Approval years correctly identified | Exact matches between accepted predicted `approval_until_year` and lecturer `year`. Only eligible matched, in-clip rows with valid four-digit years on both sides count toward the total. |

The scorer uses synchronized passages inside the recorded clip. A partial camera crossing or a prediction prepared outside the clip contributes no station decision or tare error. A bottle pushed because OCR failed still counts as a PUSH. When the CSV includes `tare_status`, only `accepted` readings contribute a tare value. Older exports without these metadata columns use the evidence available. The safety percentage always uses the full count of presented reference bottles.

The Results sheet stores the lecturer, plant and predicted tare weights in kilograms to one decimal place. A value of 10.68 is stored as 10.6, and uncertain entries such as `10.68?` become `10.6?`. The exporter calculates `tare_error_g`, dangerous fills and the full-precision RMSE from the original readings before truncating the kilogram cells.

**Results** shows how each row was matched, signed tare error in grams (prediction minus lecturer), and whether a dangerous fill was observed. A blank flag means the outcome is unknown or the row is outside the evaluation. A bottle ID assigned by order gives a provisional comparison until the physical passage is verified. Unlinked predictions and reference rows containing only tare notes are excluded from the presented-bottle count. A metric displays `N/A` when the available data cannot define it.
