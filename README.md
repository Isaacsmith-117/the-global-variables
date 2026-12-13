# GASS bottle inspection

**The Global Variables** · Isaac Smith, Sebastian Albu, Cosmin Brinda, Emilija Rimselite and Wood de Bock

GASS inspects PrimaGaz cylinders from three conveyor cameras. YOLO and [ByteTrack](https://github.com/FoundationVision/ByteTrack) match views of the same bottle. DINOv2 compares the bottle with visually acceptable examples. A field detector and PP-OCRv6 read the empty weight (tare) and approval year. The station recommends **FILL** when the visual check passes, the tare is readable and the approval is current. Otherwise it recommends **PUSH** for manual review.

## Dataset citation

We trained the YOLO bottle detector on the public [CylinDeRS object detection dataset](https://universe.roboflow.com/klearchos-stavrothanasopoulos-konstantinos-gkountakos-6jwgj/cylinders-iaq6n) by Klearchos Stavrothanasopoulos and Konstantinos Gkountakos (Roboflow Universe, 2024, [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)).

## Models in the final pipeline

| Role | Model | Repository files |
| --- | --- | --- |
| Bottle detection | [Ultralytics YOLOv8n](https://docs.ultralytics.com/models/yolov8/) fine-tuned on CylinDeRS | [Bottle detector weights](src/models/detector_weights.pt) |
| Visual classification | [Meta DINOv2 ViT-S/14](https://github.com/facebookresearch/dinov2/blob/7764ea0f912e53c92e82eb78a2a1631e92725fc8/MODEL_CARD.md) with the team's fitted reference bank | [Encoder weights](src/models/dinov2_vits14_pretrain.pth), [reference bank](src/models/dino-reference.npz) |
| OCR field detection | [Ultralytics YOLOv8n](https://docs.ultralytics.com/models/yolov8/) fine-tuned to locate tare and approval-year fields | [Field detector](src/models/fast-ocr/fields.onnx) |
| Primary OCR | [PaddleOCR PP-OCRv6 small recognizer](https://www.paddleocr.ai/latest/en/version3.x/module_usage/text_recognition.html) | [Primary reader](src/models/fast-ocr/reader.onnx) |
| OCR cross-check | [PaddleOCR PP-OCRv5 mobile English recognizer](https://www.paddleocr.ai/main/en/version3.x/algorithm/PP-OCRv5/PP-OCRv5_multi_languages.html) | [Peer reader](src/models/fast-ocr/peer.onnx) |
| OCR fallback | [PaddleOCR PP-OCRv6 tiny text detector](https://www.paddleocr.ai/latest/en/version3.x/module_usage/text_detection.html) locates text lines for the primary reader | [Text-line detector](src/models/fast-ocr/text-lines.onnx) |

The PaddleOCR models use ONNX exports from [RapidAI RapidOCR v3.10.0](https://github.com/RapidAI/RapidOCR/releases/tag/v3.10.0). The [OCR bundle](src/models/fast-ocr) also includes fixed-width versions of the primary reader for Core ML.

## Setup

From the repository root, create a Python 3.13 environment. The commands below use Bash or Zsh.

```sh
python3.13 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

## Replay the final `13_32` recording

Obtain the authorized course footage, lecturer workbook and saved tracks from the team. Keep these inputs local.

- Put the team-verified back-left, back-right and front videos and the ground-truth workbook in `data/primagaz_vids/13_32/`. Use the corrected rear-camera names shown in the command.
- Put the three matching tracking CSVs in `data/tracks/13_32/`. Each CSV must have the same base filename as its video.

The detector, DINOv2 and selective OCR files used below are included under `src/models/`. From the repository root, run the inspection and then score the output.

```sh
video=data/primagaz_vids/13_32
tracks=data/tracks/13_32
out=src/runs/final-test-13_32
python -m src.scripts.modular_pipeline.orchestrator \
  --videos "$video/13_32_test_back_left_cropped.mp4" "$video/13_32_test_back_right_cropped.mp4" "$video/13_32_test_front_cropped.mp4" \
  --weights src/models/detector_weights.pt --camera-offsets 0 -36 -53 \
  --tracks-dir "$tracks" --dino-source src/models/dinov2 \
  --dino-weights src/models/dinov2_vits14_pretrain.pth --dino-reference src/models/dino-reference.npz \
  --ocr src/models/fast-ocr --inspection-year 2025 --device cpu --no-display --output "$out"

python -m src.scripts.modular_pipeline.gt_evaluator \
  --bottles "$out/bottles.csv" --ground-truth "$video/13_32_test_ground_truth_ai_applications.xlsx" --output "$out/results.xlsx"
```

The output directory contains `output.mp4`, `bottles.csv`, `predictions.json` and `results.xlsx`. Use a new output directory for each run.

Compare `results.xlsx` with the team's reference workbook before citing benchmark numbers. Different video decoders can change individual reads and station decisions.

For another recording, use its own inspection year and frame offsets. Omit `--tracks-dir` to generate new tracks. If automatic synchronization fails, pass measured offsets in back-left, back-right, front order, with back-left set to `0`.

## Tests and pipeline guide

Run `python -m unittest discover -s tests -v` from the repository root. See the [modular pipeline guide](src/scripts/modular_pipeline/README.md) for model setup, outputs and scoring, and [the team agreements](AGENTS.md) for the review workflow.

## All arguments

`orchestrator.py` accepts the following options. Paths are relative to the repository root in the example command.

| Argument | What it does |
|---|---|
| `-h, --help` | Show the available arguments and exit. |
| `--weights PATH` | YOLO detector weights used to detect and track bottles. Defaults to `src/models/detector_weights.pt`. |
| `--videos BACK_LEFT BACK_RIGHT FRONT` | The three camera videos, in this order. Defaults to the configured sample videos. |
| `--output DIR` | Directory for tracks and generated results. Defaults to `src/runs/modular_pipeline`; use a new directory for each run. |
| `--dino-reference PATH` | Frozen three-camera DINO reference bundle used for visual classification. Must be supplied together with `--dino-weights` and `--dino-source`. |
| `--dino-weights PATH` | Local DINOv2 ViT-S/14 encoder weights. Must be supplied together with `--dino-reference` and `--dino-source`. |
| `--dino-source DIR` | Local DINOv2 source directory. Must be supplied together with `--dino-reference` and `--dino-weights`. |
| `--camera-offsets BACK_LEFT BACK_RIGHT FRONT` | Calibrated camera crossing offsets in frames relative to `back_left`; the first value must be `0`. If omitted, offsets are estimated from ordered crossings when all cameras have matching crossing counts. Supply verified offsets when automatic synchronization fails. |
| `--inspection-year YEAR` | Recording year used for bottle approval checks. DINO needs this value to authorize **FILL**; it must be a four-digit year. |
| `--ocr MODEL_DIR` | Enables selective tare and approval-year reading using the prepared PP-OCRv6 model directory. |
| `--tracks-dir DIR` | Read existing per-video tracking CSVs from this directory instead of the output directory. The CSVs must already exist; this option cannot be combined with `--retrack`. |
| `--device DEVICE` | Compute device: `auto`, `cpu`, `mps`, or `cuda:0`. `auto` selects an available accelerator, or CPU if none is available. Defaults to `auto`. |
| `--start-seconds SECONDS` | Start processing at this many seconds into the synchronized recordings. Defaults to `0`. |
| `--seconds SECONDS` | Limit processing to this many seconds from the selected start. By default, processing continues to the end of the synchronized recordings. |
| `--retrack` | Re-run detection and tracking instead of reusing saved tracking CSVs. |
| `--no-display` | Do not open the live annotated-video preview window. |
