# GASS bottle inspection

**The Global Variables** · Isaac Smith, Sebastian Albu, Cosmin Brinda, Emilija Rimselite and Wood de Bock

GASS inspects PrimaGaz cylinders from three conveyor cameras. YOLO and ByteTrack match views of the same bottle. DINOv2 compares the bottle with visually acceptable examples. A field detector and PP-OCRv6 read the empty weight (tare) and approval year. The station recommends **FILL** when the visual check passes, the tare is readable and the approval is current. Otherwise it recommends **PUSH** for manual review.

## Setup

From the repository root, create a Python 3.13 environment. The commands below use Bash or Zsh.

```sh
python3.13 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

## Run

**For a full inspection on selected videos:** Create a new folder called videos in project root, and put the videos (and the ground truth) in a new folder in there (for the example it will be called example_folder).

Run the following, making sure to introduce your data (video folder name, output folder name, video names and ground truth file name):

```sh
video=videos/example_folder
out=src/runs/example_run
python -m src.scripts.modular_pipeline.orchestrator \
  --videos "$video/your_back_left_video.mp4" "$video/your_back_right_video.mp4" "$video/your_front_video.mp4" \
  --weights src/models/detector_weights.pt \
  --dino-source src/models/dinov2 --dino-weights src/models/dinov2_vits14_pretrain.pth \
  --dino-reference src/models/dino-reference.npz --ocr src/models/fast-ocr \
  --inspection-year 2026 --device cpu --output "$out"

python -m src.scripts.modular_pipeline.gt_evaluator \
  --bottles "$out/bottles.csv" --ground-truth "$video/your_ground_truth.xlsx" --output "$out/results.xlsx"
```

**Notes:**
1. The run writes an annotated video, per-bottle CSV, detailed JSON and scored workbook in `$out`.

2. Change the output folder for every run.

3. If camera crossing counts differ, automatic synchronization stops with an error. Supply verified frame offsets with `--camera-offsets 0 BACK_RIGHT FRONT`; these are frame delays relative to `back_left`, which must be `0`.

DINO uses a local source checkout. The encoder checkpoint is SHA-256 checked, but the source code is not pinned or hash-verified; use a trusted checkout. See the [DINO security and setup details](src/scripts/modular_pipeline/README.md#dino-visual-classifier).

## Modular pipeline information

For more information on how the program (modular_pipeline) works and how it is structured see: [Modular pipeline README](src/scripts/modular_pipeline/README.md).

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
