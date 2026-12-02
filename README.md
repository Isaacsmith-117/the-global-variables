# GASS bottle inspection

**The Global Variables** · Isaac Smith, Sebastian Albu, Cosmin Brinda, Emilija Rimselite and Wood de Bock

GASS inspects PrimaGaz cylinders from three conveyor cameras. YOLO and ByteTrack match views of the same bottle. DINOv2 compares the bottle with visually acceptable examples. A field detector and PP-OCRv6 read the empty weight (tare) and approval year. The station recommends **FILL** when the visual check passes, the tare is readable and the approval is current. Otherwise it recommends **PUSH** for manual review.

## Reproduce the workshop benchmark

From the repository root, create a Python 3.13 environment. The commands below use Bash or Zsh.

```sh
python3.13 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt -r requirements-ocr-fast.txt
```

**Inputs and models.** Obtain the team's authorized `13_44` videos, reference workbook and saved tracks. Put them at the paths below. The [bottle detector](src/models/cosminCloud101Epochs.pt) ships in Git. Place the pinned DINOv2 source and encoder, fitted OK-bottle reference, and fast OCR bundle under `data/models/`. The pipeline guide covers [DINO setup](src/scripts/modular_pipeline/README.md#dino-visual-classifier) and [OCR model preparation](src/scripts/modular_pipeline/README.md#fast-ocr). Keep plant footage, workbooks and derived bottle data local.

```sh
video=data/primagaz_vids/13_44
out=src/runs/ws8-13_44
python -m src.scripts.modular_pipeline.orchestrator \
  --videos "$video/13_44_back_left_cropped.mp4" "$video/13_44_back_right_cropped.mp4" "$video/13_44_front_cropped.mp4" \
  --weights src/models/cosminCloud101Epochs.pt --camera-offsets 0 -12 -29 \
  --tracks-dir data/derived/video-crops-v2-20261110/recordings/13_44/tracks \
  --dino-source data/models/dinov2 --dino-weights data/models/dinov2_vits14_pretrain.pth \
  --dino-reference data/models/dino-reference.npz --fast-ocr data/models/fast-ocr \
  --inspection-year 2025 --device cpu --no-display --output "$out"

python -m src.scripts.modular_pipeline.gt_evaluate \
  --bottles "$out/bottles.csv" --ground-truth "$video/13_44_ground_truth_ai_app.xlsx" --output "$out/results.xlsx"
```

For the improved reader, prepare the [two additional OCR models](src/scripts/modular_pipeline/README.md#selective-ocr) and replace `--fast-ocr` with `--selective-ocr` in the same command. On the 153 matched rehearsal passages, it read 115/129 known tares and 100/122 known approval years correctly. The submitted setup read 103/129 and 86/122.

The run writes an annotated video, per-bottle CSV, detailed JSON and scored workbook in `$out`. The offsets and inspection year belong to this recording. To generate fresh tracks, omit `--tracks-dir` and use a new output directory.

## Expected results on the rehearsal

Of 156 bottles presented, 153 had a complete camera match. The station recommended **83 FILL** and **70 PUSH**.

| Workshop metric | Result | Reference |
|---|---:|---|
| Observed dangerous fills | 0 of 156 presented | 82 of 83 FILLs had a definite lecturer tare for the +500 g check |
| PUSH F3 | 0.376 | 5 of 7 operator rejections caught, 65 extra PUSHes |
| Tare RMSE | 9.81 g | 104 pairs against lecturer tare, truncated to 0.1 kg on both sides. Full precision gives 16.17 g |

Missing tare or approval-year readings alone caused 54 of the 65 extra PUSHes. These are development results on `13_44`. Recording `13_32` is reserved for the final test.

## Development

[Pipeline and scoring](src/scripts/modular_pipeline/README.md) · [Training and evaluation scripts](src/scripts/) · [Detector weights](src/models/) · [Team workflow](AGENTS.md)

Run `python -m unittest discover -s tests -v`. Develop on an issue branch and merge through a teammate-reviewed pull request.
