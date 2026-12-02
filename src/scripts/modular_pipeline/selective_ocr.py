"""Read the same bottle at several positions and retry only its unresolved markings."""

import hashlib
from pathlib import Path

if __package__:
    from .pipeline_config import VIDEO_CAMERAS
else:
    from pipeline_config import VIDEO_CAMERAS


# The voting rules were validated with these exact public model revisions.
RETRY_MODELS = {
    "peer.onnx": "c3461add59bb4323ecba96a492ab75e06dda42467c9e3d0c18db5d1d21924be8",
    "text-lines.onnx": "f42c0fbd294d95eac1a550e131b277dac97462c8025fa4b6c3cec1b7894bd3d5",
}


class SelectiveBottleOCR:
    def __init__(self, field_reader, broad_reader, read_angles):
        self.field_reader = field_reader
        self.broad_reader = broad_reader
        self.read_angles = read_angles

    @classmethod
    def from_directory(cls, directory):
        # Keep ONNX Runtime optional for pipelines using only the visual classifier.
        if __package__:
            from .angle_ocr import read_angles
            from .broad_ocr import BroadOCR
            from .cautious_ocr import CautiousBottleOCR, PeerRecognizer
            from .fast_ocr_models import FastOCRModels, _session
        else:
            from angle_ocr import read_angles
            from broad_ocr import BroadOCR
            from cautious_ocr import CautiousBottleOCR, PeerRecognizer
            from fast_ocr_models import FastOCRModels, _session

        folder = Path(directory)
        for name, expected in RETRY_MODELS.items():
            path = folder / name
            if not path.is_file():
                raise FileNotFoundError(f"Missing selective OCR asset {path}. See the pipeline README.")
            with path.open("rb") as stream:
                if hashlib.file_digest(stream, "sha256").hexdigest() != expected:
                    raise ValueError(f"Unexpected weights at {path}. Expected SHA-256 {expected}.")
        models = FastOCRModels(folder)
        primary = CautiousBottleOCR(models, PeerRecognizer(folder / "peer.onnx"))
        broad = BroadOCR(_session(folder / "text-lines.onnx", False), models.recognize)
        models.warmup()
        return cls(primary, broad, read_angles)

    def read_passage(self, crops, boxes, passage):
        examined = {"early": {}, "late": {}}
        samples = {pos: passage.at(pos, examined=frames) for pos, frames in examined.items()}
        result, readings = self.field_reader.read_fields(crops, boxes, samples)

        positions = {"middle": (crops, boxes), **samples}
        locations = {pos: locations for pos, (_, locations) in positions.items()}
        offsets = dict(zip(VIDEO_CAMERAS, passage.offsets, strict=True))
        last = max(box["frame"] - offsets[cam] for cam, box in boxes.items())
        for camera, frames in examined["late"].items():
            last = max(last, max(frames) - offsets[camera])

        fields = result["ocr_fields"]
        unresolved = {field for field, read in fields.items()
                      if read["value"] is None and read["status"] != "conflict"}
        plausible = {r["field"] for r in readings
                     if r["value"] is not None and r["ocr_confidence"] >= .70 and r["field_confidence"] >= .03}
        routes = {}
        if broad_fields := unresolved - plausible:
            images = {pos: images for pos, (images, _) in positions.items()}
            values = self.broad_reader.read(images, locations, broad_fields, result, readings)
            routes.update((field, "broad") for field in broad_fields)
            self._accept(fields, broad_fields, values, "broad")
        if angle_fields := unresolved & plausible:
            values, last = self.read_angles(self.field_reader.models, angle_fields, readings,
                                            locations, passage, last)
            routes.update((field, "angle") for field in angle_fields)
            self._accept(fields, angle_fields, values, "angle")
        result.update(ocr_candidate_frames=examined, ocr_last_frame=last, ocr_fallback=routes)
        return result

    @staticmethod
    def _accept(fields, requested, values, source):
        for field in requested:
            value = values.get(field)
            if value is not None:
                fields[field] = dict(status="accepted", value=value, source=source)
