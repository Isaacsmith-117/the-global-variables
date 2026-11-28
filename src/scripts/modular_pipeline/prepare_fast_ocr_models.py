"""Build the portable fast OCR bundle once from the two original local models."""

import argparse
import hashlib
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory

import numpy as np
import onnx
from onnx import numpy_helper
import onnxruntime as ort
from ultralytics import YOLO

if __package__:
    from .fast_ocr_models import BATCH, HEIGHT, NATIVE_WIDTHS, SIDE
else:
    from fast_ocr_models import BATCH, HEIGHT, NATIVE_WIDTHS, SIDE

# Original project field detector and RapidAI/RapidOCR v3.10.0 PP-OCRv6_rec_small.onnx.
FIELD_SHA = "8a713525fedaef0a08a8d1953d441690a1475550e5a0d2af66b0c7ac61ebd2d5"
READER_SHA = "6f327246b50388f3c176ae304bd95767ea6dc0c9ae92153ef8cbe210b3c14884"


def _digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _save_keyed(model, path):
    # Separate compiled Core ML caches by graph contents, even after rebuilding.
    attrs = {m.key: m.value for m in model.metadata_props}
    if "names" in attrs:  # Ultralytics records the training machine's local path and export time.
        attrs["description"] = "GASS tare and approval-year field detector"
        attrs.pop("date", None)
    attrs["COREML_CACHE_KEY"] = "GASS" + hashlib.sha256(model.graph.SerializeToString()).hexdigest()[:44]
    onnx.helper.set_model_props(model, attrs)
    onnx.checker.check_model(model)
    onnx.save(model, path)


def _latin_reader(original, output):
    model = onnx.load(original)
    meta = next(item for item in model.metadata_props if item.key == "character")
    chars = ["", *meta.value.split("\n"), " "]
    # Retain all ASCII stamp characters and punctuation used on the cylinders.
    keep = [i for i, ch in enumerate(chars)
            if i in (0, len(chars) - 1) or len(ch) == 1 and (33 <= ord(ch) <= 126 or ch in "°º·−±–，．㎏")]
    for tensor in model.graph.initializer:
        if tensor.dims and tensor.dims[-1] == len(chars):
            smaller = np.ascontiguousarray(numpy_helper.to_array(tensor)[..., keep])
            tensor.CopyFrom(numpy_helper.from_array(smaller, name=tensor.name))
    for value in [*model.graph.output, *model.graph.value_info]:
        for dim in value.type.tensor_type.shape.dim:
            if dim.dim_value == len(chars):
                dim.dim_value = len(keep)
    meta.value = "\n".join(chars[i] for i in keep[1:-1])
    onnx.checker.check_model(model)
    onnx.save(model, output)


def _fixed_width(reader, width, scratch, output):
    graph = onnx.load(reader)
    dims = graph.graph.input[0].type.tensor_type.shape.dim
    for dim, size in zip(dims, (BATCH, 3, HEIGHT, width)):
        dim.dim_value = size
    del graph.graph.value_info[:]
    shape = graph.graph.output[0].type.tensor_type.shape.dim
    shape[0].dim_value = BATCH
    shape[1].ClearField("dim_param")
    raw, folded = scratch / "fixed.onnx", scratch / "folded.onnx"
    onnx.save(onnx.shape_inference.infer_shapes(graph, data_prop=True), raw)
    opt = ort.SessionOptions()
    opt.intra_op_num_threads = 1
    opt.inter_op_num_threads = 1
    opt.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_BASIC
    opt.optimized_model_filepath = str(folded)
    ort.InferenceSession(str(raw), opt, providers=["CPUExecutionProvider"])
    _save_keyed(onnx.shape_inference.infer_shapes(onnx.load(folded), data_prop=True), output)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--field-weights", type=Path, required=True, help="The trained YOLOv8n OCR field detector (.pt)")
    parser.add_argument("--recognizer", type=Path, required=True, help="Original PP-OCRv6_rec_small.onnx")
    parser.add_argument("--output", type=Path, required=True, help="New directory for the six ONNX models")
    args = parser.parse_args()
    for path, expected in [(args.field_weights, FIELD_SHA), (args.recognizer, READER_SHA)]:
        if _digest(path) != expected:
            parser.error(f"Unexpected weights at {path}. Expected SHA-256 {expected}")
    if args.output.exists():
        parser.error(f"Output directory already exists: {args.output}")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=args.output.parent) as tmp:
        scratch = Path(tmp)
        bundle = scratch / "bundle"
        bundle.mkdir()
        checkpoint = shutil.copyfile(args.field_weights, scratch / "fields.pt")
        exported = YOLO(checkpoint).export(format="onnx", imgsz=SIDE, batch=1, dynamic=False,
                                           simplify=False, nms=False, opset=17, device="cpu")
        _save_keyed(onnx.load(exported), bundle / "fields.onnx")
        reader = bundle / "reader.onnx"
        _latin_reader(args.recognizer, reader)
        for width in NATIVE_WIDTHS:
            _fixed_width(reader, width, scratch, bundle / f"reader-{width}.onnx")
        bundle.rename(args.output)


if __name__ == "__main__":
    main()
