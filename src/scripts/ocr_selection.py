"""Parse and rank OCR evidence; replay saved results without loading either model."""

import argparse
import json
from pathlib import Path

if __package__:
    from .modular_pipeline.ocr_values import LIMITS, parse_candidates, parse_value, select_fields, unit_score
else:
    from modular_pipeline.ocr_values import LIMITS, parse_candidates, parse_value, select_fields, unit_score

CONFIG_PATH = Path(__file__).with_suffix(".json")


def load_selection(path=None):
    config = json.loads(Path(path or CONFIG_PATH).read_text(encoding="utf-8"))
    if not isinstance(config, dict) or set(config) != {"alpha", "fields"} or not unit_score(config["alpha"]):
        raise ValueError("Selection config needs alpha in [0, 1] and fields.")
    if not isinstance(config["fields"], dict) or not config["fields"]:
        raise ValueError("Selection config needs at least one field.")
    for name, limits in config["fields"].items():
        if (not name.endswith(("_kg", "_date")) or not isinstance(limits, dict)
                or set(limits) != LIMITS
                or any(value is not None and not unit_score(value) for value in limits.values())):
            raise ValueError(f"Invalid selection limits for {name}.")
    return config


def reselect(document, config):
    """Update selection in standalone or three-camera JSON, leaving raw evidence intact."""
    if document.get("ocr_reader") == "ppocr_v6_small":
        raise ValueError("Fast OCR uses its own camera voting. Replay it on the original bottle crops.")
    def update_view(view):
        view["fields"] = select_fields({"image": view}, config) if view["proposals"] else {}

    if "images" in document:
        for result in document["images"]:
            update_view(result)
        if document.get("same_bottle"):
            document["fields"] = select_fields({r["image_path"]: r for r in document["images"]}, config)
    elif "predictions" in document:
        for result in document["predictions"]:
            if "ocr" in result:
                for view in result["ocr"].values():
                    update_view(view)
                result["ocr_fields"] = select_fields(result["ocr"], config, result["crops"])
    else:
        raise ValueError("Expected standalone images or three-camera predictions.")
    document["ocr_selection"] = config
    return document


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path, help="Saved JSON containing candidates from this reader.")
    parser.add_argument("--config", type=Path, help="Selection config; defaults to ocr_selection.json.")
    parser.add_argument("--output", type=Path, required=True, help="New JSON file; the input is preserved.")
    args = parser.parse_args(argv)
    if args.output.exists():
        raise SystemExit("Output already exists; choose a new --output file.")
    try:
        document = reselect(json.loads(args.input.read_text(encoding="utf-8")), load_selection(args.config))
    except (KeyError, OSError, TypeError, ValueError) as error:
        raise SystemExit(f"Invalid candidate cache or selection config: {error}") from error
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x", encoding="utf-8") as output:
        json.dump(document, output, indent=2, ensure_ascii=False, allow_nan=False)
        output.write("\n")
    print(f"Saved {args.output}")


if __name__ == "__main__":
    main()
