import unittest
from unittest.mock import Mock

from PIL import Image

from src.scripts.modular_pipeline.ocr.cautious import CautiousBottleOCR, _select_fields
from src.scripts.modular_pipeline.pipeline_config import CAMERA_INSPECTION_ORDER


def reading(value, camera="front", frame=10, *, method="raw", field="tare_kg"):
    return dict(field=field, value=value, camera=camera, frame=frame, method=method,
                field_confidence=.75, ocr_confidence=.95, labeled=False, rank=1)


def fields(tare=None):
    blank = dict(status="missing", value=None, best=None, alternatives=[])
    return {"tare_kg": dict(blank, status="accepted", value=tare) if tare is not None else blank,
            "approval_until_date": blank}


class CautiousOCRTests(unittest.TestCase):
    def test_only_a_second_exposure_can_recover_a_missing_field(self):
        rows = [reading(10.7), reading(10.7, method="trim")]
        self.assertIsNone(_select_fields(fields(), rows)["tare_kg"]["value"])
        rows.append(reading(10.7, frame=20))
        self.assertEqual(_select_fields(fields(), rows)["tare_kg"]["value"], 10.7)

    def test_conflicting_weights_veto_a_single_image_even_when_patches_agree(self):
        rows = [reading(10.7), reading(10.7, method="wide"), reading(11.2, "back_left")]
        result = _select_fields(fields(10.7), rows)["tare_kg"]
        self.assertEqual((result["status"], result["value"]), ("conflict", None))
        rows.append(reading(10.7, frame=20))
        self.assertEqual(_select_fields(fields(10.7), rows)["tare_kg"]["value"], 10.7)

    def test_tied_accepted_views_can_agree_at_a_tenth(self):
        blank = fields()
        alternatives = [dict(value=v, exposures=1, support_views=["front"], observations=[reading(v)])
                        for v in (10.72, 10.71)]
        blank["tare_kg"] = dict(value=None, status="ambiguous", alternatives=alternatives)
        tare = _select_fields(blank, [])["tare_kg"]
        self.assertEqual((tare["status"], tare["value"], tare["best"]["value"]),
                         ("accepted", 10.71, 10.71))

    def test_retries_leave_camera_and_frame_evidence_for_routing(self):
        camera = CAMERA_INSPECTION_ORDER[0]
        models, peer = Mock(), Mock()
        front_box = dict(field="tare_kg", box=[2, 2, 25, 16], field_confidence=.85)
        empty = {c: [] for c in CAMERA_INSPECTION_ORDER}
        models.detect.return_value = {**empty, camera: [front_box]}
        models.recognize.side_effect = lambda images: [("10.7", .98)] * len(images)
        peer.recognize.side_effect = lambda images: [("11.2", .93)] * len(images)
        images = {c: Image.new("RGB", (36, 24)) for c in CAMERA_INSPECTION_ORDER}
        boxes = {c: dict(frame=90, box=[0, 0, 36, 24], track_id=3) for c in images}
        result, rows = CautiousBottleOCR(models, peer).read_fields(images, boxes, {})
        self.assertEqual(result["ocr_fields"]["tare_kg"]["status"], "conflict")
        self.assertEqual(result["ocr"][camera]["proposals"], [front_box])
        self.assertEqual({(r["camera"], r["frame"]) for r in rows}, {(camera, 90)})
        self.assertEqual({r["method"] for r in rows}, {"raw", "trim", "tall", "wide", "peer"})
        self.assertEqual({r["value"] for r in rows}, {10.7, 11.2})
