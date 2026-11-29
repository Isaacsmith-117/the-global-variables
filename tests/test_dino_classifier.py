import csv
import hashlib
from pathlib import Path
import tempfile
import unittest
from unittest.mock import Mock, patch

import numpy as np
from PIL import Image
import torch

from src.scripts.modular_pipeline import dino_classifier as dino
from src.scripts.modular_pipeline import fit_dino_reference as fit


def ok_features():
    n = 63
    rng = np.random.default_rng(42)
    vectors = rng.normal(size=(n, 3, 384)).astype(np.float32)
    groups = [f"sample-{i}" for i in range(n)]
    return {**fit.metadata(dino.FEATURE_FORMAT),
            "group_ids": np.asarray(groups), "visual_labels": np.asarray(["OK"] * n),
            "image_sha256": np.asarray([[hashlib.sha256(f"{g}/{cam}".encode()).hexdigest()
                                         for cam in dino.CAMERAS] for g in groups]),
            "features": vectors / np.linalg.norm(vectors, axis=-1, keepdims=True)}


class TestDinoReference(unittest.TestCase):
    def test_fit_and_reload_camera_matched_reference(self):
        inputs = ok_features()
        q = inputs["features"][0]
        with tempfile.TemporaryDirectory() as temp:
            bundle = Path(temp)/"fitted.npz"
            fit.fit_reference(inputs, bundle)
            ref = dino.DinoReference(bundle)
            with np.load(bundle) as data:
                expected = 0
                for seed in range(20):
                    votes = 0
                    for fold in range(3):
                        bank, cal = (data[key][seed, fold] for key in ("bank_indices", "calibration_indices"))
                        self.assertEqual(len(set(bank)), 28)
                        self.assertEqual(len(set(cal)), 14)
                        self.assertFalse(set(bank) & set(cal))
                        bank_vectors = inputs["features"][bank].astype(np.float64)

                        def score(x):
                            return np.mean([1 - (bank_vectors[:, c] @ x[c]).max() for c in range(3)])

                        threshold = max(score(inputs["features"][i]) for i in cal)
                        self.assertAlmostEqual(threshold, data["thresholds"][seed, fold], places=12)
                        votes += score(q) > threshold
                    expected += votes >= 2
                self.assertEqual(ref.nok_votes(q), expected)

    def test_strict_threshold_and_nested_majority(self):
        q = np.zeros((3, 384), dtype=np.float32)
        q[:, 0] = 1
        ref = dino.DinoReference.__new__(dino.DinoReference)
        ref.features = q[np.newaxis]
        ref.banks = np.zeros((20, 3, 28), dtype=int)
        ref.thresholds = np.zeros((20, 3))
        ref.thresholds[:10, :2] = -.01
        ref.thresholds[10:, 0] = -.01
        model = dino.DinoBottleClassifier.__new__(dino.DinoBottleClassifier)
        model.encoder = Mock()
        model.encoder.encode.return_value = q
        model.reference = ref
        verdict = model.predict({}, "one")  # Only the image encoder is mocked.
        self.assertEqual((verdict["status"], verdict["dino_nok_votes"], verdict["bottle_id"]), ("OK", 10, "one"))
        ref.thresholds[10, 1] = -.01
        self.assertEqual(model.predict({})["status"], "NOK")
        self.assertEqual(model.predict({})["reasons"], [])

    def test_rejects_wrong_schema_bad_labels_and_corrupt_or_leaking_references(self):
        with tempfile.TemporaryDirectory() as temp:
            dest = Path(temp)/"bundle.npz"
            features = ok_features()
            fit.fit_reference(features, dest)
            original = dest.read_bytes()
            for key, indexes, value in [
                ("camera_order", 0, "back_left"), ("visual_labels", 2, "NO"),
                ("group_ids", 1, features["group_ids"][0]),
                ("image_sha256", (1, 2), features["image_sha256"][0, 0]),
                ("features", (3, 1, 2), np.nan),
            ]:
                with self.subTest(field=key):
                    altered = dict(features)
                    altered[key] = features[key].copy()
                    altered[key][indexes] = value
                    with self.assertRaises(ValueError):
                        fit.fit_reference(altered, dest)
                    self.assertEqual(dest.read_bytes(), original)
            with np.load(dest) as data:
                altered = dict(data)
            altered["thresholds"][0, 0] += .01
            np.savez(dest, **altered)
            with self.assertRaisesRegex(ValueError, "thresholds"):
                dino.DinoReference(dest)

    def test_split_selection_invariant_under_input_permutation(self):
        groups = list(ok_features()["group_ids"])
        rev = groups[::-1]
        for orig, reordered in zip(fit.normal_splits(groups), fit.normal_splits(rev)):
            np.testing.assert_array_equal(np.asarray(groups)[orig], np.asarray(rev)[reordered])
        with self.assertRaisesRegex(ValueError, "63"):
            fit.normal_splits(groups[:62])


class TestDinoImages(unittest.TestCase):
    def test_encoder_reuses_preprocessing_and_reads_only_global_class_token(self):
        encoder = dino.DinoEncoder.__new__(dino.DinoEncoder)
        encoder.device = "cpu"
        encoder.model = Mock()
        tokens = torch.zeros(3, 384)
        tokens[0, 0] = 2
        tokens[1, 1] = 3
        tokens[2, 2] = 4
        encoder.model.forward_features.return_value = {"x_norm_clstoken": tokens,
                                                       "x_norm_patchtokens": torch.full((3,256,384), -1)}
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp)/"rear.png"
            Image.new("RGB", (7, 17), "green").save(path)
            front = Image.new("RGB", (15, 8), "red")
            crops = {"back_right": path, "back_left": np.zeros((8, 15, 3), np.uint8), "front": front}
            features = encoder.encode(crops)
            np.testing.assert_array_equal(features[:, :3], np.eye(3))
            batch = encoder.model.forward_features.call_args.args[0]
            torch.testing.assert_close(batch[0], dino.preprocess(front))
            with self.assertRaisesRegex(ValueError, "all three"):
                encoder.encode({"front": front})
            with self.assertRaisesRegex(ValueError, "uint8"):
                encoder.encode({**crops, "back_left": np.ones((3, 3), np.float32)})

    def test_csv_rejects_unreviewed_or_missing_columns_before_model_load(self):
        with tempfile.TemporaryDirectory() as temp, patch.object(dino, "DinoEncoder") as encoder:
            manifest = Path(temp)/"refs.csv"
            manifest.write_text("bottle_id,visual_label,front,back_left,back_right\nb1,NOK,a,b,c\n")
            with self.assertRaisesRegex(ValueError, "OK"):
                fit.read_reviewed_manifest(manifest, None, None, "cpu")
            manifest.write_text("bottle_id,front\nb1,a\n")
            with self.assertRaisesRegex(ValueError, "columns"):
                fit.read_reviewed_manifest(manifest, None, None, "cpu")
            encoder.assert_not_called()

    def test_source_pin_rejects_unverified_code_before_import(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            (root/"hubconf.py").write_text("raise AssertionError('unverified source executed')")
            with self.assertRaisesRegex(ValueError, "source"):
                dino.DinoEncoder(root/"weights.pth", root)
            checksum = hashlib.sha256(b"hubconf.py\0" + hashlib.sha256((root/"hubconf.py").read_bytes()).digest())
            (root/"weights.pth").write_bytes(b"another checkpoint")
            with patch.object(dino, "SOURCE_SHA256", checksum.hexdigest()):
                with self.assertRaisesRegex(ValueError, "weights"):
                    dino.DinoEncoder(root/"weights.pth", root)

    def test_csv_and_cache_fitting_entry_points_produce_same_reference(self):
        inputs = ok_features()
        with tempfile.TemporaryDirectory() as temp:
            directory = Path(temp)
            manifest = directory/"refs.csv"
            by_id = {}
            with manifest.open("w", newline="") as file:
                writer = csv.writer(file)
                writer.writerow(["bottle_id","visual_label",*dino.CAMERAS])
                for i,g in enumerate(inputs["group_ids"]):
                    paths = []
                    for c in range(3):
                        image = Image.new("RGB",(2,3),(i,c,42))
                        name = f"{i}_{c}.png"
                        image.save(directory/name)
                        paths.append(name)
                    writer.writerow([g, "OK", *paths])
                    by_id[i] = inputs["features"][i]
            with patch.object(dino, "DinoEncoder") as constructor:
                constructor.return_value.encode.side_effect = lambda crops: by_id[crops["front"].getpixel((0,0))[0]]
                via_csv = directory/"csv.npz"
                fit.main(["--manifest",str(manifest),"--weights","w","--source-dir","s","--output",str(via_csv)])
            self.assertEqual(constructor.return_value.encode.call_count, 63)
            via_cache = directory/"cache.npz"
            with np.load(via_csv) as source:
                cache = {**dict(source), **fit.metadata(dino.FEATURE_FORMAT)}
            input_file = directory/"features.npz"
            np.savez(input_file, **cache)
            fit.main(["--features",str(input_file),"--output",str(via_cache)])
            with np.load(via_csv) as a, np.load(via_cache) as b:
                for name in a:
                    np.testing.assert_array_equal(a[name],b[name])


if __name__ == "__main__":
    unittest.main()
