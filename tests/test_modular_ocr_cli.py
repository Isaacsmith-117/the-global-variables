import io
import unittest
from contextlib import redirect_stderr

from src.scripts.modular_pipeline import orchestrator


class ModularOCRCLITests(unittest.TestCase):
    def test_ocr_requires_a_model_directory(self):
        with redirect_stderr(io.StringIO()), self.assertRaises(SystemExit) as error:
            orchestrator.main(["--ocr"])
        self.assertEqual(error.exception.code, 2)

    def test_old_ocr_options_are_rejected(self):
        for arguments in (["--fast-ocr", "models"], ["--ocr-fields", "fields.pt"],
                          ["--ocr-selection-config", "selection.json"]):
            with self.subTest(arguments=arguments):
                with redirect_stderr(io.StringIO()), self.assertRaises(SystemExit) as error:
                    orchestrator.main(arguments)
                self.assertEqual(error.exception.code, 2)
