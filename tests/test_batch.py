import contextlib
import io
import json
from pathlib import Path
import base64
import sys
import tempfile
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import recognize


class FakeVision:
    instances = 0

    def __init__(self):
        type(self).instances += 1
        self.calls = []

    def analyze(self, data, targets, describe):
        if data == b"bad":
            raise ValueError("Could not decode camera frame.")
        return {
            "boxes": [
                {"label": "bottle", "confidence": .9, "box": [0, 0, .5, .5]},
                {"label": "bottle", "confidence": .8, "box": [.5, .5, 1, 1]},
            ],
            "description": "Two bottles" if describe else "",
            "annotated": base64.b64encode(b"annotated").decode(),
        }


class BatchTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.images = self.root / "images"
        self.images.mkdir()
        self.out = self.root / "report.json"
        FakeVision.instances = 0

    def run_cli(self, *args):
        with patch.object(recognize, "CameraVision", FakeVision), \
             patch.object(sys, "argv", ["recognize.py", *map(str, args)]), \
             contextlib.redirect_stdout(io.StringIO()) as out, \
             contextlib.redirect_stderr(io.StringIO()) as err:
            try:
                recognize.main()
                code = 0
            except SystemExit as exc:
                code = 0 if exc.code is None else exc.code
        return code, out.getvalue(), err.getvalue()

    def test_batch_continues_after_bad_image_and_reuses_detector(self):
        (self.images / "b.JPG").write_bytes(b"good")
        (self.images / "a.png").write_bytes(b"bad")
        (self.images / "notes.txt").write_text("ignore")
        (self.images / "nested").mkdir()
        (self.images / "nested" / "c.jpg").write_bytes(b"good")
        code, _, err = self.run_cli("--image-dir", self.images, "--json-output", self.out,
                                    "--targets", "bottle", "--describe")
        self.assertEqual(code, 1, err)
        data = json.loads(self.out.read_text())
        self.assertEqual([i["file"] for i in data["images"]], ["a.png", "b.JPG"])
        self.assertEqual((data["processed"], data["failed"]), (1, 1))
        self.assertEqual(data["object_detections"], {"bottle": 2})
        self.assertEqual(data["images"][1]["description"], "Two bottles")
        self.assertNotIn("annotated", data["images"][1])
        self.assertEqual(FakeVision.instances, 1)

    def test_single_image_preserves_text_and_annotation_output(self):
        image = self.images / "one.jpg"
        image.write_bytes(b"good")
        annotated = self.root / "labeled.jpg"
        code, out, err = self.run_cli("--image", image, "--output", annotated,
                                      "--json-output", self.out)
        self.assertEqual(code, 0, err)
        self.assertEqual(out, "bottle: 90%" + chr(10) + "bottle: 80%" + chr(10))
        self.assertEqual(annotated.read_bytes(), b"annotated")
        self.assertEqual(json.loads(self.out.read_text())["processed"], 1)

    def test_existing_report_is_preserved(self):
        self.out.write_text("previous")
        (self.images / "a.jpg").write_bytes(b"good")
        code, _, _ = self.run_cli("--image-dir", self.images, "--json-output", self.out)
        self.assertEqual(code, 2)
        self.assertEqual(self.out.read_text(), "previous")
        self.assertEqual(FakeVision.instances, 0)

    def test_invalid_modes_and_empty_directory(self):
        for args in [
            ["--image-dir", self.images],
            ["--image-dir", self.images, "--json-output", self.out],
            ["--camera", "0", "--json-output", self.out],
            ["--image", self.images / "a.jpg", "--image-dir", self.images],
        ]:
            with self.subTest(args=args):
                code, _, _ = self.run_cli(*args)
                self.assertEqual(code, 2)
                self.assertFalse(self.out.exists())

    def test_successful_batch(self):
        for name in ("a.jpg", "b.webp"):
            (self.images / name).write_bytes(b"good")
        code, _, err = self.run_cli("--image-dir", self.images, "--json-output", self.out)
        self.assertEqual(code, 0, err)
        data = json.loads(self.out.read_text())
        self.assertEqual(data["processed"], 2)
        self.assertEqual(data["object_detections"], {"bottle": 4})
