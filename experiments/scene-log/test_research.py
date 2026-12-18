import json
import sys
import unittest
from pathlib import Path

import numpy as np
from benchmark.walking import annotate, features, infer

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "benchmark/research"))
from camera_eval import fit, match
from camera_adapt import split
from interaction_probe import fit as train_action, margin, predict
from validation import assess
from release_report import render


def tracks(dx):
    return [[i / 5, [[3, 0.1 + i * dx, 0.2, 0.2 + i * dx, 0.5, 0.8]]] for i in range(11)]


class ResearchTest(unittest.TestCase):
    def test_walking_no_gap_interpolation(self):
        frames = tracks(0.02)
        boxes = [r[0][1:5] for t, r in frames]
        self.assertAlmostEqual(features(boxes, 1.5)[0], 1)
        boxes[5] = None
        self.assertIsNone(features(boxes, 1.5))
        boxes[5] = boxes[4]
        boxes[2:4] = [None, None]
        self.assertIsNone(features(boxes, 1.5))
        with self.assertRaises(ValueError):
            infer(frames[:5] + tracks(0.01), 1, {})

    def test_estimates_do_not_overwrite_events(self):
        model = fit(
            np.array([[0.0] * 7, [0.1] * 7, [1.0] * 7, [2.0] * 7]), np.array([0, 0, 1, 1]), 0.1
        )
        original = dict(
            schema="pair-review-v1",
            cadence=0.2,
            tracks=tracks(0),
            candidates=[{"answer": "unknown"}],
        )
        annotated = annotate(original, 1.5, model)
        self.assertNotIn("walking_estimates", original)
        self.assertEqual(annotated["candidates"], original["candidates"])
        self.assertEqual(annotated["walking_estimates"][0]["kind"], "little displacement")
        self.assertFalse(annotated["walking_estimates"][0]["verified"])
        with self.assertRaises(ValueError):
            annotate(dict(original, cadence=0.25), 1, model)
        with self.assertRaises(ValueError):
            annotate(original, 1, dict(model, scale=[0] * 7))

    def test_one_person_one_match(self):
        box = (0, 0, 192, 144)
        hits = match({1: (box, True), 2: (box, False)}, {5: [0, 0, 0.5, 0.5]})
        self.assertEqual(len(hits), 1)
        with self.assertRaises(ValueError):
            split([Path("a1cor.boxes")])
        self.assertEqual(len(split([Path("a1cor.boxes"), Path("a1front.boxes")])), 1)

    def test_ridge_and_abstention(self):
        x = np.eye(9).reshape(9, 1, 9)
        model = train_action(x, np.arange(9), 0.1)
        self.assertTrue(np.all(predict(model, x).argmax(1) == np.arange(9)))
        self.assertAlmostEqual(margin(predict(model, np.full((1, 1, 9), 1 / 9)))[0], 0, places=6)

    def test_recorded_results(self):
        path = ROOT / "benchmark/results/research"
        args = [
            json.loads((path / name).read_text())
            for name in ("probe.json", "ablation.json", "camera.json", "adaptation.json")
        ]
        prior = json.loads((path.parent / "video-mae-trials.json").read_text())["baseline"][
            "examples"
        ]
        data = assess(*args, prior)
        self.assertEqual(data["sets"]["ut"]["candidate"]["correct"], 53)
        self.assertEqual(data["sets"]["tv"]["candidate"]["correct"], 88)
        self.assertTrue(data["holds"])
        self.assertEqual(render(data).strip(), (ROOT / "web/research.html").read_text().strip())
        self.assertIn("Front track coverage at or below 70%", data["holds"])
        self.assertIn("Corridor movement macro F1 at or below 70%", data["holds"])
        for key in ("proposal_sha256", "head_sha256"):
            with self.assertRaises(ValueError):
                assess(dict(args[0], **{key: "wrong"}), *args[1:], prior)
        args[0]["test"][1] = args[0]["test"][0]
        with self.assertRaises(ValueError):
            assess(*args, prior)
