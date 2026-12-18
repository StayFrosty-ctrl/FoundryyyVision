import sys
from pathlib import Path
import unittest
from unittest.mock import patch
import numpy as np

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "benchmark/research"))
sys.path.insert(0, str(ROOT / "benchmark"))
import scene_report
from scene_train import train, classify, novelty


class SceneModels(unittest.TestCase):
    def test_report_matches_saved_predictions(self):
        scores, holds = scene_report.audit()
        self.assertIn("Temporal classifier missed the 17.3s sample handshake", holds)
        self.assertEqual(scores["Temporal"]["clean"]["ut"]["correct"], 92)
        self.assertEqual(scores["Temporal"]["clean"]["tv"]["correct"], 89)
        self.assertEqual(
            scene_report.render().strip(), (ROOT / "web/scenes.html").read_text().strip()
        )

    def test_reject_unpaired_scores(self):
        load = scene_report.get

        def corrupt(name):
            r = load(name)
            if name == "temporal-results":
                r["predictions"]["small"][0] = 98
            return r

        with patch.object(scene_report, "get", side_effect=corrupt), self.assertRaises(ValueError):
            scene_report.audit()

    def test_train_reproducible(self):
        x = np.eye(9).reshape(9, 1, 9)
        y = np.arange(9)
        m = train(x, y, 1, 0.03, 1)
        self.assertTrue((classify(m, x).argmax(1) == y).all())
        self.assertTrue(np.allclose(novelty(x, x), novelty(x[::-1], x)))

    def test_heldout_actions(self):
        r = scene_report.get("discovery")
        self.assertEqual([e["reviewed"] for e in r["rows"]], [16] * 6)
        self.assertEqual(sum(e["found"] for e in r["rows"]), 26)
        self.assertEqual(sum(e["examples"] for e in r["rows"]), 66)

    def test_workload(self):
        rows = scene_report.get("workload")
        self.assertEqual(sum(b["clips"] for b in rows["batches"]), 146)
        self.assertEqual(rows["followup"]["n"], rows["batches"][-1]["proposals"])
