import unittest
from benchmark.supervisor import comparison, clip_checks
from benchmark.gestures import arm_cues
from benchmark.video_scan import detect, COCO
import numpy as np


def trial():
    return {
        "examples": [
            dict(sequence=s, truth=c, prediction=c, small=c)
            for s in range(11, 21)
            for c in range(6)
        ]
    }


class SupervisorTest(unittest.TestCase):
    def test_paired(self):
        baseline, candidate = trial(), trial()
        baseline["examples"][0]["prediction"] = 2
        candidate["examples"][13]["prediction"] = 0
        candidate["examples"].reverse()
        out = comparison(dict(baseline=baseline, candidate=candidate))
        self.assertEqual(out["decision"], "hold")
        self.assertIn("clean handshake precision decreased", out["reasons"])
        clean = out["results"]["clean"]
        self.assertEqual(clean["accuracy_change"], 0)
        self.assertEqual([e["outcome"] for e in clean["changes"]], ["gain", "loss"])
        self.assertEqual(clean["candidate"]["classes"]["handshake"]["fp"], 1)
        self.assertLess(clean["recording_bootstrap_95"][0], 0)

    def test_validates_split_and_complete_pairs(self):
        for field, value in [("truth", 2), ("sequence", 5), ("small", -1)]:
            bad = trial()
            bad["examples"][0][field] = value
            with self.assertRaises(ValueError):
                comparison(dict(baseline=trial(), candidate=bad))

    def test_campus_conflict_not_a_hit(self):
        row = dict(t=17.2, x=0.59, y=0.45, answer="passing", review_contact=True)

        def check(**kw):
            return clip_checks({"candidates": [dict(row, **kw)]})

        self.assertTrue(check()["second"]["review"])
        self.assertFalse(check()["second"]["supported"])
        self.assertFalse(check(x=0.81)["second"]["window"])
        self.assertFalse(check(t=16.5)["second"]["window"])
        self.assertTrue(check(answer="handshake", checks=["A", "B", "A"])["second"]["supported"])
        self.assertEqual(check(t=13, answer="handshake", checks=["A"] * 3)["extra_alerts"], [13])

    def test_arm_cycles_and_drift(self):
        def series(dx, weak=False):
            data = []
            for i in range(16):
                x = 100 + i * dx
                width = 22 if i in [4, 5, 9, 10] else 8
                p = [[x, 50, 0.7] for _ in range(17)]
                p[9][0] -= width
                p[10][0] += width
                b = dict(
                    trackId=1, x=(x - 15) / 400, x2=(x + 15) / 400, y=0.1, y2=0.6, pose=p, weak=weak
                )
                data.append(dict(t=i / 10, boxes=[b]))
            return arm_cues(data, 400, 200)

        self.assertTrue(series(0)[0]["salient"])
        self.assertEqual(series(0)[0]["peaks"], [0.4, 0.9])
        self.assertFalse(series(8)[0]["salient"])
        self.assertFalse(series(0, True))

    def test_full_inventory_is_separate(self):
        class Dummy:
            name = "images"

            def get_inputs(self):
                return [self]

            def run(self, *args):
                out = np.zeros((1, 84, 3), np.float32)
                out[0, :4, :] = np.array([[100, 100, 40, 60]] * 3).T
                out[0, 4, 0] = 0.38
                out[0, 6, 1] = 0.9
                out[0, 6, 2] = 0.6
                return [out]

        tags = []
        people = detect(Dummy(), np.zeros((640, 640, 3), np.uint8), tags)
        self.assertEqual(len(COCO), 80)
        self.assertEqual([d[0] for d in tags], ["person", "car"])
        self.assertEqual(len(people), 1)


class RecordedRunTest(unittest.TestCase):
    def test_scorecard_and_camera_gate(self):
        from pathlib import Path
        import json
        from benchmark.supervisor import track_probes, pipeline_gate
        from benchmark.scorecard import render

        root = Path(__file__).parent
        data = json.loads((root / "benchmark/results/paired-scores.json").read_text())
        sample = json.loads(
            (root / "web/sample-motion.js").read_text().split("const sampleMotion=")[1]
        )
        scores = comparison(
            json.loads((root / "benchmark/results/video-mae-trials.json").read_text())
        )
        self.assertEqual(scores["results"], data["results"])
        self.assertEqual(scores["decision"], "hold")
        self.assertEqual(
            data["campus"][1], dict(clip_checks(sample), tracking=track_probes(sample))
        )
        self.assertTrue(data["campus"][1]["tracking"]["crossing_preserved"])
        self.assertTrue(data["campus"][1]["tracking"]["paired_consistent"])
        self.assertTrue(data["campus"][1]["second"]["review"])
        self.assertFalse(data["campus"][1]["second"]["supported"])
        self.assertEqual(data["pipeline_regressions"], pipeline_gate(data))
        self.assertEqual((root / "web/evals.html").read_text().strip(), render(data).strip())
        data["pipeline"]["dense"]["diagnostics"]["frozen"]["alerts"] = 1
        self.assertIn("frozen control triggered", pipeline_gate(data))
