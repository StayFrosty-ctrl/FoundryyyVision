import json
import sys
from pathlib import Path
import tempfile
import unittest

import numpy as np

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT/"benchmark/lab"))
sys.path.insert(0, str(ROOT/"benchmark"))
from interaction_eval import audit
from interaction_views import clips, motion
from interaction_score import read_model, predict


class Interactions(unittest.TestCase):
    def test_results(self):
        report = audit()
        self.assertEqual((report["total"], report["fits"]), (228, 660))
        self.assertEqual(report["comparisons"]["neural"]["correct"], 182)
        self.assertEqual(report["comparisons"]["multiview"]["correct"], 174)
        self.assertEqual(report["stress"], dict(lowlight=174,mirror=173,occluded=153))
        self.assertEqual(report["conflict"]["errors_in_queue"], 24)
        self.assertEqual(report["conflict"]["missed"], 20)

    def test_tracking_replay(self):
        scores = json.loads((ROOT/"benchmark/results/interaction/tracking.json").read_text())
        self.assertEqual(len(scores),43)
        total = lambda k: sum(r.get(k,0) for r in scores.values())
        self.assertEqual(total("frames"),9624)
        self.assertEqual(total("enhanced")-total("original"),48)
        self.assertEqual(total("verified_continuity"),47)
        self.assertLess(total("verified_continuity"),total("added"))

    def test_views(self):
        f = ROOT/"web/sample.mp4"
        rows = [dict(t=t, x=.55, y=.41, scale=.16) for t in (0, 4, 19.9)]
        result = clips(f, rows)
        self.assertEqual(result.shape, (3,3,16,144,144,3))
        self.assertTrue(np.array_equal(result,clips(f,rows[::-1])[::-1]))
        self.assertFalse(np.array_equal(result[1,0], result[1,1]))
        self.assertEqual(motion(result[1]).shape,(3,3,64))
        with self.assertRaises(ValueError):
            clips(f,[dict(rows[0],x=-1)])
        self.assertEqual(len(clips(f,[])),0)

    def test_frozen_abstains(self):
        model = dict(config=json.dumps(dict(mask=dict(views=[0],flow=False,visual=True,change=False),cut=.01)),
                     center=np.zeros(768),weights=np.zeros((768,9)),bias=np.arange(9)[::-1])
        rows = [{}]
        predict(rows, np.zeros((1,3,16,32,32,3),np.uint8), model, np.ones((1,3,2,768)))
        self.assertFalse(rows[0]["interaction"]["review"])
        self.assertEqual(rows[0]["interaction"]["label"],"unknown")

    def test_corruption(self):
        with tempfile.TemporaryDirectory() as d:
            file = Path(d)/"test.npz"
            file.write_bytes(b"untrusted")
            with self.assertRaises(ValueError):
                read_model(file, "0"*64)
