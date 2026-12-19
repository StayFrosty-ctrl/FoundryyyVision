"""Recompute audit claims without a GPU or access to training clips."""

import json
import sys
import unittest
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "benchmark/lab"))
from report import build, read
from matching import match
from suppression import peaks


class Lab(unittest.TestCase):
    def test_saved_ui(self):
        lab = build()
        self.assertEqual(lab, json.loads((ROOT / "web/lab-data.json").read_text()))
        self.assertEqual(len(lab["campus"]), 21)
        self.assertEqual(sum(read("coverage").values()), 701)
        self.assertEqual(lab["repeat"]["n"], 48)
        self.assertEqual(lab["scans"][1]["typed"]["hits"], 56)
        self.assertFalse(
            any("handshake" in e["labels"] for e in lab["campus"] if 17 <= e["t"] < 18)
        )
        self.assertLessEqual(sum(lab["cost"]["prior"]) + lab["cost"]["current"], lab["cost"]["cap"])

    def test_proposals(self):
        base = read("pair-result")
        for name in ["pair", "joint", "adapter", "alt-pair", "qwen"]:
            r = read(name + "-result")
            for view in r["views"].values():
                for domain, metric in view["metrics"].items():
                    m = np.zeros((9, 9), int)
                    for y, p, g in zip(base["truth"], view["pred"], base["domain"]):
                        if domain == g:
                            m[y, p] += 1
                    self.assertEqual(m.tolist(), metric["matrix"])
                    self.assertEqual(int(m.trace()), metric["correct"])

    def test_match(self):
        data = read("dense-result")
        truth = {int(k): v for k, v in data["truth"].items()}
        for r in [data, read("blend-result")]:
            for group in ("typed", "activity"):
                self.assertEqual(
                    match(r["alerts"], truth, truth, group == "typed"), r["test"][group]
                )
        examples = [[1, 2, 1.5, 0.7], [1, 2, 1.6, 0.8]]
        self.assertEqual(match(examples, {1: [(2, 1, 2)]}, [1], True)["hits"], 1)
        self.assertEqual(match(examples, {1: [(1, 1, 2)]}, [1], True)["hits"], 0)

    def test_suppression(self):
        probs = np.zeros((6, 7))
        probs[:, 3] = 0.8
        hits = peaks(
            probs, np.array([1, 1, 1, 2, 2, 2]), np.tile([0.25, 0.75, 1.25], 2), 0.38, 3, False
        )
        self.assertEqual(len(hits), 2)

    def test_chunk_alignment(self):
        from infer import chunks
        from grid import windows
        from collections import Counter

        source = ROOT / "web/sample.mp4"
        if not source.exists():
            self.skipTest("No sample")
        parts = list(chunks(source))
        self.assertGreater(len(parts), 1)
        whole = np.concatenate(
            [
                a if i == 0 else a[parts[i - 1][3] + len(parts[i - 1][0]) - offset :]
                for i, (a, t, f, offset, d) in enumerate(parts)
            ]
        )
        times = np.concatenate([v[1] for v in parts])
        self.assertEqual(max(Counter(times).values()), 1)
        self.assertEqual(list(times), list(np.arange(0.25, len(whole) / parts[0][2], 0.5)))
        for span in [1, 2, 3.5]:
            ref = windows(whole, times, parts[0][2], span)
            for a, t, f, offset, d in parts:
                for b in windows(a, t, f, span, offset):
                    self.assertTrue(np.array_equal(b, next(ref)))
