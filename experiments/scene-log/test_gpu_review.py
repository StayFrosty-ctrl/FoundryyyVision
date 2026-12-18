import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import cv2
import numpy as np
from benchmark.handoffs import transfers
from benchmark.paired_frames import crops, has_temporal_evidence
from benchmark.proposals import propose
from ledger import Ledger, digest, ingest

ROOT = Path(__file__).resolve().parent


class ReviewTest(unittest.TestCase):
    def test_gpu_import_is_unconfirmed_and_atomic(self):
        with (
            tempfile.TemporaryDirectory() as tmp,
            patch.dict(os.environ, SCENE_KEY=os.urandom(32).hex()),
        ):
            db = Ledger(Path(tmp))
            source = (ROOT / "web/sample-review.js").read_text()
            report = json.loads(source.split("const sampleReview=")[1])
            file_hash = digest(ROOT / "web/sample.mp4")
            self.assertEqual(report["video_sha256"], file_hash)
            report["candidates"][0]["verified"] = True
            with self.assertRaises(ValueError):
                ingest(db, file_hash, dict(report, transfers=[{"t": 999}]))
            self.assertEqual(list(db.rows(file_hash)), [])
            ingest(db, file_hash, report)
            records = list(db.rows(file_hash))
            self.assertEqual(len(records), 13)
            self.assertTrue(all(r["payload"]["verified"] is False for r in records))
            self.assertEqual([r["t"] for r in records if r["payload"]["answer"] == "handshake"], [4])
            db.db.close()

    def test_crop_batch_and_boundary(self):
        events = [dict(x=0.45, y=0.4, t=t, scale=0.18) for t in [0.0, 0.5, 4.0, 19.9]]
        cap = cv2.VideoCapture(str(ROOT / "web/sample.mp4"))
        try:
            batch = crops(cap, events)
            self.assertEqual(batch.shape, (4, 16, 224, 336, 3))
            self.assertTrue(has_temporal_evidence(batch[2]))
            self.assertFalse(has_temporal_evidence(batch[2, [8] * 16]))
            self.assertFalse(has_temporal_evidence(batch[2, [0, 8] * 8]))
            for r, clip in zip(events, batch):
                np.testing.assert_array_equal(clip, crops(cap, [r])[0])
        finally:
            cap.release()

    def test_proposals(self):
        def box(x):
            pose = [[100.0, 100.0, 0.9]] * 17
            return [x, 40.0, 40.0, 120.0, 0.9, pose]

        tracks = []
        rows = propose(
            dict(width=250, height=200, frames=[(i / 4, [box(52.0), box(115.0)]) for i in range(8)]),
            tracks,
        )
        self.assertEqual(len(tracks), 8)
        self.assertEqual(len(rows), 1)
        self.assertEqual(tracks[0][1][0][0], tracks[-1][1][0][0])
        self.assertNotIn("answer", rows[0])

    def test_object_evidence(self):
        def series(ids):
            return [
                dict(
                    t=i * 0.25,
                    items=[
                        dict(
                            label="book",
                            object_id=2,
                            x=0.5,
                            y=0.5,
                            scale=0.1,
                            scores=[dict(person=p, value=0.85, distance=0.04) for p in people],
                        )
                    ],
                )
                for i, people in enumerate(ids)
            ]

        frames = series([[1], [1], [1, 3], [3], [3]])
        self.assertFalse(transfers(frames)[0]["verified"])
        for variant in ([[1], [1], [1, 3], [1], [1]], [[1], [1], [], [3], [3]]):
            self.assertEqual(transfers(series(variant)), [])
        frames[-1]["items"][0]["object_id"] = 7
        self.assertEqual(transfers(frames), [])
