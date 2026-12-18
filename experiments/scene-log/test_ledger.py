import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import ledger
import judge


class TestLedger(unittest.TestCase):
    def test_roundtrip(self):
        with tempfile.TemporaryDirectory() as tmp, patch.dict(os.environ,SCENE_KEY=os.urandom(32).hex()):
            path = ledger.ROOT/'web/sample.mp4'
            folder = Path(tmp)
            store = ledger.Ledger(folder)
            video = ledger.digest(path)
            report = dict(video_sha256=video,findings={},reviews=[dict(t=4,detail='private-note')],
                          armCandidates=[dict(kind='wrists',t=4.1)])
            ledger.ingest(store,video,report)
            ledger.ingest(store,video,report)
            self.assertEqual(len(list(store.rows(video))),2)
            self.assertNotIn(b'private-note',(folder/'events.db').read_bytes())
            with self.assertRaises(ValueError):
                ledger.ingest(store,'0'*64,report)
            judge.prepare(store,video,path,folder/'clips')
            clip, = (folder/'clips').glob('*.mp4')
            self.assertEqual(clip.stem, ledger.digest(clip))
            results = folder/'results'
            results.write_text(json.dumps(dict(clip=clip.stem,text='fixture')))
            judge.collect(store,video,results)
            self.assertEqual(len(list(store.rows(video))),4)
            results.write_text(json.dumps(dict(clip='other',text='fixture')))
            with self.assertRaises(ValueError):
                judge.collect(store,video,results)
            with patch('ledger.time.time',return_value=9999999999):
                self.assertFalse(list(store.rows(video)))
            store.db.close()

    def test_gate(self):
        import sys
        sys.path.insert(0,str(ledger.ROOT/'temporal'))
        import promote
        with tempfile.TemporaryDirectory() as tmp:
            destination = Path(tmp)/'rank.json'
            rows = [(split,camera,'v'+camera,dict(candidate='wrists',confirmed=i<6,t=i,
                      poseFeatures=[float(i<6)]+[0]*17,baselinePriority=True))
                    for split,camera in [('train','a'),('test','b')] for i in range(12)]
            self.assertTrue(promote.train(rows,destination))
            self.assertFalse(promote.train(rows,destination))
            with self.assertRaises(ValueError):
                promote.train(rows[:12],destination)
            with self.assertRaises(ValueError):
                list(promote.cases(type('Store', (), {'rows':lambda self,v: []})(),[
                    dict(video_sha256='a'*64, camera='a', split='train'),
                    dict(video_sha256='b'*64, camera='a', split='test')]))
