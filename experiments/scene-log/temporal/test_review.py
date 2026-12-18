import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from review import select


class Selection(unittest.TestCase):
    def test_motion(self):
        hits=[{'score':v} for v in [.2,.9,.55]]
        self.assertEqual(select({'findings':{'neural':hits}},.5),hits[1:])
        with self.assertRaises(ValueError):
            select({},1.1)

    def test_motion_candidate_without_time(self):
        hit={'start':1,'end':2}
        with TemporaryDirectory() as folder:
            file=Path(folder)/'test.jsonl'
            file.write_text(json.dumps({'candidate':hit,'handshake_score':.3}))
            report={'findings':{'candidates':[hit]}}
            self.assertEqual(select(report,.5,file),[])
            self.assertEqual(select(report,.2,file)[0]['t'],1.5)
            with self.assertRaises(ValueError):
                select({'findings':{'candidates':[]}},.2,file)


if __name__=='__main__':
    unittest.main()
