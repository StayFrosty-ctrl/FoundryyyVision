import unittest

import numpy as np

from pairs import associate, windows, rank, review
from pair_benchmark import matches
from pair_audit import count_hits


def sample(t, pair=(1, 2), shift=0):
    p = np.zeros((2, 17, 3))
    p[:, 5:7, 0] = [[120+shift], [180+shift]]
    p[:, 5:7, 1] = 120
    p[:, 9] = [150+shift, 140, .8]
    return np.r_[t, 320, 240, 100, pair, p.ravel()]


class PairChecks(unittest.TestCase):
    def test_assignment(self):
        events = [dict(t=1,x=.5,y=.5),dict(t=1,x=.2,y=.5)]
        labels = [(0,2,0,0,.6,1),(0,2,.4,0,.6,1)]
        self.assertEqual(count_hits(events, labels),2)
        self.assertEqual(count_hits(events, labels[:1]),1)

    def test_sustained_reach_only(self):
        rows = np.array([sample(.2*i) for i in range(6)])
        poses = rows[:,6:].reshape(-1,2,17,3)
        poses[:,0,9,0] = 142
        poses[:,1,9,0] = 158
        hits = review(rows, np.zeros(11))
        self.assertEqual([e['kind'] for e in hits], ['reach'])
        self.assertFalse(hits[0]['steady'])
        poses[:,1,9,2] = .1
        self.assertEqual(review(rows, np.zeros(11)), [])

    def test_continuity(self):
        for rows in ([], [sample(0)], [sample(0),sample(.2,(1, 3))],
                     [sample(0), sample(.2,(2, 1))], [sample(0),sample(1)]):
            self.assertEqual(list(windows(rows)), [])

    def test_cuts(self):
        b = dict(label='person',x=.1,x2=.2,y=.1,y2=.4)
        result = associate([dict(boxes=[b],t=t,cut=t==.75) for t in (.25,.75,1.25)])
        self.assertEqual([f['boxes'][0]['trackId'] for f in result], [0,1,1])

    def test_brief_contact(self):
        hits = review([sample(0),sample(.2)], np.zeros(11))
        self.assertEqual(len(hits), 1)
        self.assertTrue(hits[0]['shortTrack'])
        self.assertTrue(hits[0]['steady'])
        self.assertNotIn('gestureScore', hits[0])
        self.assertTrue(matches(hits[0], (0, .5, .3, .4, .6, .7)))
        self.assertFalse(matches(hits[0], (0, .5, .7, .4, .9, .7)))

    def test_moving_pair(self):
        rows = [sample(i*.2, shift=i*15) for i in range(7)]
        weights = np.r_[1., np.zeros(10)]
        self.assertEqual(len(rank(windows(rows), weights)), 1)
        self.assertFalse(any(e['steady'] for e in review(rows, weights)))

    def test_two_pairs_and_repeat(self):
        rows = [sample(t) for t in (0,.2,3,3.2)]
        rows += [sample(t,(3,4),100) for t in (0,.2)]
        self.assertEqual(len(review(rows,np.ones(11))), 3)


if __name__ == '__main__':
    unittest.main()
