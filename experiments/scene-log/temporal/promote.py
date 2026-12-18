"""Fit a wrist-review priority model. Never replace weights on a tie or regression."""
import argparse
import json
import os
from pathlib import Path
import sys

import numpy as np
from gesture import fit

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from ledger import Ledger


def cases(store, manifest):
    cameras = {}
    videos = set()
    for entry in manifest:
        video, camera, split = (entry[k] for k in ('video_sha256','camera','split'))
        if not camera or split not in ('train','test') or cameras.setdefault(camera,split)!=split or video in videos:
            raise ValueError('Split by camera and include each video once')
        videos.add(video)
        for event in store.rows(video):
            if event['kind']=='correction':
                yield split, camera, video, event['payload']


def score(x,y,baseline,weights):
    hits = (weights[0]+x@weights[1:] >= .5) if weights is not None else baseline
    return float(2*np.sum(y&hits)/max(1,y.sum()+hits.sum()))


def train(rows, destination):
    groups = {}
    seen = {}
    for split,camera,video,note in rows:
        features = note.get('poseFeatures')
        if note.get('candidate')!='wrists' or not features:
            continue
        if len(features)!=18 or not np.isfinite(features).all() or type(note.get('confirmed')) is not bool or type(note.get('baselinePriority')) is not bool:
            raise ValueError('Invalid review')
        key = video,note['t'],note.get('x'),note.get('y')
        if key in seen:
            if seen[key]!=note['confirmed']:
                raise ValueError('Resolve conflicting reviews before training')
            continue
        seen[key]=note['confirmed']
        groups.setdefault('train' if split=='train' else 'test/'+camera,[]).append((features,note['confirmed'],note['baselinePriority']))
    if 'train' not in groups or len(groups)<2:
        raise ValueError('Need training and unseen camera reviews')
    def arrays(group):
        x,y,baseline = map(np.asarray,zip(*group))
        if min(y.sum(),(~y).sum())<5:
            raise ValueError('Need at least five accepted and five dismissed candidates per group')
        return x,y,baseline
    new = fit(*arrays(groups.pop('train'))[:2])
    old = np.array(json.loads(destination.read_text())) if destination.exists() else None
    if not np.isfinite(new).all() or abs(new).max()>=1000:
        raise ValueError('Invalid candidate weights')
    passed = True
    for name,group in groups.items():
        x,y,baseline = arrays(group)
        before, after = score(x,y,baseline,old), score(x,y,baseline,new)
        print(name, 'review-priority F1',before,after)
        passed &= after>before
    if passed:
        temp = destination.with_suffix('.pending')
        temp.write_text(json.dumps(new.tolist(),allow_nan=False))
        os.replace(temp,destination)
    return passed


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('manifest',type=Path)
    parser.add_argument('destination',type=Path)
    parser.add_argument('--directory',type=Path,default=Path.home()/'.scene-log')
    args=parser.parse_args()
    rows=list(cases(Ledger(args.directory),json.loads(args.manifest.read_text())))
    print(len(rows),'review cases, including non-pose cases')
    print('Promoted' if train(rows,args.destination) else 'Kept current weights')
