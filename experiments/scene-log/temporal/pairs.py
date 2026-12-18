"""Tracked pose evidence for untrimmed local videos."""
import argparse
from pathlib import Path
import json
import subprocess

import cv2
import numpy as np

import arms


def associate(frames):
    script = "const a=require('./association.js');console.log(JSON.stringify(a(JSON.parse(require('fs').readFileSync(0,'utf8')))))"
    result = subprocess.run(['node', '-e', script], input=json.dumps(frames), text=True,
                            cwd=Path(__file__).resolve().parents[1]/'web',
                            capture_output=True, check=True)
    return json.loads(result.stdout)


def collect(path, frames, model):
    if not path.is_file():
        raise ValueError('Expected local video')
    cap = cv2.VideoCapture(str(path.resolve()))
    try:
        linked = associate(frames)
        for t,w,h,size,left,right,pair in arms.observations(cap, linked, model, tracked=True, hz=8 if cap.get(cv2.CAP_PROP_FPS) < 15 else 5):
            yield np.r_[t,w,h,size,pair,left.ravel(),right.ravel()]
    finally:
        cap.release()


def windows(rows):
    """Propose a window only at observed wrist proximity, never across track IDs."""
    groups = {}
    for row in rows:
        groups.setdefault(tuple(row[4:6]), []).append(row)
    for key, group in groups.items():
        data = np.array(group)
        times = data[:, 0]
        poses = data[:, 6:].reshape(-1, 2, 17, 3)
        kinds = np.array([arms.evidence(row[3], *pair) or '' for row, pair in zip(group, poses)])
        shoulders = poses[:, :, 5:7, :2].mean(2)
        centers = shoulders.mean(1)
        for i in np.where(kinds == 'wrists')[0]:
            t, w, h, size = data[i, :4]
            keep = slice(times.searchsorted(t-.81), times.searchsorted(t+.81, side='right'))
            near = times[keep][kinds[keep] == 'wrists']
            if len(near) < 2 or np.ptp(near) < .09:
                continue
            s = shoulders[keep]
            unit = np.median(data[keep, 3])
            gap = (s[:, 1, 0]-s[:, 0, 0])/unit
            movement = np.linalg.norm(np.ptp(centers[keep], axis=0))/unit
            # Lateral motion and accidental wrist overlap are common in walking pairs.
            duration = np.ptp(times[keep])
            span = np.ptp(near)
            rate = len(near)/len(s)
            features = [rate, span, duration, movement, np.median(gap), np.ptp(gap),
                        np.std(gap), np.median(np.abs(s[:, 0, 1]-s[:, 1, 1]))/unit,
                        np.mean((gap > .35) & (gap < .85)),
                        np.mean(kinds[keep] == 'reach')]
            x, y = centers[i]
            yield dict(t=float(t), start=float(near.min()), end=float(near.max()),
                       x=float(x/w), y=float((y+.15*size)/h), scale=float(size/h),
                       kind='wrists', source='Tracked pose', pair=list(map(int, key)),
                       features=list(map(float, features)))


def rank(candidates, weights, *, priority=False):
    selected = []
    for event in candidates:
        score = weights[0]+np.dot(weights[1:], event['features'])
        rate, _, duration, drift, *_ = event['features']
        # A fragmented track can be too short for a reliable model decision.
        # Preserve it for inspection without treating it as a positive label.
        brief = duration <= .6 and rate >= .5 and drift < .1
        if priority and brief and score < .5:
            selected.append(dict(event, shortTrack=True, gestureScore=float(score)))
        elif score >= .5 and (not priority or drift < .25):
            selected.append(dict(event, gestureScore=float(score)))
    hits = []
    for event in sorted(selected, key=lambda e: -e['gestureScore']):
        if not any(abs(e['t']-event['t']) <= 2 and
                   (e['pair']==event['pair'] or
                    np.hypot(e['x']-event['x'], e['y']-event['y']) < .3*event['scale'])
                   for e in hits):
            hits.append(event)
    return sorted(hits, key=lambda e:e['t'])


def review(rows, weights):
    candidates = list(windows(rows))
    selected = rank(candidates, weights, priority=True)
    # Preserve short or low-scoring contacts separately. Scores are rankings only.
    remainder = rank(candidates, np.r_[1., np.zeros(10)])
    for event in remainder:
        if any(abs(e['t']-event['t']) <= 2 and e['pair']==event['pair'] for e in selected):
            continue
        event.pop('gestureScore')
        selected.append(event)
    for e in selected:
        _, span, duration, drift, *_ = e.pop('features')
        e['steady'] = 'gestureScore' in e
        if e.get('shortTrack'):
            e.pop('gestureScore')
        e['evidenceSeconds'] = round(span, 3)
        e['trackSeconds'] = round(duration, 3)
    for reach in sustained_reaches(rows):
        if not any(e['pair']==reach['pair'] and reach['start']-1 <= e['t'] <= reach['end']+1
                   for e in selected):
            selected.append(reach)
    return sorted(selected, key=lambda e:e['t'])


def sustained_reaches(rows):
    """Secondary review only. Require both arms extended for several frames."""
    groups = {}
    for row in rows:
        t, w, h, size, left, right = row[:6]
        p = row[6:].reshape(2, 17, 3)
        shoulders = p[:, 5:7, :2].mean(1)
        if not .4 < (shoulders[1, 0]-shoulders[0, 0])/size < .95:
            continue
        hands = []
        for person, shoulder, sign in zip(p, shoulders, (1,-1)):
            hands.append([wrist[:2] for wrist in person[9:11] if wrist[2] >= .5
                          and .15 < sign*(wrist[0]-shoulder[0])/size < .45
                          and .05 < (wrist[1]-shoulder[1])/size < .33])
        if any(np.linalg.norm(a-b) < .2*size for a in hands[0] for b in hands[1]):
            groups.setdefault((int(left),int(right)), []).append((t,*shoulders.mean(0),size,w,h))
    for pair, points in groups.items():
        for run in np.split(np.array(points), np.where(np.diff(np.array(points)[:,0])>.31)[0]+1):
            if len(run)<4 or np.ptp(run[:,0])<.55:
                continue
            t,x,y,size,w,h = run[len(run)//2]
            if np.linalg.norm(np.ptp(run[:,1:3],axis=0)) > size*.2:
                continue
            yield dict(start=float(run[0,0]), end=float(run[-1,0]), t=float(t),
                       x=float(x/w), y=float((y+.15*size)/h), scale=float(size/h),
                       pair=list(pair), kind='reach', source='Sustained mutual reach', steady=False)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('video', type=Path)
    parser.add_argument('detections', type=Path)
    parser.add_argument('pose_model', type=Path)
    parser.add_argument('--cache', type=Path, help='Save local pose rows for training')
    parser.add_argument('--weights', type=Path, help='Fitted ranking weights for review')
    args = parser.parse_args()
    if not args.cache and not args.weights:
        parser.error('Supply --cache or --weights')
    data = json.loads(args.detections.read_text())
    frames = data['poseFrames']
    if not frames or any(a['t'] >= b['t'] for a, b in zip(frames, frames[1:])):
        parser.error('Expected chronological samples')
    if not args.video.is_file() or args.video.name != data['clip']:
        parser.error('Select the local clip used in the report')
    cap = cv2.VideoCapture(str(args.video.resolve()))
    try:
        fps = cap.get(cv2.CAP_PROP_FPS)
        if not fps > 0 or abs(cap.get(cv2.CAP_PROP_FRAME_COUNT)/fps-data['duration']) > .3:
            parser.error('Video duration mismatch')
    finally:
        cap.release()
    rows = np.asarray(list(collect(args.video, frames, arms.load(args.pose_model))))
    if args.cache:
        np.save(args.cache, rows)
    if args.weights:
        weights = np.asarray(json.loads(args.weights.read_text()), dtype=float)
        if weights.shape != (11,) or not np.isfinite(weights).all():
            parser.error('Invalid pair model')
        print(json.dumps(dict(clip=data['clip'], duration=data['duration'],
                              arms=review(rows, weights)), allow_nan=False))
