"""Pair-crop handshake research probe. Input is an isolated, centered pair."""
import argparse
import json
from pathlib import Path

import cv2
import numpy as np
from arms import load, pose


def extract(path, model, height=None):
    cap = cv2.VideoCapture(str(path.resolve()))
    try:
        count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        indices = set(np.linspace(0, count-1, 24).round().astype(int))
        pairs = []
        for i in range(count):
            if not cap.grab():
                raise ValueError(f'Truncated clip {path}')
            if i in indices:
                ok, frame = cap.retrieve()
                if not ok:
                    raise ValueError(path)
                h, w = frame.shape[:2]
                if height:
                    w, h = round(w/h*height), height
                    frame = cv2.resize(frame, (w, h), interpolation=cv2.INTER_AREA)
                pairs.append([pose(model, frame, (x*w, h*.5, w*.42, h*.88))
                              for x in (.28, .72)])
        if len(pairs) < 4:
            raise ValueError('Clip too short')
        return np.array(pairs)
    finally:
        cap.release()


def examples(folder):
    rows = [json.loads(line) for line in (folder/'metadata.jsonl').read_text().splitlines()]
    for row in rows:
        name = row['file_name']
        if Path(name).name != name or not name.endswith('.mp4'):
            raise ValueError(name)
        yield folder/name, row


def cache(root, model, test):
    for folder in ([root/'set1', root/'set2'] if test else [root/'set1']):
        for path, _ in examples(folder):
            target = path.with_suffix('.npy')
            if not target.exists():
                np.save(target, extract(path, model))


def features(pairs, simple=False):
    # Use body units, so resolution and crop width aren't predictors.
    shoulders = pairs[:, :, 5:7, :2].mean(2)
    hips = pairs[:, :, 11:13, :2].mean(2)
    unit = max(1., np.median(np.linalg.norm(hips-shoulders, axis=2)))
    candidates = []
    for i in (9, 10):
        for j in (9, 10):
            hands = pairs[:, [0, 1], [i, j]]
            dist = np.linalg.norm(hands[:, 0, :2]-hands[:, 1, :2], axis=1)/unit
            delta = (hands[:, :, :2]-shoulders)/unit
            reach = (delta[:, :, 0]*[1, -1]).min(1)
            low = delta[:, :, 1].min(1)
            high = delta[:, :, 1].max(1)
            valid = (hands[:, :, 2].min(1) > .25) & (
                shoulders[:, 1, 0]-shoulders[:, 0, 0] > .65*unit)
            close = valid & (dist < (.6 if simple else .7))
            candidates.append([close, close & (reach > (.22 if simple else .4)),
                               close & (low > .22) & (high < 1.25),
                               close & (reach > (.22 if simple else .4)) & (low > .22) & (high < 1.25)])
    signals = np.any(candidates, axis=0)
    # Persistence penalizes accidental crossings in a single frame.
    stats = [[s.mean(), (s[:-1] & s[1:]).mean()] for s in signals]
    if simple == 'distance':
        return np.ravel(stats[:1])
    if simple == 'height':
        return np.ravel(stats)
    gap = (shoulders[:, 1, 0]-shoulders[:, 0, 0])/unit
    steady = (gap > 1.) & (gap < 2.6) & (np.abs(np.gradient(gap)) < .28)
    return np.r_[np.ravel(stats), steady.mean(), (signals[0] & steady).mean(),
                 (signals[-1] & steady).mean(), (gap < .8).mean()]


def fit(x, y):
    # Balanced ridge regression. Output is a ranking score, not a probability.
    if len(np.unique(y)) != 2:
        raise ValueError('Need both positive and negative examples')
    w = np.where(y, .5/y.mean(), .5/(1-y.mean()))
    a = np.column_stack([np.ones(len(y)), x])
    penalty = np.diag([0.] + [.15]*x.shape[1])
    return np.linalg.solve((a.T*w)@a + penalty, (a.T*w)@y)


def dataset(folder, simple=False):
    rows = list(examples(folder))
    x = np.array([features(np.load(p.with_suffix('.npy')), simple) for p, _ in rows])
    y = np.array([r['action']=='shake_hands' for _, r in rows])
    return x, y, np.array([r['sequence'] for _, r in rows])


def report(y, scores):
    pred = scores >= .5
    tp = int((pred & y).sum())
    fp = int((pred & ~y).sum())
    fn = int((~pred & y).sum())
    print(dict(precision=tp/max(1, tp+fp), recall=tp/max(1, tp+fn),
               tp=tp, fp=fp, fn=fn, tn=len(y)-tp-fp-fn,
               f1=2*tp/max(1, 2*tp+fp+fn),
               errors=np.where(pred != y)[0].tolist()))


def evaluate(root, simple=False, test=False):
    x, y, group = dataset(root/'set1', simple)
    scores = np.zeros(len(y))
    for g in np.unique(group):
        hold = group == g
        weights = fit(x[~hold], y[~hold])
        scores[hold] = weights[0]+x[hold]@weights[1:]
    print('Set 1, grouped development')
    report(y, scores)
    weights = fit(x, y)
    if test:
        tx, ty, tg = dataset(root/'set2', simple)
        if set(group) & set(tg):
            raise ValueError('Overlapping source videos')
        print('Set 2, held out')
        report(ty, weights[0]+tx@weights[1:])
    return weights


def score_windows(video, arms, model, weights):
    """Re-rank the pose queue using a three-second crop around each candidate."""
    cap = cv2.VideoCapture(str(video.resolve()))
    try:
        fps = cap.get(cv2.CAP_PROP_FPS)
        count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        if not fps > 0 or count < 24:
            raise ValueError('Invalid or short recording')
        for event in arms:
            if event['kind'] != 'wrists':
                continue
            event.pop('gestureScore', None)
            event.pop('possibleHandshake', None)
            center = event['t']*fps
            if not (0 <= center <= count and 0 < event['scale'] <= 1
                    and 0 <= event['x'] <= 1 and 0 <= event['y'] <= 1):
                raise ValueError('Invalid wrist event')
            first = max(0, round(center-1.5*fps))
            last = min(count-1, round(center+1.5*fps))
            indices = set(np.linspace(first, last, 24).round().astype(int))
            cap.set(cv2.CAP_PROP_POS_FRAMES, first)
            pairs = []
            for i in range(first, last+1):
                if not cap.grab():
                    break
                if i in indices:
                    ok, frame = cap.retrieve()
                    if not ok:
                        break
                    h, w = frame.shape[:2]
                    size = event['scale']*h
                    pairs.append([pose(model, frame, (event['x']*w+offset*size,
                                  event['y']*h+.12*size, .55*size, size))
                                  for offset in (-.28, .28)])
            if len(pairs) == 24:
                score = weights[0]+features(np.array(pairs))@weights[1:]
                event['gestureScore'] = round(float(score), 4)
                event['possibleHandshake'] = bool(score >= .5)
    finally:
        cap.release()


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('root', type=Path)
    parser.add_argument('pose_model', type=Path)
    parser.add_argument('--test', action='store_true')
    parser.add_argument('--stress', action='store_true')
    parser.add_argument('--video', type=Path)
    parser.add_argument('--report', type=Path)
    parser.add_argument('--output', type=Path)
    args = parser.parse_args()
    model = load(args.pose_model)
    if args.stress and not args.test:
        parser.error('--stress requires --test')
    cache(args.root, model, args.test)
    for variant in ('distance', 'height', None):
        print(variant or 'mutual reach')
        weights = evaluate(args.root, variant, args.test and not variant)
    if args.stress:
        print('Set 2, repeated at 96 pixels high')
        rows = list(examples(args.root/'set2'))
        x = np.array([features(extract(p, model, 96)) for p, _ in rows])
        report(np.array([r['action']=='shake_hands' for _, r in rows]),
               weights[0]+x@weights[1:])
    if args.video:
        if not args.video.is_file() or not args.report or not args.output:
            parser.error('Use a local video with --report and --output')
        data = json.loads(args.report.read_text())
        score_windows(args.video, data['arms'], model, weights)
        args.output.write_text(json.dumps(data, indent=2))
