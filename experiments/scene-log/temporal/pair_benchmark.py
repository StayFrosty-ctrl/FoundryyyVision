"""Score full UT sequences. Annotations enter only after candidate generation."""
import argparse
import json
from pathlib import Path

import numpy as np

import gesture
import pairs


def target(root, n):
    folder = root/('set1' if n <= 10 else 'set2')
    row, = [r for _, r in gesture.examples(folder)
            if r['sequence']==n and r['action']=='shake_hands']
    x, y, u, v = row['source_bbox']
    return (row['source_start_frame']/row['fps'], row['source_end_frame']/row['fps'],
            x/720, y/480, u/720, v/480)


def matches(e, label):
    t0, t1, x, y, u, v = label
    return t0 <= e['t'] <= t1 and x <= e['x'] <= u and y <= e['y'] <= v


def train(data, labels, ids):
    examples = [(e['features'], matches(e, labels[i])) for i in ids for e in data[i]]
    x, y = zip(*examples)
    return gesture.fit(np.asarray(x), np.asarray(y))


def evaluate(data, labels, ids, model, priority=False):
    tp = fp = 0
    for n in ids:
        hits = pairs.rank(data[n], model(n), priority=priority)
        correct = any(matches(e, labels[n]) for e in hits)
        tp += int(correct)
        fp += len(hits)-int(correct)
        print(n, 'found' if correct else 'miss',
              [round(e['t'], 2) for e in hits])
    print(dict(matches=tp, unmatched=fp, missed=len(ids)-tp,
               precision=tp/max(1, tp+fp), recall=tp/len(ids),
               f1=2*tp/(len(ids)+tp+fp)))


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('labels', type=Path)
    parser.add_argument('cache', type=Path)
    parser.add_argument('model', type=Path)
    parser.add_argument('--test', action='store_true')
    args = parser.parse_args()
    train_ids = set(range(1, 11))
    ids = range(1, 21 if args.test else 11)
    data = {n:list(pairs.windows(np.load(args.cache/f'{n}.npy'))) for n in ids}
    labels = {n:target(args.labels, n) for n in ids}
    weights = train(data, labels, train_ids)
    args.model.write_text(json.dumps(weights.tolist()))
    for group in [range(1, 11), range(11, 21) if args.test else []]:
        if not group:
            continue
        print('Repeated wrist proximity')
        evaluate(data, labels, group, lambda n:np.r_[1., np.zeros(10)])
        print('Tracked pair model')
        evaluate(data, labels, group, lambda n:train(data, labels, train_ids-{n})
                 if n in train_ids else weights)
        print('Review priority including brief contacts')
        evaluate(data, labels, group, lambda n:train(data, labels, train_ids-{n})
                 if n in train_ids else weights, priority=True)
