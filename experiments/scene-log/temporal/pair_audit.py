"""Secondary audit using all handshake rows including UT 'others' annotations."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from pair_benchmark import matches
import pairs


def ground_truth(path):
    import xlrd
    if hashlib.sha256(path.read_bytes()).hexdigest() != 'd773ea06ae414defb57e514385aae35b448e9d263799f5daafc35ec01395eae7':
        raise ValueError('Expected UT-Interaction 110912 workbook')
    labels = {n:[] for n in range(1,21)}
    for sheet in xlrd.open_workbook(str(path)).sheets():
        for i in range(2,sheet.nrows):
            name, kind, start, end, x, y, u, v, _ = sheet.row_values(i)[-9:]
            if kind == 0:
                labels[int(name[3:])].append((start/30,end/30,x/720,y/480,u/720,v/480))
    return labels


def count_hits(events, truth):
    """One-to-one maximum matching even when two actors overlap."""
    assigned = {}

    def add(index, seen):
        for j, label in enumerate(truth):
            if j in seen or not matches(events[index], label):
                continue
            seen.add(j)
            if j not in assigned or add(assigned[j], seen):
                assigned[j] = index
                return True
        return False

    return sum(add(i,set()) for i in range(len(events)))


def audit(cache, labels, weights):
    totals = {}
    for n in range(11,21):
        rows = np.load(cache/f'{n}.npy')
        candidates = list(pairs.windows(rows))
        priority = [e for e in pairs.review(rows, weights) if e['steady']]
        extra = [e for e in pairs.review(rows, weights) if e['kind']=='reach']
        for name, events in [
                ('wrist baseline', pairs.rank(candidates, np.r_[1., np.zeros(10)])),
                ('priority', priority), ('priority plus reach replay', priority+extra)]:
            tp = count_hits(events, labels[n])
            counts = totals.setdefault(name, np.zeros(3, dtype=int))
            counts += [tp,len(events)-tp,len(labels[n])-tp]
    for name,(tp,fp,fn) in totals.items():
        print(name, 'matched', tp, 'unmatched', fp, 'missed', fn,
              'F1', round(2*tp/max(1,2*tp+fp+fn),4))


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('workbook',type=Path)
    parser.add_argument('cache',type=Path)
    parser.add_argument('weights',type=Path)
    args = parser.parse_args()
    audit(args.cache,ground_truth(args.workbook),np.array(json.loads(args.weights.read_text())))
