"""Match alerts once per target, independent of model code."""


def match(pred, gt, keys, typed):
    # One-to-one interval matching, maximum cardinality.
    events = [(k, *e) for k in keys for e in gt[k]]
    owner = {}

    def assign(j, seen):
        k, i, t, _ = pred[j]
        for u, (v, l, a, b) in enumerate(events):
            if v != k or (typed and i != l) or not a <= t <= b or u in seen:
                continue
            seen.add(u)
            if u not in owner or assign(owner[u], seen):
                owner[u] = j
                return True
        return False

    n = sum(assign(j, set()) for j in range(len(pred)))
    return dict(hits=n, alerts=len(pred), events=len(events), f1=2 * n / (len(pred) + len(events)))
