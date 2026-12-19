"""Suppress duplicate action peaks in one recording."""

import numpy as np


def peaks(z, g, t, cut, spacing, independent):
    out = []
    for k in np.unique(g):
        a = z[g == k, :6]
        times = t[g == k]
        a = (2 * a + np.vstack((a[:1], a[:-1])) + np.vstack((a[1:], a[-1:]))) / 4
        for j in np.argsort(-a.max(1)):
            i = int(a[j].argmax())
            if a[j, i] < cut:
                break
            if any(
                v == k and abs(times[j] - u) < spacing and (not independent or i == c)
                for v, c, u, _ in out
            ):
                continue
            out.append([int(k), i, float(times[j]), round(float(a[j, i]), 5)])
    return out
