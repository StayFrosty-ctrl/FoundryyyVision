"""Chronological views for both evaluation and offline scans."""

import cv2
import numpy as np


def windows(frames, times, fps, duration, base=0):
    at = (
        np.rint((times[:, None] + duration * np.linspace(-0.5, 0.5, 16)) * fps).astype(int) - base
    ).clip(0, len(frames) - 1)
    for idx in at:
        b = frames[idx]
        yield np.stack(
            [
                np.stack([cv2.resize(i, (224, 224)) for i in b]),
                b[:, :, :224],
                b[:, :, 48:272],
                b[:, :, 96:],
            ]
        )
