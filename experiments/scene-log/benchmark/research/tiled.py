"""Extra tiled detections at higher effective resolution. Suppress cut-off edge boxes."""

import cv2


def augment(frame, infer, base, kinds=(0, 1), fraction=0.64):
    h, w = frame.shape[:2]
    th, tw = round(fraction * h), round(fraction * w)
    groups = [list(rows) for rows in base]
    for y in (0, h - th):
        for x in (0, w - tw):
            rows = infer(frame[y : y + th, x : x + tw])
            for idx in kinds:
                for (a, b, c, d), cls, score in rows[idx]:
                    if (
                        (x and a < 3)
                        or (not x and b > tw - 3)
                        or (y and c < 3)
                        or (not y and d > th - 3)
                    ):
                        continue
                    groups[idx].append(((a + x, b + x, c + y, d + y), cls, score))
    result = []
    for group in groups:
        boxes = [[a, c, b - a, d - c] for (a, b, c, d), _, _ in group]
        keep = cv2.dnn.NMSBoxes(boxes, [s for _, _, s in group], 0.08, 0.5)
        result.append([group[i] for i in keep])
    return result
