"""Measure DINO retrieval over twenty uniformly sampled frames. No class labels are inferred from color alone."""

import json
import time

import cv2
import numpy as np
import torch
from video_scan import net

torch.cuda.init()
session = net("dino.onnx", "70bf2d3310d1ae73769c96a71e00cbf2861eb33a1f4d97d84a108a7bf02c03c9")
vocab = open("web/bert-vocab.txt").read().splitlines()
cap = cv2.VideoCapture("web/sample.mp4")
for i in range(20):
    cap.set(cv2.CAP_PROP_POS_MSEC, (i + 0.1) * 1000)
    ok, frame = cap.read()
    assert ok
    img = (cv2.resize(frame, (800, 800))[:, :, ::-1] / 255.0 - [0.485, 0.456, 0.406]) / [
        0.229,
        0.224,
        0.225,
    ]
    for label in ["white paper", "trash bin", "person"]:
        ids = np.array([[101] + [vocab.index(word) for word in label.split()] + [1012, 102]], np.int64)
        start = time.monotonic()
        output = dict(
            zip(
                [v.name for v in session.get_outputs()],
                session.run(
                    None,
                    dict(
                        input_ids=ids,
                        attention_mask=np.ones_like(ids),
                        token_type_ids=np.zeros_like(ids),
                        pixel_mask=np.ones((1, 800, 800), np.int64),
                        pixel_values=img.transpose(2, 0, 1)[None].astype("float32"),
                    ),
                ),
            )
        )
        scores = 1 / (1 + np.exp(-output["logits"][0, :, 1 : ids.size - 2].max(-1)))
        print(
            json.dumps(
                dict(
                    t=i + 0.1,
                    label=label,
                    seconds=time.monotonic() - start,
                    score=float(scores.max()),
                    box=output["pred_boxes"][0, scores.argmax()].tolist(),
                )
            ),
            flush=True,
        )
