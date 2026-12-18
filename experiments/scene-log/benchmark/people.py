"""Native CPU version of the dashboard person detector for batch tests."""
import hashlib
import json
from pathlib import Path
import sys

import cv2
import numpy as np
import onnxruntime as ort

MODEL = Path(__file__).resolve().parents[1]/'web/nano.onnx'


def load():
    if hashlib.sha256(MODEL.read_bytes()).hexdigest() != '4b82da9944b88577175ee23a459dce2e26e6e4be573def65b1055dc2d9720186':
        raise ValueError('Unexpected detector')
    options = ort.SessionOptions()
    options.intra_op_num_threads = 1
    options.log_severity_level = 3
    return ort.InferenceSession(str(MODEL), options, providers=['CPUExecutionProvider'])


def people(net, frame, threshold=.45):
    h, w = frame.shape[:2]
    scale = 416/max(w, h)
    w, h = round(w*scale), round(h*scale)
    x0, y0 = (416-w)//2, (416-h)//2
    image = np.zeros((416, 416, 3), np.float32)
    image[y0:y0+h, x0:x0+w] = cv2.resize(frame, (w, h))
    image -= [103.53, 116.28, 123.675]
    image /= [57.375, 57.12, 58.395]
    out = net.run(None, {net.get_inputs()[0].name: image.transpose(2, 0, 1)[None]})
    boxes, scores = [], []
    for stride, logits, distances in zip((8, 16, 32), out[:3], out[3:]):
        for i in np.where(logits[0, :, 0] >= threshold)[0]:
            if logits[0, i].argmax() != 0:
                continue
            p = np.exp(distances[0, i].reshape(4, 8))
            l, t, r, b = (p@np.arange(8))*stride/p.sum(1)
            row, col = divmod(int(i), 416//stride)
            x, y = (col+.5)*stride-.5-x0, (row+.5)*stride-.5-y0
            a, c = max(0, x-l), max(0, y-t)
            u, v = min(w, x+r), min(h, y+b)
            if a < u and c < v:
                boxes.append([a, c, u-a, v-c])
                scores.append(float(logits[0, i, 0]))
    result = []
    for i in cv2.dnn.NMSBoxes(boxes, scores, threshold-.00001, .5):
        x, y, bw, bh = boxes[i]
        result.append(dict(label='person', score=scores[i], x=x/w, y=y/h,
                           x2=(x+bw)/w, y2=(y+bh)/h))
    return result


def scan(path, net):
    cap = cv2.VideoCapture(str(path.resolve()))
    try:
        fps = cap.get(cv2.CAP_PROP_FPS)
        frames = []
        i = 0
        while cap.grab():
            t = len(frames)*.5+.25
            if i >= round(t*fps):
                frames.append(dict(t=t, boxes=people(net, cap.retrieve()[1])))
            i += 1
        if not frames or fps <= 0 or i < cap.get(cv2.CAP_PROP_FRAME_COUNT)-1:
            raise ValueError(path)
        return dict(clip=path.name, duration=i/fps, poseFrames=frames)
    finally:
        cap.release()


if __name__ == '__main__':
    net = load()
    for arg in sys.argv[1:]:
        path = Path(arg)
        data = scan(path, net)
        path.with_suffix('.people.json').write_text(json.dumps(data))
        print(path, len(data['poseFrames']), flush=True)
