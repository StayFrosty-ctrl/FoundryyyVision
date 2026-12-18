from pathlib import Path
import hashlib
import urllib.request

import cv2
import numpy as np

cv2.setNumThreads(1)
WEIGHTS = Path(__file__).with_name('data') / 'nano.onnx'
DIGEST = '4b82da9944b88577175ee23a459dce2e26e6e4be573def65b1055dc2d9720186'
URL = 'https://media.githubusercontent.com/media/opencv/opencv_zoo/main/models/object_detection_nanodet/object_detection_nanodet_2022nov.onnx'
NAMES = {0:'person', 1:'bicycle', 2:'car', 3:'motorcycle', 5:'bus', 7:'truck',
         16:'dog', 24:'backpack', 26:'handbag', 28:'suitcase'}


def tags(with_boxes=False):
    if not WEIGHTS.exists() or hashlib.sha256(WEIGHTS.read_bytes()).hexdigest() != DIGEST:
        return lambda jpeg: ([],[]) if with_boxes else []
    net = cv2.dnn.readNet(str(WEIGHTS))

    def detect(jpeg):
        grid = cv2.imdecode(np.frombuffer(jpeg, np.uint8), cv2.IMREAD_COLOR)
        found = set()
        number, detections = 0, []
        for pair in np.vsplit(grid, 2):
            for view in np.hsplit(pair, 2):
                image = cv2.resize(view, (416, 234))
                image = cv2.copyMakeBorder(image, 91, 91, 0, 0, cv2.BORDER_CONSTANT)
                norm = (image.astype(np.float32)-[103.53,116.28,123.675])/[57.375,57.12,58.395]
                net.setInput(cv2.dnn.blobFromImage(norm.astype(np.float32)))
                found_frame = []
                outputs = net.forward(net.getUnconnectedOutLayersNames())
                for scores, dist, stride in zip(outputs[::2],outputs[1::2],(8,16,32,64)):
                    scores = scores.reshape(-1,80)
                    for idx in np.where(scores.max(axis=1)>=.38)[0]:
                        label = NAMES.get(scores[idx].argmax())
                        if not label:
                            continue
                        y,x = divmod(int(idx),416//stride)
                        weights = np.exp(dist.reshape(-1,4,8)[idx])
                        l,t,r,b = (weights@np.arange(8)/weights.sum(axis=1))*stride
                        cx,cy = (x+.5)*stride-.5,(y+.5)*stride-.5-91
                        box = [max(0,cx-l),max(0,cy-t),min(416,cx+r),min(234,cy+b)]
                        if box[0]>=box[2] or box[1]>=box[3]:
                            continue
                        found_frame.append((label,float(scores[idx].max()),box))
                if found_frame:
                    boxes = [[x,y,u-x,v-y] for _,_,(x,y,u,v) in found_frame]
                    keep = cv2.dnn.NMSBoxes(boxes,[s for _,s,_ in found_frame],.38,.5)
                    for k in keep:
                        label,score,box=found_frame[k]
                        found.add(label)
                        detections.append(dict(frame=number,label=label,score=round(score,2),
                            box=[round(float(n/d),4) for n,d in zip(box,[416,234,416,234])]))
                number += 1
        return (sorted(found), detections) if with_boxes else sorted(found)
    return detect


def change(a, b):
    """Return motion, still or cut. Compensate dominant pan/roll/zoom."""
    def fraction(prev, mask):
        delta = cv2.subtract(b, prev, dtype=cv2.CV_16S)
        values = delta[mask]
        return np.mean(np.abs(values-np.median(values)) > 28)

    valid = np.ones_like(a, bool)
    raw = fraction(a, valid)
    if raw < .004:
        return 'still'
    if raw > .04:
        points = cv2.goodFeaturesToTrack(a, 120, .015, 7)
        if points is not None and len(points) >= 10:
            dst, status, err = cv2.calcOpticalFlowPyrLK(a, b, points, None)
            good = (status.ravel() == 1) & (err.ravel() < 20)
            if good.sum() >= 10:
                mat, inliers = cv2.estimateAffinePartial2D(points[good], dst[good],
                                                          ransacReprojThreshold=1.5)
                if mat is not None and inliers.sum() >= 10 and inliers.mean() >= .55:
                    size = a.shape[::-1]
                    mask = cv2.warpAffine(np.ones_like(a)*255, mat, size) == 255
                    if mask.mean() > .55:
                        aligned = cv2.warpAffine(a, mat, size)
                        raw = min(raw, fraction(aligned, mask))
    if raw > .36:
        return 'cut'
    return 'motion' if raw >= .004 else 'still'


if __name__ == '__main__':
    WEIGHTS.parent.mkdir(exist_ok=True)
    with urllib.request.urlopen(URL, timeout=60) as response:
        model = response.read()
    if hashlib.sha256(model).hexdigest() != DIGEST:
        raise ValueError('Unexpected NanoDet checksum')
    WEIGHTS.write_bytes(model)
