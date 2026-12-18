"""Small review-priority model, independent of the vision weights."""
import json
import numpy as np
import fast


def features(jpeg, tags):
    cv = fast.cv2
    grid = cv.imdecode(np.frombuffer(jpeg, np.uint8), cv.IMREAD_GRAYSCALE)
    frames = [x.astype(float) for pair in np.vsplit(grid,2) for x in np.hsplit(pair,2)]
    changes = np.abs(np.diff(frames,axis=0))
    return [1, grid.mean()/255, grid.std()/128, (changes>20).mean(),
            (changes>60).mean(), (abs(frames[0]-frames[-1])>20).mean(),
            *[int(name in tags) for name in fast.NAMES.values()]]


def fit(rows):
    y = np.array([int(r['state']=='Confirmed') for r in rows])
    if min(y.sum(), len(rows)-y.sum()) < 5:
        raise ValueError('Need five confirmed and five dismissed windows')
    X = np.array([json.loads(r['features']) for r in rows])
    return np.linalg.solve(X.T@X + np.eye(X.shape[1]), X.T@(2*y-1)).tolist()
