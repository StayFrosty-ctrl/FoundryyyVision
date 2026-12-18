"""Research only. Supply official UCF temporal labels and a mirror file manifest."""
import collections
import concurrent.futures
import hashlib
import json
from pathlib import Path
import shutil
import sys
import tempfile
import urllib.request

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import fast

URL='https://huggingface.co/datasets/mteb/ucf-crime/resolve/main/'
files={s.split('/')[-1].lower():s for s in json.load(open('mteb.json'))}
earlier='--earlier' in sys.argv
destination=Path('earlier' if earlier else 'observations')
destination.mkdir(exist_ok=True)


def extract(row):
    name,category,onset,*_=row
    result=destination/(name+'.json')
    if result.exists():
        return
    try:
        with tempfile.TemporaryDirectory() as folder:
            path=Path(folder)/'clip.mp4'
            with urllib.request.urlopen(URL+files[name.lower()],timeout=40) as source, path.open('wb') as out:
                shutil.copyfileobj(source,out)
            cap=cv2.VideoCapture(str(path))
            fps=cap.get(cv2.CAP_PROP_FPS)
            length=int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
            assert 5<fps<100 and length>6*fps
            # Always leave a one-second safety gap before the first annotation.
            # Negative windows selected deterministically without looking at images.
            end=(int(onset)-1-round(fps) if category!='Normal' else
                 round(5*fps)+int(hashlib.sha256(name.encode()).hexdigest(),16)%int(length-5*fps))
            if earlier:
                end-=round(10*fps)
            start=end-round(5*fps)
            if start<0:
                return
            frames=[]
            indexes=np.linspace(start,end-1,10).astype(int)
            cap.set(cv2.CAP_PROP_POS_FRAMES,start)
            for i in range(start,end):
                if not cap.grab():
                    raise ValueError('short recording')
                if i in indexes:
                    ok,frame=cap.retrieve()
                    assert ok and abs(cap.get(cv2.CAP_PROP_POS_FRAMES)-i-1)<1.1
                    frames.append(cv2.resize(frame,(320,240)))
            cap.release()
            gray=np.array([cv2.resize(cv2.cvtColor(x,cv2.COLOR_BGR2GRAY),(96,72)) for x in frames],float)
            delta=np.diff(gray,axis=0)
            motion=(np.abs(delta-np.median(delta,axis=(1,2),keepdims=True))>28).mean(axis=(1,2))
            detector=fast.tags(True)
            grid=np.vstack((np.hstack((frames[0],frames[3])),np.hstack((frames[6],frames[9]))))
            boxes=detector(cv2.imencode('.jpg',grid)[1].tobytes())[1]
            counts=[[sum(b['frame']==i and b['label'] in names for b in boxes) for i in range(4)]
                    for names in [['person'],['car','bus','truck','motorcycle']]]
            features=[float(motion.mean()),float(motion.max()),float(motion[-3:].mean()-motion[:3].mean())]
            for a in counts:
                features.extend([sum(a)/4,max(a)-min(a)])
            result.write_text(json.dumps(dict(name=name,category=category,start=start,end=end,fps=fps,
                                              onset=int(onset),features=features)))
    except Exception as e:
        print(name,type(e).__name__,str(e)[:65],flush=True)


if __name__=='__main__':
    if not fast.WEIGHTS.exists() or hashlib.sha256(fast.WEIGHTS.read_bytes()).hexdigest()!=fast.DIGEST:
        raise RuntimeError('Install NanoDet with python fast.py first')
    rows=[s.split() for s in open('labels.txt') if s.strip()]
    rows=[r for r in rows if int(r[2])>=181 or r[1]=='Normal']
    if earlier:
        rows=[r for r in rows if int(r[2])>=481 and int(hashlib.sha256(('holdout-01/'+r[0]).encode()).hexdigest(),16)%3==0]
    with concurrent.futures.ThreadPoolExecutor(4) as pool:
        list(pool.map(extract,rows))
    print(len(list(destination.glob('*.json'))),'observations')
