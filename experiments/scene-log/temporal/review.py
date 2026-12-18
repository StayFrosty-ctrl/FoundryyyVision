"""Send selected TCN windows to the local Ollama vision model, without labels."""
import argparse
import json
import math
from pathlib import Path
import sys

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import engine


def crop_sheet(cap,hit):
    t,x,y,scale = (float(hit[k]) for k in ('t','x','y','scale'))
    if not (math.isfinite(t) and t>=0 and 0<=x<=1 and 0<=y<=1 and 0<scale<=3):
        raise ValueError('Invalid event coordinates')
    views=[]
    for offset in (-.9,-.35,.15,.75):
        if not cap.set(cv2.CAP_PROP_POS_MSEC,1000*max(0,t+offset)):
            raise ValueError('Seek failed')
        ok,frame=cap.read()
        if not ok:
            raise ValueError('Video unavailable at event time')
        h,w=frame.shape[:2]
        ch=min(h,max(1,int(scale*h*1.65)))
        cw=min(w,max(1,int(ch*engine.W/engine.H)))
        left=int(np.clip(x*w-cw/2,0,w-cw))
        top=int(np.clip(y*h-ch/2,0,h-ch))
        roi=frame[top:top+ch,left:left+cw]
        ratio=min(engine.W/cw,engine.H/ch)
        image=np.zeros((engine.H,engine.W,3),np.uint8)
        small=cv2.resize(roi,(max(1,int(cw*ratio)),max(1,int(ch*ratio))))
        image[:small.shape[0],:small.shape[1]]=small[:,:,::-1]
        views.append((0,image))
    return engine.sheet(views)[1]


def select(report, minimum, pixel_report=None):
    if not 0<=minimum<=1:
        raise ValueError('Choose a score between 0 and 1')
    if pixel_report is None:
        hits=report['findings']['neural']
    else:
        # Only accept pixel results linked to a candidate from this scan.
        candidates=report['findings']['candidates']
        hits=[]
        for line in pixel_report.read_text().splitlines():
            row=json.loads(line)
            hit=row['candidate']
            if hit not in candidates:
                raise ValueError('Pixel result from a different scan')
            t=hit.get('t',(hit['start']+hit['end'])/2)
            hits.append(dict(hit,t=t,score=row['handshake_score'],score_source='VideoMAE'))
    return sorted((h for h in hits if minimum<=h['score']<=1),key=lambda e:-e['score'])


def main():
    p=argparse.ArgumentParser()
    p.add_argument('video',type=Path)
    p.add_argument('report',type=Path)
    p.add_argument('--limit',type=int,default=1)
    p.add_argument('--minimum',type=float,default=0)
    p.add_argument('--pixel-report',type=Path)
    args=p.parse_args()
    if not args.video.is_file():
        p.error('Supply a local video file')
    report=json.loads(args.report.read_text())
    hits=select(report,args.minimum,args.pixel_report)
    cap=cv2.VideoCapture(str(args.video.resolve()))
    try:
        for hit in hits[:max(0,args.limit)]:
            result={'candidate':hit,'verified':False}
            try:
                events=engine.describe(crop_sheet(cap,hit))
                result['suggestions']=[]
                for event in events:
                    if event not in result['suggestions']:
                        result['suggestions'].append(event)
            except Exception as exc:
                result['error']=str(exc)
            print(json.dumps(result),flush=True)
    finally:
        cap.release()


if __name__=='__main__':
    main()
