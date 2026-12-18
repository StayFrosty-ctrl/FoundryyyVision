"""Local RTMPose-t arm evidence from video and sampled person boxes."""
import argparse
import hashlib
import json
import math
from pathlib import Path

import cv2
import numpy as np
import onnxruntime as ort

DIGEST = 'a6c2f6a3896a4d51131d14d7a80a3d08b50f559af5a58a45d5b098aef510a70f'


def load(path):
    with path.open('rb') as f:
        if hashlib.file_digest(f,'sha256').hexdigest()!=DIGEST:
            raise ValueError('Unexpected pose model')
    options=ort.SessionOptions()
    options.intra_op_num_threads=2
    return ort.InferenceSession(str(path),options,providers=['CPUExecutionProvider'])


def pose(model,frame,box):
    x,y,w,h=box
    size=max(h,w*4/3)*1.25
    scale=256/size
    transform=np.float32([[scale,0,96-x*scale],[0,scale,128-y*scale]])
    image=cv2.warpAffine(frame,transform,(192,256))
    image=(np.float32(image[:,:,::-1])-np.float32([123.675,116.28,103.53]))/np.float32([58.395,57.12,57.375])
    sx,sy=model.run(None,{model.get_inputs()[0].name:image.transpose(2,0,1)[None]})
    return np.stack([x+(sx[0].argmax(1)/2-96)/scale,y+(sy[0].argmax(1)/2-128)/scale,
                     np.minimum(sx[0].max(1),sy[0].max(1))],axis=1)


def observations(cap,frames,model,*,tracked=False,hz=8):
    fps=cap.get(cv2.CAP_PROP_FPS)
    if not fps>0 or not frames:
        raise ValueError('Expected a video and sampled boxes')
    i=0
    j=0
    while True:
        ok,frame=cap.read()
        if not ok:
            break
        t=i/fps
        i+=1
        if round(t*hz)==round((t-1/fps)*hz) and i>1:
            continue
        while j+1<len(frames) and abs(frames[j+1]['t']-t)<abs(frames[j]['t']-t):
            j+=1
        if abs(frames[j]['t']-t)>.26 or frames[j].get('cut'):
            continue
        height,width=frame.shape[:2]
        boxes=[((b['x']+b['x2'])*width/2,(b['y']+b['y2'])*height/2,
                (b['x2']-b['x'])*width,(b['y2']-b['y'])*height)
               for b in frames[j]['boxes'] if b['label']=='person']
        if tracked:
            ids=[b['trackId'] for b in frames[j]['boxes'] if b['label']=='person']
        cache={}
        for a,(x,y,w,h) in enumerate(boxes):
            for b in range(a+1,len(boxes)):
                u,v,r,s=boxes[b]
                size=min(s,h)
                if size<32 or max(s,h)>1.6*size or abs(v-y)>.45*size or not .14*size<abs(x-u)<1.2*size:
                    continue
                for k in (a,b):
                    if k not in cache:
                        cache[k]=pose(model,frame,boxes[k])
                left,right=(cache[a],cache[b]) if x<u else (cache[b],cache[a])
                if tracked:
                    pair=(ids[a],ids[b]) if x<u else (ids[b],ids[a])
                    yield t,width,height,size,left,right,pair
                else:
                    yield t,width,height,size,left,right


def evidence(size,left,right):
    shoulders=[p[5:7,:2].mean(axis=0) for p in (left,right)]
    gap=shoulders[1][0]-shoulders[0][0]
    if not .2*size<gap<1.15*size:
        return None
    reaches=[]
    for p,shoulder,direction in zip((left,right),shoulders,(1,-1)):
        hands=[]
        for wrist in p[9:11]:
            extension=direction*(wrist[0]-shoulder[0])/size
            if wrist[2]<.23 or not .03*size<wrist[1]-shoulder[1]<.36*size:
                continue
            if extension>.115 and extension<.48:
                hands.append(wrist[:2])
        reaches.append(hands)
    if not any(reaches):
        return None
    if any(np.linalg.norm(a-b)<.125*size for a in reaches[0] for b in reaches[1]):
        return 'wrists'
    return 'reach'


def analyze(cap,frames,model):
    events=[]
    cuts=[f["t"] for f in frames if f.get("cut")]
    for t,w,h,size,left,right in observations(cap,frames,model):
        kind=evidence(size,left,right)
        if not kind:
            continue
        x,y=(left[5:7,:2]+right[5:7,:2]).mean(axis=0)/2
        x,y=float(x/w),float((y+.15*size)/h)
        scale=size/h
        event=next((e for e in reversed(events) if 0<=t-e['end']<=.28 and not any(e["end"]<cut<=t for cut in cuts) and
                    math.hypot((e['x']-x)*w,(e['y']-y)*h)<.42*size),None)
        if event is None:
            event=dict(start=t,end=t,x=x,y=y,scale=scale,n=0,both=0,first_both=None,last_both=-1)
            events.append(event)
        if event['end']!=t or not event['n']:
            event['n']+=1
        if kind=='wrists' and t!=event['last_both']:
            if not event['both']:
                event['first_both']=t
            event['both']+=1
            event['last_both']=t
        event['end']=t
    output=[]
    for e in events:
        if e['n']<3 or e['end']-e['start']<.2:
            continue
        # Promote repeated wrist proximity only when a pair remains near
        # the same place before and after. Retain moving cases for audit.
        if e['both']>=2:
            middle=(e['first_both']+e['last_both'])/2
            centers=[]
            for frame in frames:
                if abs(frame['t']-middle)>.85 or frame.get('cut'):
                    continue
                points=[((b['x']+b['x2'])/2,(b['y']+b['y2'])/2) for b in frame['boxes'] if b['label']=='person']
                points.sort(key=lambda p:math.dist(p,(e['x'],e['y'])))
                if len(points)>=2 and math.dist(points[1],(e['x'],e['y']))<e['scale']*.65:
                    centers.append((frame['t'],np.mean(points[:2],axis=0)))
            e['steady']=bool(len(centers)>=2 and centers[-1][0]-centers[0][0]>=.95
                             and math.dist(centers[0][1],centers[-1][1])<.25*e['scale']
                             and not any(centers[0][0]<=cut<=centers[-1][0] for cut in cuts))
        del e['last_both'],e['first_both']
        e.update(kind='wrists' if e['both']>=2 else 'reach',source='RTMPose',t=(e['start']+e['end'])/2)
        output.append(e)
    return output


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    for name in ['video','detections','model']:
        parser.add_argument(name,type=Path)
    args=parser.parse_args()
    if not args.video.is_file():
        parser.error('Use a local video file')
    cap=cv2.VideoCapture(str(args.video.resolve()))
    try:
        raw=json.loads(args.detections.read_text())
        frames=raw if isinstance(raw,list) else raw['poseFrames']
        data=analyze(cap,frames,load(args.model))
        print(json.dumps(dict(arms=data,clip=args.video.name if isinstance(raw,list) else raw['clip'],
                              duration=cap.get(cv2.CAP_PROP_FRAME_COUNT)/cap.get(cv2.CAP_PROP_FPS)),indent=2))
    finally:
        cap.release()
