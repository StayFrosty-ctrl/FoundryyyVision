"""Optional CPU-only, experimental inference for one pinned VideoMAE checkpoint."""
import argparse
import hashlib
import json
from pathlib import Path

import cv2
import numpy as np

SHA256 = '065cfde56f97671da4d196e1a3a6d3cf9304dcad92eb671e3632a6c6cdd04f73'


def tensors(path):
    # Only parse the exact known safetensors file. Never deserialize Python objects.
    with path.open('rb') as f:
        if hashlib.file_digest(f,'sha256').hexdigest()!=SHA256:
            raise ValueError('Unexpected checkpoint')
        f.seek(0)
        size=int.from_bytes(f.read(8),'little')
        header=json.loads(f.read(size))
    raw=np.memmap(path,mode='r',dtype='uint8')
    return {name:np.ndarray(spec['shape'],dtype='<f4',buffer=raw,
                            offset=8+size+spec['data_offsets'][0])
            for name,spec in header.items() if name!='__metadata__'}


def softmax(x):
    e=np.exp(x-x.max(axis=-1,keepdims=True))
    return e/e.sum(axis=-1,keepdims=True)


def classify(rgb,weights):
    def norm(x,key):
        delta=x-x.mean(axis=-1,keepdims=True)
        return delta/np.sqrt((delta*delta).mean(axis=-1,keepdims=True)+1e-12)*weights[key+'.weight']+weights[key+'.bias']

    def dense(x,key):
        return x@weights[key+'.weight'].T+weights[key+'.bias']

    x=rgb.astype(np.float32)/255
    x=(x-np.float32([.485,.456,.406]))/np.float32([.229,.224,.225])
    patches=x.reshape(8,2,14,16,14,16,3).transpose(0,2,4,6,1,3,5).reshape(1568,-1)
    key='videomae.embeddings.patch_embeddings.projection'
    x=patches@weights[key+'.weight'].reshape(768,-1).T+weights[key+'.bias']
    angles=np.arange(1568)[:,None]/10000**(np.arange(384)/384)
    x[:,0::2]+=np.sin(angles)
    x[:,1::2]+=np.cos(angles)
    for i in range(12):
        prefix=f'videomae.encoder.layer.{i}.'
        a=norm(x,prefix+'layernorm_before')
        att=prefix+'attention.attention.'
        def heads(name,bias=None):
            z=a@weights[att+name+'.weight'].T
            if bias:
                z+=weights[att+bias]
            return z.reshape(1568,12,64).transpose(1,0,2)
        q,k,v=heads('query','q_bias'),heads('key'),heads('value','v_bias')
        # Single-head batches keep peak temporary memory bounded.
        context=np.stack([softmax(q[j]@k[j].T/8)@v[j] for j in range(12)],axis=1)
        x+=dense(context.reshape(1568,768),prefix+'attention.output.dense')
        z=dense(norm(x,prefix+'layernorm_after'),prefix+'intermediate.dense')
        gelu=.5*z*(1+np.tanh(.79788456*(z+.044715*z*z*z)))
        x+=dense(gelu,prefix+'output.dense')
    return softmax(dense(norm(x.mean(0),'fc_norm'),'classifier'))


def sample(cap,hit):
    fps=cap.get(cv2.CAP_PROP_FPS)
    count=int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    if not fps>0 or count<16:
        raise ValueError('Insufficient frames')
    center=hit['t'] if 't' in hit else (hit['start']+hit['end'])/2
    span=min(count-1,max(15,round(2*fps)))
    start=max(0,min(count-span-1,round(center*fps)-span//2))
    targets=set(np.linspace(0,span,16).round().astype(int))
    if not cap.set(cv2.CAP_PROP_POS_FRAMES,start):
        raise ValueError('Seek failed')
    inputs=[]
    for j in range(span+1):
        ok,frame=cap.read()
        if not ok:
            raise ValueError('Decode failed')
        if j not in targets:
            continue
        h,w=frame.shape[:2]
        side=min(h,w,max(32,round(hit['scale']*h*1.8)))
        x=max(0,min(w-side,round(hit['x']*w)-side//2))
        y=max(0,min(h-side,round(hit['y']*h)-side//2))
        inputs.append(cv2.resize(frame[y:y+side,x:x+side],(224,224))[:,:,::-1])
    return np.stack(inputs)


def main():
    parser=argparse.ArgumentParser()
    for name in ('video','report','checkpoint','config'):
        parser.add_argument(name,type=Path)
    args=parser.parse_args()
    labels=json.loads(args.config.read_text())['id2label']
    if labels['288']!='shaking hands' or len(labels)!=400:
        parser.error('Expected Kinetics-400 label map')
    if not args.video.is_file():
        parser.error('Supply a local file')
    weights=tensors(args.checkpoint)
    cap=cv2.VideoCapture(str(args.video.resolve()))
    try:
        for hit in json.loads(args.report.read_text())['findings']['candidates']:
            p=classify(sample(cap,hit),weights)
            order=np.argsort(-p)
            print(json.dumps(dict(candidate=hit,top=[labels[str(i)] for i in order[:3]],
                                  handshake_rank=order.tolist().index(288)+1,
                                  handshake_score=float(p[288]),verified=False)),flush=True)
    finally:
        cap.release()


if __name__=='__main__':
    main()
