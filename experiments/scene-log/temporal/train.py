"""Small five-sample TCN. NumPy training, portable browser inference."""
import argparse
import json
from pathlib import Path
import numpy as np

CLASSES = ['return', 'approach', 'separation']


def simulate(n, rng):
    # Coordinates in units of person height. Each row is a tracked person.
    t = np.arange(-2, 3)[None, :]
    def rand(a,b):
        return rng.uniform(a,b,(n,1))
    def vector():
        angle = rand(-np.pi,np.pi)
        return np.stack([np.cos(angle),np.sin(angle)],axis=-1)
    mode = rng.integers(0, 9, (n,1))
    speed = rand(.13,.49)
    phase = rand(-.55,.55)
    direction = vector()
    line = (speed*t)[...,None]*direction
    pivot = np.abs(t-phase)[...,None]*speed[...,None]*direction
    actor = np.where((mode==1)[...,None],pivot,line)
    actor += (rand(-.06,.06)*t)[...,None]*vector()
    actor = np.where((mode==4)[...,None],actor*.06,actor)
    actor = np.where((mode==5)[...,None],np.minimum(t,0)[...,None]*speed[...,None]*direction,actor)
    # Two nearby people. Positives move toward a pair, or past one person.
    a = rand(.5,2.6)[...,None]*vector()+(rand(-.25,.25)*t)[...,None]*vector()
    b = rand(.7,2.6)[...,None]*vector()+(rand(-.25,.25)*t)[...,None]*vector()
    group = rand(.25,.52)[...,None]*direction
    offset = rand(.12,.32)[...,None]*vector()
    a = np.where((mode==2)[...,None],group-offset,a)
    b = np.where((mode==2)[...,None],group+offset,b)
    a = np.where((mode==3)[...,None],-line*rand(.5,1.4)[...,None]+rand(.08,.38)[...,None]*vector(),a)
    # Negative controls include people walking together, approaching a
    # single person, and leaving a pair.
    a = np.where((mode==6)[...,None],line+offset,a)
    a = np.where((mode==7)[...,None],group,a)
    a = np.where((mode==8)[...,None],-group-offset,a)
    b = np.where((mode==8)[...,None],-group+offset,b)
    actor += rng.normal(size=actor.shape)*rand(.008,.055)[...,None]
    distances = []
    for other in (a,b):
        d = np.linalg.norm(actor-other,axis=2)
        d += rng.normal(0,.04,d.shape)
        d[rng.random(d.shape)<.055] = 2
        distances.append(np.clip(d,0,2))
    near = np.sort(np.stack(distances,axis=-1),axis=2)
    x = np.concatenate([(actor-actor[:,2:3]).clip(-2,2),near],axis=2)
    y = (mode==np.arange(1,4)).astype(float)
    return x,y


def windows(x):
    return np.concatenate([x[:,i:i+x.shape[1]-2] for i in range(3)],axis=2)


def predict(x,params):
    w,b,v,c = params
    a = windows(x)
    h = np.maximum(a@w+b,0)
    z = h.reshape(len(x),-1)
    logits = z@v+c
    return 1/(1+np.exp(-np.clip(logits,-40,40))),a,z


def train(extra,output):
    rng = np.random.default_rng(7531)
    x,y = simulate(27000,rng)
    val,truth = simulate(4500,rng)
    masks = np.ones_like(y)
    if extra:
        examples = json.loads(Path(extra).read_text())
        for item in examples:
            row = np.asarray(item['input'],dtype=float)
            if row.shape!=(5,4) or not np.isfinite(row).all() or abs(row).max()>2:
                raise ValueError('Invalid training example')
            target = np.zeros(3)
            mask = np.zeros(3)
            k = CLASSES.index(item['kind'])
            mask[k] = 1
            target[k] = int(item['confirmed'])
            # Mirror across both axes. Only train the explicitly reviewed class.
            aug = np.repeat(row[None],64,axis=0)
            aug[:,:,:2] *= rng.choice([-1,1],(64,1,2))
            aug += rng.normal(0,.017,aug.shape)
            x = np.concatenate([x,aug])
            y = np.concatenate([y,np.tile(target,(64,1))])
            masks = np.concatenate([masks,np.tile(mask,(64,1))])
    params = [rng.normal(0,.28,(12,32)),np.zeros(32),rng.normal(0,.13,(96,3)),np.zeros(3)]
    m = [np.zeros_like(p) for p in params]
    v = [p.copy() for p in m]
    step = 0
    for _ in range(26):
        for idx in np.array_split(rng.permutation(len(x)),110):
            step += 1
            probs,a,z = predict(x[idx],params)
            g = (probs-y[idx])*masks[idx]/len(idx)
            dh = ((g@params[2].T)*(z>0)).reshape(-1,32)
            grads = [a.reshape(-1,12).T@dh,dh.sum(0),z.T@g,g.sum(0)]
            for j,(p,d) in enumerate(zip(params,grads)):
                m[j] = .9*m[j]+.1*d
                v[j] = .999*v[j]+.001*d*d
                p -= .004*m[j]/(1-.9**step)/(np.sqrt(v[j]/(1-.999**step))+1e-8)
    scores = predict(val,params)[0]
    thresholds = []
    for i,label in enumerate(CLASSES):
        def stats(th):
            guesses = scores[:,i]>=th
            hits = sum(truth[guesses,i])
            return hits/max(1,guesses.sum()), hits/truth[:,i].sum()
        def f1(th):
            p,r = stats(th)
            return 2*p*r/max(p+r,1e-8)
        th = max([i/100 for i in range(30,96,5)],key=f1)
        thresholds.append(th)
        print(label,th,'synthetic precision/recall',*[round(float(k),3) for k in stats(th)])
    data = dict(version=1,classes=CLASSES,thresholds=thresholds,
                reviews=len(examples) if extra else 0,
                params=[p.round(7).tolist() for p in params])
    Path(output).write_text(json.dumps(data,separators=(',',':'),allow_nan=False)+'\n')


if __name__=='__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('output')
    parser.add_argument('--examples')
    args = parser.parse_args()
    train(args.examples,args.output)
