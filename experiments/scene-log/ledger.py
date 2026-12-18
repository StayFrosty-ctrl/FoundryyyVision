"""Local-only encrypted event ledger and resumable fixed-rate video indexer."""
import argparse
import hashlib
import hmac
import json
import math
import os
from pathlib import Path
import sqlite3
import subprocess
import time

from cryptography.hazmat.primitives.ciphers.aead import AESGCM

ROOT = Path(__file__).resolve().parent


def digest(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


class Ledger:
    def __init__(self, directory):
        directory = directory.resolve()
        if directory.is_relative_to(ROOT / 'web'):
            raise ValueError('Keep the ledger outside the served directory')
        directory.mkdir(mode=0o700, parents=True, exist_ok=True)
        if directory.stat().st_mode & 0o077:
            raise PermissionError('Ledger directory must be private (0700)')
        self.key = bytes.fromhex(os.environ['SCENE_KEY'])
        if len(self.key) != 32:
            raise ValueError('Use a random 32 byte hex key')
        self.cipher = AESGCM(self.key)
        self.db = sqlite3.connect(directory/'events.db', timeout=30)
        self.db.execute('PRAGMA secure_delete=ON')
        self.db.execute('CREATE TABLE IF NOT EXISTS events(id BLOB PRIMARY KEY, video BLOB, expiry INTEGER, content BLOB)')
        self.db.execute('CREATE INDEX IF NOT EXISTS by_video ON events(video)')
        with self.db:
            self.db.execute('DELETE FROM events WHERE expiry<=?', (int(time.time()),))

    def tag(self, text):
        return hmac.digest(self.key, text.encode(), 'sha256')

    def put(self, video, source, kind, t, payload, key=None):
        if len(video) != 64 or bytes.fromhex(video).hex() != video or not math.isfinite(t) or t < 0:
            raise ValueError('Bad video hash or timestamp')
        body = json.dumps(dict(video_sha256=video, source=source, kind=kind, t=t,
                               payload=payload), sort_keys=True, allow_nan=False)
        uid = self.tag(body if key is None else video+'|'+key)
        expiry = int(time.time())+86400*30
        nonce = os.urandom(12)
        data = nonce+self.cipher.encrypt(nonce, body.encode(), uid+str(expiry).encode())
        self.db.execute('INSERT OR REPLACE INTO events VALUES(?,?,?,?)',
                        (uid, self.tag(video), expiry, data))

    def exists(self, video, key):
        return bool(self.db.execute('SELECT 1 FROM events WHERE id=? AND expiry>?',
                    (self.tag(video+'|'+key), time.time())).fetchone())

    def rows(self, video):
        for uid, expiry, data in self.db.execute('SELECT id,expiry,content FROM events WHERE video=? AND expiry>?',
                                                 (self.tag(video), time.time())):
            yield json.loads(self.cipher.decrypt(data[:12], data[12:], uid+str(expiry).encode()))


def ingest(store, video, report):
    if report['video_sha256'] != video:
        raise ValueError('Export belongs to a different video')
    with store.db:
        if report.get('schema') == 'pair-review-v1':
            for field,kind in [('candidates','interactionReview'),('transfers','transferReview'),('gestures','gestureReview')]:
                for event in report.get(field,[]):
                    t=float(event['t'])
                    if not 0 <= t <= float(report['duration']):
                        raise ValueError('Invalid event timestamp')
                    store.put(video,'gpu',kind,t,dict(event,verified=False))
            return
        for field in ['events', 'promptRows', 'reviews', 'armCandidates', 'evidence', 'candidates','pairReview','gestures']:
            source = report['findings'] if field in ('evidence', 'candidates','pairReview','gestures') else report
            for row in source.get(field, []):
                kind = 'correction' if field == 'reviews' else row.get('kind') or field
                store.put(video, 'browser', kind, float(row.get('t', row.get('start', 0))), row)


CLIP = {'vision_model_quantized.onnx':'583fd1110a514667812fee7d684952aaf82a99b959760c8d7dca7e0ab9839299',
        'text_model_quantized.onnx':'73baab855d406190da9faa498cfedf65f15cf309f4cc7385b7b032e6d08e5c3a',
        'tokenizer.json':'f7f3b7af117d467b58374797691a6438d3e6b9e9cef800dfd5dced7f697a90cd'}


def encode(directory, query=None):
    import numpy as np
    import onnxruntime as ort
    import cv2
    name = ('text' if query else 'vision')+'_model_quantized.onnx'
    def verified(filename):
        path = directory/filename
        if digest(path) != CLIP[filename]:
            raise ValueError('Unexpected '+filename)
        return str(path)
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 2
    net = ort.InferenceSession(verified(name), opts, providers=['CPUExecutionProvider'])
    def unit(key, data):
        vector = net.run(None, {key:data})[0][0]
        return (vector / max(np.linalg.norm(vector), 1e-10)).tolist()
    if query:
        from tokenizers import Tokenizer
        tokenizer = Tokenizer.from_file(verified('tokenizer.json'))
        tokenizer.enable_truncation(max_length=77)
        return unit('input_ids', np.array([tokenizer.encode(query).ids], dtype=np.int64))
    def image(frame):
        h, w = frame.shape[:2]
        side = min(h,w)
        x, y = (w-side)//2, (h-side)//2
        rgb = cv2.resize(frame[y:y+side,x:x+side], (224,224), interpolation=cv2.INTER_CUBIC)[:,:,::-1]
        pixels = (rgb/255.-[.48145466,.4578275,.40821073])/[.26862954,.26130258,.27577711]
        return unit('pixel_values', pixels.transpose(2,0,1)[None].astype(np.float32))
    return image


def scan(store, video, path, clip=None, seconds=30):
    import cv2
    from benchmark.people import load, people
    cap = cv2.VideoCapture(str(path.resolve()))
    fps, count = cap.get(cv2.CAP_PROP_FPS), int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    if fps < 2 or count <= 0:
        raise ValueError('Expected seekable fixed-rate footage at >=2 fps')
    net = image = None
    completed = 0
    try:
        for start in range(0, math.ceil(count/fps), seconds):
            key = f'scan-v1/{seconds}/{start}/{bool(clip)}'
            if store.exists(video, key):
                continue
            if net is None:
                net = load()
                image = encode(clip) if clip else None
            first = max(0,start-2)
            index = round(first*fps)
            if not cap.set(cv2.CAP_PROP_POS_FRAMES,index) or abs(cap.get(cv2.CAP_PROP_POS_FRAMES)-index)>1:
                raise ValueError('Could not seek')
            frames, vectors = [], []
            for tick in range(first*2, (start+seconds+2)*2):
                t = tick*.5+.25
                target = round(t*fps)
                if target >= count:
                    break
                while index <= target:
                    if not cap.grab():
                        raise ValueError('Interrupted decode')
                    index += 1
                ok, frame = cap.retrieve()
                if not ok:
                    raise ValueError('Missing frame')
                boxes = people(net, frame, .22)
                frames.append(dict(t=t, boxes=[b for b in boxes if b['score']>=.45],
                                   support=[b for b in boxes if b['score']<.45]))
                if image and start <= t < start+seconds and tick%4==0:
                    vectors.append((t,image(frame)))
            result = subprocess.run(['node','batch.cjs'], cwd=ROOT, text=True, check=True,
                                    input=json.dumps(frames), capture_output=True)
            with store.db:
                for event in json.loads(result.stdout):
                    t = event['t']
                    if start <= t < start+seconds:
                        store.put(video,'batch',event['kind'],t,event)
                for t, vector in vectors:
                    store.put(video,'clip-b32','embedding',t,vector,'clip/'+str(t))
                store.put(video,'batch','checkpoint',start,{'samples':len(frames)},key)
            completed += 1
    finally:
        cap.release()
    return completed


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('video', type=Path)
    parser.add_argument('--directory', type=Path, default=Path.home()/'.scene-log')
    parser.add_argument('--ingest', type=Path)
    parser.add_argument('--scan', action='store_true')
    parser.add_argument('--clip', type=Path)
    parser.add_argument('--query')
    parser.add_argument('--list', action='store_true')
    parser.add_argument('--prepare', type=Path)
    parser.add_argument('--results', type=Path)
    args = parser.parse_args()
    video = digest(args.video)
    store = Ledger(args.directory)
    if args.ingest:
        ingest(store, video, json.loads(args.ingest.read_text()))
    if args.scan:
        print('Chunks committed', scan(store, video, args.video, args.clip))
    if args.query:
        if not args.clip:
            parser.error('Specify --clip directory')
        vector = encode(args.clip, args.query)
        matches = [(sum(a*b for a,b in zip(vector,r['payload'],strict=True)),r['t'])
                   for r in store.rows(video) if r['kind']=='embedding' and r['source']=='clip-b32']
        print('Cosine similarity, seconds', sorted(matches,reverse=True)[:10])
    if args.prepare or args.results:
        from judge import prepare, collect
        if args.prepare:
            prepare(store,video,args.video,args.prepare)
        if args.results:
            collect(store,video,args.results)
    if args.list:
        for row in store.rows(video):
            if row['kind']!='embedding':
                print(json.dumps(row))


if __name__=='__main__':
    main()
