"""Single-user scene index. Run from a trusted local machine."""
import json
import shutil
import sqlite3
import tempfile
import threading
import time
from contextlib import contextmanager
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlsplit, parse_qs

import engine
import fast
import learn
import os
MODEL = os.environ.get("SCENE_MODEL","qwen2.5vl:7b")
if "cloud" in MODEL.lower():
    raise ValueError("Choose a local model")

ROOT = Path(__file__).resolve().parent
DATA = ROOT / 'data'
PREVIEW = os.environ.get('CODEX_PREVIEW_HOST')
HOST = PREVIEW or '127.0.0.1:8770'
ORIGIN = ('https://' if PREVIEW else 'http://')+HOST
ALLOWED = {HOST}
if PREVIEW:
    ALLOWED.update({'127.0.0.1:3000','localhost:3000'})
scan_lock = threading.Lock()


@contextmanager
def db():
    conn = sqlite3.connect(DATA / 'scene.db', timeout=30)
    conn.row_factory = sqlite3.Row
    try:
        with conn:
            yield conn
    finally:
        conn.close()


def setup():
    DATA.mkdir(mode=0o700, exist_ok=True)
    with db() as c:
        c.executescript("""
        CREATE TABLE IF NOT EXISTS clips(
          id INTEGER PRIMARY KEY, name TEXT, camera TEXT, start REAL, state TEXT, progress REAL DEFAULT 0,
          UNIQUE(camera,start));
        CREATE TABLE IF NOT EXISTS windows(
          id INTEGER PRIMARY KEY, clip INTEGER, times TEXT, jpg BLOB, tags TEXT, features TEXT, model TEXT, revised TEXT, state TEXT, events TEXT DEFAULT '[]');
        CREATE TABLE IF NOT EXISTS priority(weights TEXT, samples INTEGER);
        UPDATE clips SET state='Interrupted' WHERE state='Scanning';
        UPDATE windows SET state='Queued' WHERE state='Analyzing';
        """)


        if 'boxes' not in {r[1] for r in c.execute('PRAGMA table_info(windows)')}:
            c.execute("ALTER TABLE windows ADD COLUMN boxes TEXT DEFAULT '[]'")


def scan(path, clip, temporary=True):
    def progress(t):
        with db() as c:
            c.execute('UPDATE clips SET progress=? WHERE id=?', (t, clip))
    try:
        detect = fast.tags(with_boxes=True)
        for times, jpeg in engine.windows(engine.frames(path), progress):
            tags,boxes = detect(jpeg)
            with db() as c:
                c.execute("INSERT INTO windows(clip,times,jpg,tags,boxes,features,state) VALUES(?,?,?,?,?,?,'Queued')",
                          (clip, json.dumps(times), jpeg, json.dumps(tags),json.dumps(boxes),json.dumps(learn.features(jpeg,tags))))
        state = 'Indexed'
    except Exception as e:
        print('Scan error', e)
        state = 'Decode error'
    finally:
        if temporary:
            path.unlink(missing_ok=True)
        scan_lock.release()
    with db() as c:
        c.execute('UPDATE clips SET state=? WHERE id=?', (state, clip))


def label_one():
    with db() as c:
        row = c.execute("SELECT id,jpg FROM windows WHERE state='Queued' ORDER BY id LIMIT 1").fetchone()
        if not row:
            return False
        c.execute("UPDATE windows SET state='Analyzing' WHERE id=?", (row['id'],))
    try:
        events = engine.describe(row['jpg'],MODEL)
        state = 'Suggested' if events else 'Filtered'
    except Exception as e:
        print('Local model error', e)
        state, events = 'Model error', []
    with db() as c:
        c.execute("UPDATE windows SET events=?,model=?,state=? WHERE id=? AND state='Analyzing'",
                  (json.dumps(events), MODEL, state, row['id']))
    return True


def worker():
    while True:
        if not label_one():
            time.sleep(1)


def review(c, data):
    i = int(data['id'])
    if data['state'] == 'Queued':
        c.execute("UPDATE windows SET state='Queued' WHERE id=? AND state='Model error'", (i,))
        return
    state = data['state']
    if state not in ('Confirmed','Dismissed'):
        raise ValueError()
    events = data['events']
    if not isinstance(events, list) or len(events)>8 or (not events and state=='Confirmed'):
        raise ValueError()
    for e in events:
        if not isinstance(e,dict) or any(not isinstance(e.get(key,''),str)
                                         for key in ('asset','color','from','to')):
            raise ValueError()
        if (e['object'] not in engine.OBJECTS or e['action'] not in engine.ACTIONS
                or e['direction'] not in engine.MOTION or not isinstance(e['detail'], str)):
            raise ValueError()
    c.execute("UPDATE windows SET state=?,revised=? WHERE id=?",
              (state,json.dumps(events),i))


class App(BaseHTTPRequestHandler):
    def reply(self, data, status=200, mime='application/json'):
        if not isinstance(data, bytes):
            data = json.dumps(data).encode()
        self.send_response(status)
        self.send_header('Content-Type', mime)
        self.send_header('Content-Length', str(len(data)))
        self.send_header('Cache-Control', 'no-store')
        self.send_header('X-Frame-Options', 'DENY')
        self.send_header('Content-Security-Policy', "default-src 'self'; style-src 'unsafe-inline'; script-src 'self' 'unsafe-inline'; object-src 'none'")
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self):
        if self.headers.get('Host') not in ALLOWED:
            return self.send_error(403)
        if self.path == '/history.js':
            return self.reply((ROOT / 'history.js').read_bytes(), 200, 'text/javascript')
        if self.path == '/':
            return self.reply((ROOT / 'dashboard.html').read_bytes(),200,'text/html; charset=utf-8')
        if self.path == '/review':
            return self.reply((ROOT / 'index.html').read_bytes(), 200, 'text/html; charset=utf-8')
        with db() as c:
            if self.path == '/index':
                clips = [dict(r) for r in c.execute('SELECT * FROM clips ORDER BY start DESC')]
                rows = [dict(r) for r in c.execute('SELECT id,clip,times,tags,state,events,model,revised,features FROM windows ORDER BY id DESC')]
                trained = c.execute('SELECT * FROM priority').fetchone()
                weights = json.loads(trained['weights']) if trained else []
                for r in rows:
                    r['rank'] = sum(x*y for x,y in zip(weights,json.loads(r.pop('features'))))
                return self.reply(dict(clips=clips, rows=rows, model=MODEL, preview=bool(PREVIEW),
                    samples=trained['samples'] if trained else 0, objects=engine.OBJECTS,
                    actions=engine.ACTIONS,directions=engine.MOTION))
            if self.path.startswith('/boxes/'):
                row = c.execute('SELECT boxes FROM windows WHERE id=?',(self.path[7:],)).fetchone()
                if row:
                    return self.reply(json.loads(row[0]))
            if self.path.startswith('/image/'):
                row = c.execute('SELECT jpg FROM windows WHERE id=?', (self.path[7:],)).fetchone()
                if row:
                    return self.reply(row[0], 200, 'image/jpeg')
        self.send_error(404)

    def do_POST(self):
        if self.headers.get('Origin') != ORIGIN or self.headers.get('Host') not in ALLOWED:
            return self.send_error(403)
        try:
            size = int(self.headers['Content-Length'])
            if self.path in ('/train','/disable'):
                with db() as c:
                    c.execute('DELETE FROM priority')
                    if self.path=='/train':
                        rows=c.execute("SELECT state,features FROM windows WHERE state IN ('Confirmed','Dismissed')").fetchall()
                        try:
                            weights = learn.fit(rows)
                        except ValueError as e:
                            c.rollback()
                            return self.reply({'error':str(e)},400)
                        c.execute('INSERT INTO priority VALUES(?,?)',(json.dumps(weights),len(rows)))
                return self.reply({})
            if self.path == '/review' and 0 < size < 32000:
                with db() as c:
                    review(c, json.loads(self.rfile.read(size)))
                return self.reply({})
            url = urlsplit(self.path)
            if url.path != '/scan' or size <= 0:
                return self.send_error(400)
            q = parse_qs(url.query)
            info = (q['name'][0][:150], q['camera'][0].strip()[:60], float(q['start'][0]))
            if not info[1] or not -2208988800 <= info[2] < 4102444800:
                raise ValueError()
            if size + 256*1024**2 > shutil.disk_usage(DATA).free:
                return self.reply({'error': 'Insufficient local disk space for temporary copy.'}, 413)
            if not scan_lock.acquire(False):
                return self.reply({'error': 'Wait for the current scan to finish.'}, 409)
            path = None
            try:
                with tempfile.NamedTemporaryFile(dir=DATA, delete=False, suffix='.upload') as f:
                    path = Path(f.name)
                    while size:
                        chunk = self.rfile.read(min(size, 1024**2))
                        if not chunk:
                            raise ValueError()
                        f.write(chunk)
                        size -= len(chunk)
                with db() as c:
                    i = c.execute("INSERT INTO clips(name,camera,start,state) VALUES(?,?,?,'Scanning')", info).lastrowid
                threading.Thread(target=scan, args=(path, i), daemon=True).start()
            except Exception:
                if path:
                    path.unlink(missing_ok=True)
                scan_lock.release()
                raise
            return self.reply({'id': i})
        except sqlite3.IntegrityError:
            self.reply({'error':'Camera and start time already indexed.'}, 409)
        except (TypeError, ValueError, KeyError, OSError):
            self.reply({'error':'Check the recording, start time and available storage.'}, 400)


if __name__ == '__main__':
    server = ThreadingHTTPServer(('0.0.0.0',3000) if PREVIEW else ('127.0.0.1',8770), App)
    setup()
    for leftover in DATA.glob('*.upload'):
        leftover.unlink()
    threading.Thread(target=worker, daemon=True).start()
    print('Open '+ORIGIN)
    server.serve_forever()
