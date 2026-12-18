import time
import sys
import numpy as np
import fast
import engine

rng = np.random.default_rng(5)
texture = rng.integers(0, 255, (126,224), dtype=np.uint8)
assert fast.change(texture, np.roll(texture, 3, axis=1)) == 'still'
assert fast.change(texture, texture[::-1].copy()) == 'cut'
fixed = np.zeros((252,448,3), np.uint8)
assert not list(engine.windows([fixed]*20))
moving = []
for i in range(10):
    frame = fixed.copy()
    frame[40:100,10*i:10*i+60] = 255
    moving.append(frame)
assert len(list(engine.windows([fixed]*4+moving+[moving[-1]]*6))) == 1
if len(sys.argv)>1:
    detect = fast.tags()
    start = time.monotonic()
    for times, data in engine.windows(engine.frames(sys.argv[1])):
        print(times, detect(data))
    print('Elapsed seconds', time.monotonic()-start)

import json
import learn
import app
import tempfile
from pathlib import Path

with tempfile.TemporaryDirectory() as folder:
    app.DATA = Path(folder)
    app.setup()
    with app.db() as c:
        for i in range(10):
            c.execute("INSERT INTO windows(id,features,state,events) VALUES(?,?,'Suggested','[]')",
                      (i, json.dumps([1,int(i>=5)])))
            event = dict(object='bin', action='moved', direction='unknown', detail='Bin moved')
            app.review(c,dict(id=i,state='Confirmed' if i>=5 else 'Dismissed',events=[event]))
        rows = c.execute('SELECT * FROM windows').fetchall()
        assert rows[9]['events']=='[]' and json.loads(rows[9]['revised'])==[event]
        weights=learn.fit(rows)
        assert weights[1]>0
        try:
            learn.fit(rows[:9])
            raise AssertionError('Minimum label check failed')
        except ValueError:
            pass
print('Checks passed')
