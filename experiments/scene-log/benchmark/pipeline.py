"""Time the actual CPU ledger and optional CUDA judge. Use public test videos only."""
import argparse
import contextlib
import json
import os
from pathlib import Path
import sys
import tempfile
from time import perf_counter

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import ledger
import judge


def measure(video, clip, model, output):
    import cv2
    cap = cv2.VideoCapture(str(video.resolve()))
    try:
        duration = cap.get(cv2.CAP_PROP_FRAME_COUNT)/cap.get(cv2.CAP_PROP_FPS)
    finally:
        cap.release()
    os.environ['SCENE_KEY'] = os.urandom(32).hex()
    with tempfile.TemporaryDirectory(dir=output) as directory:
        folder = Path(directory)
        start = perf_counter()
        store = ledger.Ledger(folder)
        with contextlib.closing(store.db):
            video_id = ledger.digest(video)
            chunks = ledger.scan(store, video_id, video, clip)
            scanned = perf_counter()
            clips = folder/'clips'
            judge.prepare(store, video_id, video, clips)
            prepared = perf_counter()
            count = len(list(clips.glob('*.mp4')))
            result = dict(video_sha256=video_id, video_seconds=duration,
                          scan_seconds=scanned-start, clip_index=bool(clip),
                          prepare_seconds=prepared-scanned, clips=count, chunks=chunks,
                          cuda=None)
            if model and count:
                metrics = {}
                responses = output/'suggestions.jsonl'
                with responses.open('x') as stream, contextlib.redirect_stdout(stream):
                    judge.run(clips, model, metrics=metrics)
                judge.collect(store,video_id,responses)
                actual = sum(r['kind']=='suggestion' for r in store.rows(video_id))
                if actual != count:
                    raise RuntimeError('Missing results')
                result['cuda'] = metrics
            elapsed = perf_counter()-start
            result.update(wall_seconds=elapsed, video_seconds_per_second=duration/elapsed)
            if ledger.scan(store,video_id,video,clip):
                raise RuntimeError('Unexpected repeated processing')
            result['resume_verified'] = True
            return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('video',type=Path)
    parser.add_argument('output',type=Path)
    parser.add_argument('--clip',type=Path,help='Directory with verified CLIP files')
    parser.add_argument('--model',type=Path,help='Local Qwen3-VL snapshot on a CUDA machine')
    args = parser.parse_args()
    args.output.mkdir(mode=0o700,exist_ok=False)
    report = measure(args.video,args.clip,args.model,args.output)
    body = json.dumps(report,indent=2)
    (args.output/'timings.json').write_text(body+'\n')
    print(body)
