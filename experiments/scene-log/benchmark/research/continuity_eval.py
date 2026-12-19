"""Compare actual playback positions with independent CAVIAR labels at 5 Hz."""
from collections import Counter
from pathlib import Path
import argparse
import json
import subprocess
from camera_eval import labels, match
from proposals import propose
from camera_scan import digest


def replay(path):
    data = json.loads(path.read_text())
    if data["sha"] != digest(path.with_suffix(".mpg")):
        raise ValueError("Changed source")
    gt = labels(path.with_suffix(".xml"))
    inputs = [(i/25, [b+[None] for b in rows]) for i, rows in data["frames"]]
    frames = []
    propose(dict(frames=inputs,width=384,height=288), cadence=.2, dense=True, linked=frames)
    cache = [{b["trackId"]:[b[k] for k in ("x","y","x2","y2")] for b in f["boxes"]}
             for f in frames]
    code = "console.log(JSON.stringify(require('./web/continuity')(JSON.parse(require('fs').readFileSync(0)),.2)))"
    stitched = json.loads(subprocess.run(["node", "-e", code], text=True, input=json.dumps(frames),
                            cwd=Path(__file__).resolve().parents[2],capture_output=True,check=True).stdout)
    counts = Counter()
    truth_links = [match(gt.get(index,{}), before) for (index,_),before in zip(data["frames"],cache,strict=True)]
    for i, ((index,_), before, after) in enumerate(zip(data["frames"], cache, stitched, strict=True)):
        truth = gt.get(index,{})
        actual = truth_links[i]
        boxes = {b['trackId']:[b[k] for k in ("x","y","x2","y2")] for b in after['boxes']}
        filled = match(truth,boxes)
        extra = boxes.keys()-before.keys()
        for person, track in filled.items():
            if track not in extra:
                continue
            prior = next((j for j in range(i-1,-1,-1) if track in cache[j]),None)
            later = next((j for j in range(i+1,len(cache)) if track in cache[j]),None)
            if prior is not None and later is not None and truth_links[prior].get(person)==track==truth_links[later].get(person):
                counts["verified_continuity"] += 1
        counts.update(frames=1, annotated=len(truth), original=len(actual), enhanced=len(filled),
                      added=len(extra), matched=sum(k in extra for k in filled.values()))
    return counts


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("cameras", type=Path)
    p.add_argument("output", type=Path)
    args = p.parse_args()
    results = {}
    for path in sorted(args.cameras.rglob("*.boxes")):
        name = str(path.relative_to(args.cameras))
        results[name] = replay(path)
        print(name, results[name]["added"], results[name]["matched"], flush=True)
    args.output.write_text(json.dumps(results, indent=2))
