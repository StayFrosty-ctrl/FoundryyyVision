# Movement review pilot

The first 20 Testing_Normal videos in the UCF-Crime mirror manifest were sampled for up to 15 seconds each. The IDs were 003 006 010 014 015 018 019 024 025 027 033 034 041 042 048 050 051 056 059 063. The 594 samples represent 297 seconds. No clips are included here.

I inspected one-frame-per-second contact sheets before reading the flags and selected five approximate movement examples in motion-probes.json. Each row gives clip ID, category, seconds, normalized x and y, and a visual description. A match requires the same category within 1.5 seconds and 0.18 normalized image distance. These are single-reviewer spot checks, not exhaustive ground truth. The dashboard sample is excluded because it informed development.

| Version | Typed movement candidates | Probe matches |
| --- | ---: | ---: |
| 932050b, proximity only | 0 | 0/5 |
| Movement rules | 0 | 0/5 |

These counts exclude generic proximity. Precision is undefined. Three clips had no person detections. In 027, three of six samples around the selected turn had no person boxes. Improve detection continuity and tracking before training a sequence classifier. Treat these probes as development examples going forward. Hold out new cameras and annotate complete clips to estimate recall, precision and false flags per hour.

## Reproduce

From web, supply a directory of the selected 320×240 files named 003.mp4 etc. Use the public mirror at https://huggingface.co/datasets/mteb/ucf-crime/tree/main/videos/Testing_Normal and follow dataset terms. This tests offline detector outputs without the browser scene-cut signal.

```sh
for file in "$clips"/*.mp4; do
  ffmpeg -loglevel error -i "$file" -t 15 -vf fps=2,scale=416:312,pad=416:416:0:52 -pix_fmt rgba -f rawvideo - | node ../benchmark/motion-detect.cjs "$file"
done
git show 932050b:experiments/scene-log/web/summary.js > "$clips/baseline.cjs"
node ../benchmark/motion-score.cjs "$clips/baseline.cjs" "$clips"/*.mp4.json
node ../benchmark/motion-score.cjs "$PWD/summary.js" "$clips"/*.mp4.json
```

Review decisions are session-local. Export JSON before reset. Each explicit review contains nearby person detections within three seconds on either side when sampled. A dismissal rejects the proposed class only. Unreviewed events and missing samples are not negatives. Manual events are time labels without track assignment. The export is a starting point for annotation, not automatic training.
