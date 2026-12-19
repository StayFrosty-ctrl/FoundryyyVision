# Interaction intelligence and validation

## Decision

Keep the existing detector, pose, gesture, route, object and Qwen evidence. Run the two new visual classifiers as independent comparisons. Do not let either dismiss an event or confirm a gesture. The optical-flow-only experiment stays offline. The previous frozen VideoMAE pair classifier still performs better overall than the new neural model, and the earlier adapter retains the best aggregate result of the models compared here.

The private dashboard now calculates both new visual models in a Web Worker from the saved sample embeddings. It prioritizes conflicting contact at 17.3 seconds and offers cropped stills one second before, at the event and one second after. It uses a fixed spatial crop around the proposal for all three stills, so a fast-moving subject may leave the crop. Unavailable context at the beginning or end is explicitly marked. This is a review interface, not a live cloud GPU service. New recordings require a connected worker for these classifiers.

## Results

The training material consisted of 20 continuous UT-Interaction recordings and 300 Oxford TV clips. Existing proposals supplied 223 UT windows. Six ambiguous evaluation windows were excluded. Five development folds used 109 UT and 180 Oxford examples. All 108 UT and 120 Oxford evaluation examples were excluded from fitting and configuration selection. UT sequences 1–10 were used for development, sequences 11–20 for testing. The Oxford split is by numbered clip and cannot guarantee separate shows. The 21 known campus proposals were excluded from both partitions. The test set has been used in earlier evaluations. These are comparisons on already localized clips, not end-to-end event recall or accuracy on a new site.

| Method | UT / 108 | Oxford / 120 | Total / 228 | Accuracy |
|---|---:|---:|---:|---:|
| Motion only, three views | 41 | 35 | 76 | 33.3% |
| New single-view linear reference | 74 | 87 | 161 | 70.6% |
| New multi-view linear model | 84 | 90 | 174 | 76.3% |
| New neural model, two seeds | 86 | 96 | 182 | 79.8% |
| Earlier frozen VideoMAE pair model | 94 | 90 | 184 | 80.7% |
| Earlier adapted VideoMAE | 89 | 98 | 187 | 82.0% |

The new neural model corrected 14 errors and introduced 16 errors relative to the earlier frozen VideoMAE pair model. It scored 28/36 on handshakes and 5/10 on punches. Pointing had only one example. Do not extrapolate from small classes. These top-label scores precede abstention. The linear model scored 174/228 with 45% image brightness, 173/228 under horizontal mirroring and 153/228 with a central occluder. These are paired stress tests of the same footage, not new observations.

A four-model conflict diagnostic asks whether fewer than three models agree with the original VideoMAE label. Using the earlier VideoMAE, V-JEPA 2 and joint heads plus the new neural model, it sent 39 windows to review. They contained 24 of the 44 original errors. The other 20 errors escaped this diagnostic. The full review queue also considers Qwen crop conflicts, track convergence, wrist proximity, pose changes, trajectory changes and object cues. There is no measured recall for that combined queue.

## What happened on the campus sample

The new run re-encoded the sample using the 21 previously generated machine proposals. The sample was never used as a target for fitting. YOLO, RTMPose and Qwen outputs are from the earlier full validation. The new neural classifier returned other on both 4.0 and 17.3 seconds. The multi-view linear model returned other at 4.0 and an unsupported, below-threshold hug at 17.3. Neither fixed the recognition error. The existing Qwen follow-up views and disagreement rule kept the second contact visible. The primary push label still conflicts with all three follow-up checks. The supervisor also surfaces the 6.5-second arm gesture, a 7.7-second reversal, another arm gesture at 10.1 and a 13.2-second close pass. It includes potentially redundant or false candidates at 3.6, 16.0 and 19.9. None establishes a push or exchange.

The 21 browser neural predictions matched all GPU top labels. The largest absolute difference in the two highest scores' margin was below 0.000001. This measures numerical consistency, not recognition accuracy.

## Tracking and review

A separate YOLO11n and ByteTrack replay covered 43 CAVIAR recordings at 5 Hz, including 12 additional recordings across two mall views. From 9,624 sampled frames we evaluated 15,606 walking or inactive person annotations meeting size filters. With a one-to-one IoU threshold of 0.5, matches rose from 11,303 to 11,351. Of 60 proposed gap boxes, 49 matched a person and 47 had matching identities at both endpoints as well. Some people may lack eligible annotations. This is not IDF1 or a unique person count. The optional display bridge only connects short internal gaps of the same ID, avoids cuts and competing boxes and marks estimates explicitly. It is disabled by default. It never supplies evidence to inference.

Use **Review queue** to inspect the stills, enter a decision and choose **Export reviews**. The export includes the session and video-hash-bound regression examples. Unclear decisions do not become labels. Run the following from experiments/scene-log.

```sh
node web/replay-reviews.cjs session.json next-scan.json
```

The replay checks one-to-one recovery within 0.5 seconds and a position tolerance relative to the size of the proposal. It checks whether a reviewed moment was retained or a dismissal repeated. It does not score the exact semantic label. A mismatch, a failed check, or an empty test set exits unsuccessfully. No automatic retraining or unattended spending is enabled.

## Reproduction

Use the private weights, environment and pinned source models described in README.md. Supply a disposable working directory with the checksum-verified UT 110912 workbook named ut.xls, UT archives 1.zip and 2.zip, tv.tgz, and the frozen Kinetics VideoMAE snapshot in kin/. Install xlrd. Set ROOT to experiments/scene-log. Do not share private weights or footage publicly. Verify licensing before use.

```sh
export PYTHONPATH="$ROOT/benchmark/lab:$ROOT/benchmark/research:$ROOT/benchmark"
cp "$ROOT/benchmark/research/contact-windows.json" .
python "$ROOT/benchmark/lab/interaction_data.py"
python "$ROOT/benchmark/lab/interaction_fit.py"
# Generate visual.npy for the train and test rows. No sample is needed.
python -c 'from interaction_encode import extract; from interaction_features import load; extract(load("kin"))'
python "$ROOT/benchmark/lab/interaction_fit.py" --video
python "$ROOT/benchmark/lab/interaction_stress.py"
```

The original run used CPU optical flow and a single RTX A5000. It evaluated 24 motion configurations, 96 visual or fusion configurations and six neural configurations with two seeds, across five folds for 660 development fits. These were small classifiers over frozen features. No YOLO, Qwen or VideoMAE backbone weights changed. The neural training script also expects sample-visual.npy for inference after the development selection. To regenerate it, use the same MP4 and hash-matched full GPU scan as the dashboard pack.

```sh
python - <<'PY'
from pathlib import Path
import json, numpy as np
from interaction_encode import visual
from interaction_views import clips
from interaction_features import load, digest
data = json.loads(Path("gpu-complete.json").read_text())
assert digest("sample.mp4") == data["video_sha256"]
rows = [{k:r[k] for k in ("t","x","y","scale")} for r in data["pairs"]["candidates"]]
Path("windows.json").write_text(json.dumps(dict(sha=data["video_sha256"],rows=rows)))
np.save("sample-visual.npy", visual(load("kin"),clips("sample.mp4",rows)))
PY
python "$ROOT/benchmark/lab/interaction_neural.py"
python "$ROOT/benchmark/lab/interaction_eval.py"
```

The evaluator recomputes the recorded experiments from benchmark/results/interaction and the earlier lab results. The release manifest pins the saved comparison checkpoints. Place neural.npz and multiview.npz alongside the previous weights for the full GPU bridge. The optional --holders flag also requires holding-head.npz and dinov2/ as described in GPU.md. The expanded bridge path was wired after the GPU run. Its joint execution with the optional holder model on new video remains unvalidated. The sample pack can be refreshed with interaction_pack.py after browser_pack.py using the matching recording, weights and projections. New models require a new release review.

Run camera_scan.py from benchmark/research on each directory in a verified CAVIAR input tree, then run continuity_eval.py with the tree and an output path. Camera results measure sampled observations from these videos only.

The RunPod balance changed from $8.8476180545 to $8.8284140045 during this round, approximately $0.0192. Cumulative measured cost is about $9.994 against the original $10 ceiling. No pods remained after termination. The managed browser preview relay failed. The private deployment, production worker calculations, simulated media controls and authenticated loopback replay were checked separately.
