# Temporal motion pilot

NanoDet supplies person boxes. The browser samples at 2 Hz and evaluates five observations centered on each detection. This requires one second of future context. The default combines existing proximity and movement rules with a small trained temporal convolutional network (TCN). Only reviewed labels enter the summary from the neural queue. Scores rank suggestions and are not calibrated probabilities. Queries about turns, approaches or passes use the selected review source. The demo's handshake and paper descriptions are manual annotations.

Each observation contains relative x and y in units of person height, and distances to the nearest two other people of comparable size. Two valid width-three convolutions (32 ReLU channels then three sigmoid outputs, 707 parameters) cover the window. Distances above two are capped. The classifier receives no clip name, absolute position, time, image, review labels or rule events. Minimal neighbor presence checks and suppression of overlapping flags follow scoring.

The tracked mode uses short one-to-one assignments, motion prediction with a capped turn penalty, size consistency and one interior dropout. It resets across cuts and gaps. Local IDs are transient. Broader modes associate independently around each center and may reuse a person in crowded scenes. These are custom trackers, not OC-SORT. Neither guarantees identity continuity. Camera motion, occlusion and changing nearest neighbors can all cause false flags.

## Evaluation

Training used NumPy, Adam, seed 7531, 27,000 simulated paths and 4,500 separate synthetic validation paths for class thresholds. The base weights were frozen before testing real detections. Event classes and test cases were known during development. The second model retrained with 4 positive and 8 rejected campus examples, 64 noisy mirrored copies each, supervising only the reviewed class. One of 13 submitted labels failed association checks. No external clip was used in gradient updates. The campus sample is a regression fixture after feedback.

| Mode | Campus matches / 4 | Campus movement flags | External matches / 5 | External movement flags |
| --- | ---: | ---: | ---: | ---: |
| Rules | 4 | 5 | 0 | 0 |
| Base TCN | 4 | 24 | 2 | 59 |
| Reviewed TCN | 4 | 15 | 2 | 47 |
| Reviewed TCN with one-to-one tracking | 3 | 10 | 2 | 27 |
| Tracking plus rules | 4 | 11 | 2 | 27 |

Counts exclude generic proximity. Raw 20-second sample detections were used. Rounding cached demo coordinates changes some counts, including 25 base flags. The campus targets were a turn, two approaches and a close pass. None establishes hand contact or transfer. External matches were the turns in 041 and 063. Misses were the ladder turn in 027, the crossing in 024 and the approach in 042. In 027 three of six observations near the target were empty. Other misses had boxes and low scores. There is no identity ground truth to diagnose ID switches. These five probes in 297 seconds are incomplete labels. Unmatched flags are unadjudicated. The same probes informed tracker selection, so evaluate on new fully labeled cameras before any deployment claim.

## Reproduce from the scene-log directory

Install the scene-log Python requirements and use Node 22+ and FFmpeg. Keep review exports local. The training commands write new checkpoints, so use a clean checkout or different output names for experiments.

```sh
mkdir -p data/motion
node temporal/demo-reviews.cjs >data/motion/demo.json
node temporal/examples.cjs data/motion/demo.json >data/motion/examples.json
OPENBLAS_NUM_THREADS=1 python temporal/train.py temporal/base.json
OPENBLAS_NUM_THREADS=1 python temporal/train.py temporal/reviewed.json --examples data/motion/examples.json
node temporal/package.cjs
node temporal/test.cjs
node web/summary-test.cjs
```

Supply additional exported JSON files to examples.cjs to include explicit confirmations and class-specific dismissals. Unlocalized manual entries and ambiguous tracks are skipped. Decisions remain session-local until export. Repackage after retraining. The Site requires separate publication.

Prepare external detector outputs per [the pilot](../benchmark/MOTION.md). For the unrounded campus detections use the same runner without the 15-second limit.

```sh
(cd web && ffmpeg -loglevel error -i sample.mp4 -vf fps=2,scale=416:312,pad=416:416:0:52 -pix_fmt rgba -f rawvideo - | node ../benchmark/motion-detect.cjs ../data/motion/campus)
node temporal/eval.cjs temporal/base.json data/motion/campus.json "$clips"
node temporal/eval.cjs temporal/reviewed.json data/motion/campus.json "$clips"
node temporal/eval.cjs temporal/reviewed.json data/motion/campus.json "$clips" --associate
node temporal/diagnose.cjs "$clips"
```

## Optional local visual analysis

The static Site does not call Ollama. Use Export JSON after a scan. With the matching original local video and local qwen2.5vl:7b running, review.py selects model candidates by score, sends four cropped views per event without class hints, and prints unverified suggestions or an error per event. A high-scoring turn flag around 11.75 seconds produced descriptions of walking only in a real test. Repeated identical descriptions are collapsed. The original scene-log upload backend remains separate.

```sh
python temporal/review.py recording.mp4 scene-activity.json --limit 2
python temporal/action_clips.py recording.mp4 scene-activity.json data/action-clips
```

The second command creates silent 224×224 clips and an [MMAction2 VideoDataset](https://github.com/open-mmlab/mmaction2/blob/main/mmaction/datasets/video_dataset.py) annotation file from explicitly confirmed reviews. Verify crops and labels before use. A rejected turn is not a background label. Split by recording and camera before augmentation. Explicit background and handoff labels need separate manual annotation. Use a matching frame sampler for the exported short sequences, not the default long-clip stride. [X3D-S](https://github.com/open-mmlab/mmaction2/tree/main/configs/recognition/x3d) is a candidate for a future RGB comparison. Neither MMAction2 nor [PyTorch Geometric Temporal](https://github.com/benedekrozemberczki/pytorch_geometric_temporal) is a runtime dependency. Check checkpoint and dataset terms separately from code licenses.

## Optional VideoMAE experiment

The [Kinetics classifier](https://huggingface.co/MCG-NJU/videomae-base-finetuned-kinetics/tree/488eb9a0565f257b32866000305c8178965eb9f6) is marked **CC BY-NC 4.0**. Its weights are excluded from the repository and hosted Site. Use only where licensed. The pretraining checkpoint does not have an action head. The Kinetics label set includes shaking hands but has no general handoff label.

Use Python 3.11+ with the scene-log requirements. Supply model.safetensors and config.json from the linked revision in a local directory. The CPU experiment checks the exact SHA-256 and implements the forward pass in NumPy, using approximate GELU and square subject crops. It has not been parity-tested against Transformers. It samples 16 frames over roughly two seconds and ranks all 400 labels. Do not interpret the score as calibrated confidence.

```sh
mkdir -p data/motion
node temporal/sample-report.cjs >data/motion/candidates.json
OPENBLAS_NUM_THREADS=2 python temporal/video_probe.py web/sample.mp4 data/motion/candidates.json "$checkpoint/model.safetensors" "$checkpoint/config.json" >data/motion/actions.jsonl
python temporal/review.py web/sample.mp4 data/motion/candidates.json --pixel-report data/motion/actions.jsonl --minimum 0.5 --limit 2
python temporal/test_review.py
```

The optional score cutoff is an example for controlling local Qwen cost. With no pixel report, the cutoff applies to the trajectory model. Suppressing a Qwen request never removes a dashboard flag. The demo uses previously reviewed campus data in its motion checkpoint. For other recordings use the browser JSON exported alongside the matching video. Confirm the original timestamps and framing before interpreting any crop.

In the 17-window campus run, shaking hands ranked 370th and 383rd in the two windows covering the greeting. Its best rank anywhere was 32nd. Zero windows passed the example 0.5 cutoff. This failed experiment supports retaining trajectory review independent of clip classification. It does not benchmark the official Transformers runtime.

## Recovery tests and experimental arm review

The combined mode now preserves weaker person boxes (0.22–0.45) separately. Strong observations must bracket a short gap before a weaker detection can support a trajectory. The original detector cutoff still applies to visible boxes and occupancy. The supplementary pass checks high-scoring turns and monotonic approaches to a previously stable pair. It cannot prove identity through occlusions. A distinct size-change flag identifies a large rise and fall in apparent height along a moving path. Posture or zoom can mimic this.

Use the same videos as the [original pilot](../benchmark/MOTION.md). Run the detector as described there with an extra --support argument after the filename. Place outputs from the first 15 seconds in one directory. For later segments, add -ss 16 before -i for IDs 018, 024, 027, 041, 042, 056 and 059, writing to a different directory. Run from scene-log.

```sh
node temporal/recovery-test.cjs "$early"
node temporal/recovery-test.cjs "$later" --later
node temporal/size-test.cjs "$early" "$later"
```

| Evaluation | Strong tracks | All weak boxes | Selective recovery |
| --- | --- | --- | --- |
| 20 development segments | 2/5, 27 flags | 4/5, 150 flags | 4/5, 32 flags |
| 7 later segments | 2/3, 20 flags | 1/3, 76 flags | 2/3, 23 flags |

Counts cover the tracked model plus the indicated recovery logic, excluding generic rule and pose queues. These are time-and-location matches, not verified person identities. The recovered turn in 027 was at 7.75s and the approach in 042 at 1.75s. The original 024 pass annotation is uncertain after closer review. It remains scored as missed. The later probes were selected before scoring, after the recovery logic was fixed. The later windows reuse cameras. The approach windows matched in 024 and 042. In 059 the turn toward and away from the camera remained missed. A size-change heuristic developed after that miss raised one candidate at 26.25s across both sets. This is a replay aid, not a third correct classification. Neither dataset supplies a population accuracy estimate.

### RTMPose-t

For new clips, scan and export JSON from the player. Install onnxruntime==1.22.1 alongside the Python dependencies. Obtain the [official archive](https://download.openmmlab.com/mmpose/v1/projects/rtmposev1/onnx_sdk/rtmpose-t_simcc-body7_pt-body7_420e-256x192-026a1439_20230504.zip) and extract end2end.onnx. The script checks its SHA-256. Model weights are not redistributed.

```sh
python temporal/arms.py recording.mp4 scene-activity.json end2end.onnx > arms.json
```

Open the same recording and load arms.json under Arm movement. The sample includes cached results from raw detector outputs without captions. The pose script samples at approximately 8 Hz, infers shoulders and wrists around nearby boxes and prioritizes repeated 2D wrist proximity near a stable pair. Candidate windows can merge different people in crowds. Neither contact, a handshake nor a handoff follows from proximity. The first 20 seconds produced 34 reach windows including 10 repeated wrist matches, of which two met the stationary-pair criterion. These overlap the reviewed handshake and another ambiguous gesture. Visual inspection of 024 at 6s showed a gesture, and the system produced only a lower-priority reach. The fixed-pair criterion can miss moving interactions. Review all candidates before using examples for training.

### Gesture experiment and error audit

The local probe in `gesture.py` learns a binary handshake score from frozen RTMPose-t keypoints. It uses the relative position and persistence of the wrists, mutual reach below shoulder level and changes in shoulder separation. The balanced ridge model uses a fixed 0.5 cutoff. Its score can fall outside 0–1 and is unsuitable as a probability. The browser keeps using wrist candidates for review. It does not promote this experimental score to a confirmed event.

Data credit goes to M. S. Ryoo and J. K. Aggarwal, [UT-Interaction Dataset, ICPR SDHA 2010](https://cvrc.ece.utexas.edu/SDHA2010/Human_Interaction.html). We used the segmented MP4 research [mirror](https://huggingface.co/datasets/dronefreak/UT-Interaction/tree/27d384a3d5a37cb4a79d1e6dab47d892d2a6abd6/data). Rights remain with the authors. No videos, extracted poses or fitted weights are distributed. For research with a permitted copy, use the mirror's data directory as ROOT. Each set directory contains metadata.jsonl and its 60 clips. Use the pose model from the instructions above. The script caches .npy files beside the videos. Remove those files if replacing clips or changing pose extraction.

```sh
python temporal/gesture.py ROOT end2end.onnx --test --stress
python temporal/gesture.py ROOT end2end.onnx --video web/sample.mp4 --report arms.json --output scored.json
node temporal/turn-audit.cjs detections.json
```

The first set had 10 source videos. During development, each fold held out all clips from one source. We compared variants on that set before scoring the selected model on the separate second set, which also had 10 source videos. This is a custom cross-set test. Each set contains 10 handshakes and 50 other actions. Each input already has an action window and spatial crop. Each clip uses up to 24 frames. Filename and class information are excluded from features.

| Test | True alerts | False alerts | Misses | F1 |
|---|---:|---:|---:|---:|
| Set 1, wrist distance and persistence | 9 | 1 | 1 | .900 |
| Set 1, added reach and height | 9 | 2 | 1 | .857 |
| Set 1, stronger mutual reach and shoulder spacing | 9 | 0 | 1 | .947 |
| Set 2, selected model | 9 | 1 | 1 | .900 |
| Same set 2 resized to 96 pixels high | 9 | 2 | 1 | .857 |

Set 2 clip 26 shows a staged punch with brief wrist overlap during the follow-through. Clip 31 shows a handshake with pedestrians behind the pair. The first triggered a false alarm and the second was missed. At 96 pixels high, clip 36, a hug, also triggered. The stress run repeats the same examples. These results do not estimate general scene accuracy. Treat both sets as known regressions from now on.

The first 20 seconds of the campus recording expose a deployment failure. Of 10 automatic wrist windows, the three-second classifier flagged four moving windows (9.30, 10.25, 14.05 and 15.00s) and missed the reviewed handshake at 4.25s. Tighter 2.5-second crops increased flags to six and still missed it. None of these alerts verified a handshake. The original stable-pair queue retained 4.25s and the uncertain gesture at 8.20s. These cues are independent of the reviewed caption. The next training set should include uncropped video, neighboring pedestrians and hard negatives from walking pairs. Evaluate on unseen recordings with event time and location matches, duplicate penalties and false alerts per hour.

### Turn evidence

On the 79.5-second campus recording, we visually sampled before, during and after each of 17 tracked TCN turn proposals. Some were ordinary crossings (11.25 and 16.25s). The path check compares two legs on the same track up to two seconds either side of the proposed pivot. It supported 7 windows at 7.75, 27.75, 31.75, 57.25, 61.75, 68.75 and 71.25s. This measures evidence coverage only. Labels were informed by the proposals, and the campus recording has already influenced development. The review queue keeps weaker turns because the check also downranks real short turns, including the 6.75s probe in 041. The separate recovery and rule paths still contribute their own candidates. Summary text distinguishes reviewed notes from pending evidence.

### Full-recording pair review

This second experiment processes the 20 full UT-Interaction recordings (1,379.1 seconds). They contain the previously studied segmented examples. Set 2 was excluded from fitting this pair model, but it is familiar footage. These tests cannot establish accuracy on new cameras or across action types.

The native batch detector uses the dashboard's NanoDet weights at 2 Hz with letterboxing and person-only suppression. Browser interpolation and multiclass suppression can differ. The existing JavaScript tracker assigns short local IDs. RTMPose-t processes nearby people at about 5 Hz (8 Hz for videos below 15 fps). Each candidate requires repeated wrist proximity on an ordered pair. Within 0.81 seconds either side of a wrist observation, the model measures persistence, drift, shoulder separation and reaching. Balanced ridge regression ranks these windows. Nearby duplicate proposals within two seconds are suppressed. A short, stable track with repeated wrist evidence has a separate review path. The output is a review suggestion only.

The first pass used the standard segmented evaluation list, with one handshake per sequence. A match requires the alert time and image position to fall inside the annotated interval and rectangle. Only one match per event is credited. Development fits held out each complete sequence in turn. Training negatives outside the standard list can contain unlabeled handshakes.

| Standard targets | Matched | Unmatched | Missed | F1 |
|---|---:|---:|---:|---:|
| Set 1 grouped development, repeated wrists | 10 | 14 | 0 | .588 |
| Set 1 grouped development, priority | 10 | 1 | 0 | .952 |
| Set 2, repeated wrists | 9 | 12 | 1 | .581 |
| Set 2, priority | 9 | 6 | 1 | .720 |

The original workbook includes additional actions under “others”. We discovered this scoring issue after checking unmatched alerts visually. The extra alert at 105.33s in sequence 9 shows a second pair shaking hands. On set 2, six additional handshake labels in sequences 14, 16, 18 (two), 19 and 20 matched all six unmatched priority alerts. A separate, post-hoc one-to-one audit of the unchanged predictions against **all** workbook handshake rows gives 15 matches, six unmatched and one miss for repeated wrists (F1 .811), and 15 matches, zero unmatched and one miss for priority (F1 .968). This is an alternative scoring protocol on the same recordings.

Sequence 13 retained both tracks, but wrist distances stayed above the proximity cutoff. A secondary cue checks for sustained, confident bilateral extension with low drift. Developed after inspecting this miss, it added a review point at 61.33s and no others in these 20 sequences. This is a regression result, excluded from the model score. The player labels this cue “Mutual reach”. A separate run over the first 15 seconds of 20 UCF normal clips with cached strong detections generated no priority events. Many had no eligible pair. These clips lack exhaustive gesture labels.

On the 20s campus sample, two of six tracked wrist candidates have priority. A short-track fallback flags 4.10s (two observations over 0.1s). The fitted model highlights 7.90s. The second remains ambiguous. Neither signal establishes contact. The player retains the wider original replay windows and other legacy arm candidates for the sample. New uploads need a local report. Only public sample measurements are bundled.

#### Reproduce with permitted local data

Use the same research mirror and model as above, Python with OpenCV, NumPy, ONNX Runtime and Node.js. For the optional workbook audit install xlrd 2.0.1. Set DATA to the directory containing set1 and set2 metadata, VIDEO to the unpacked original AVI directory, POSE to end2end.onnx and WORKBOOK to the original ut-interaction_labels_110912.xls. Run from experiments/scene-log. Keep caches and weights outside Git.

```bash
CACHE=$(mktemp -d)
python benchmark/people.py "$VIDEO"/seq{1..20}.avi
for i in {1..20}; do
  python temporal/pairs.py "$VIDEO/seq$i.avi" "$VIDEO/seq$i.people.json" "$POSE" --cache "$CACHE/$i.npy" || exit 1
done
python temporal/pair_benchmark.py "$DATA" "$CACHE" "$CACHE/pair.json" --test
python temporal/pair_audit.py "$WORKBOOK" "$CACHE" "$CACHE/pair.json"
python temporal/test_pairs.py
```

For local review, use the exported detections from the same video. Load the result under Arm movement. The tracked report replaces the previous arm list for that session. The original arms.py workflow remains available for broader reach detection.

```bash
python temporal/pairs.py video.mp4 export.json "$POSE" --weights "$CACHE/pair.json" > pairs.json
```
