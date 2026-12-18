# Scene review and repeated training

[Interactive review](../../web/live.html#machine) · [Saved scorecard](../../web/scenes.html) · [Previous training](RECOGNITION.md)

## What runs

* Browser playback uses short same-label tracks from the existing detector and ByteTrack adaptation. **Scene changes** shows trajectories, supported object movements and brief passes. The player can highlight a specific time and location. Try “What was worth watching?” or “Did the car move?” Routine object sightings are still under **Objects**. New candidate generation needs about 1.5 seconds of subsequent evidence for a centered three-second window. This is playback and scan analysis. Streaming camera ingestion is outside this experiment.
* The browser looks for sustained non-linear paths near another pair, a reversal, spacing that closes then opens, or movement different from the recent clip history. It compares three-second paths with up to 128 preceding samples. A fourth-nearest distance test needs at least 24 historical paths. An isolated detection cannot provide a trajectory. The portable-item rule checks that an item remains visible as nearby person detections disappear. It cannot establish ownership. The relocation check needs a stable tracked object at both ends. Sharp box-width jumps, cuts, gaps, weak IDs and common drift filter some false cues. Neither full camera compensation nor persistent re-identification is implemented.
* The GPU experiment adds two trained temporal convolutional classifiers to a frozen Kinetics VideoMAE encoder. Each sees eight time bins, including scene and center features, from a 16-frame pair crop and its horizontal flip. The average output can abstain on a small margin or the residual class. Raw evidence includes these estimates under “temporal”. They cannot erase prior alerts or create verified actions. The margin is not a calibrated probability. We did not retrain YOLO, Qwen, RTMPose or the VideoMAE encoder.
* The fitted CAVIAR route reference is available offline via `SceneContext.detect(linkedFrames, model)` with the saved context.json. Browser defaults use the clip itself. A supervised group model was evaluated separately and rejected. Its labels never drive the dashboard. The route and object changes are review rules with tests, without a measured end-to-end recall claim.

## Reproduce the checks

Run from experiments/scene-log with Python 3.11+, NumPy, OpenCV, ONNX Runtime and Node 22 or later. See [GPU.md](../GPU.md) for pinned model details. The committed scorecard needs only NumPy and the saved results.

```sh
export PYTHONPATH="$PWD:$PWD/benchmark:$PWD/benchmark/research:$PWD/temporal"
python benchmark/research/scene_report.py > scenes.html
python benchmark/research/scene_report.py --gate
python -m unittest discover
node web/context-test.cjs
node web/studio-test.cjs
```

The gate intentionally exits 1 on these results. It checks class recall, challenge accuracy, the campus regressions and the group candidate against a proximity baseline. Even a passing score needs prospective, independently labeled video before promotion.

## Use the trained research heads privately

The inference runner requires CUDA, both temporal safetensors files, temporal-results.json and the pinned Kinetics VideoMAE snapshot from [RECOGNITION.md](RECOGNITION.md). Keep trained files and footage out of the website. Follow each dataset's research terms. The script consumes a trusted pair-review-v1 report from [GPU.md](../GPU.md) and writes a separate report. The model never receives the video’s review notes, human labels or existing pair answers.

```sh
python benchmark/research/scene_review.py input.mp4 report.json weights kin scored.json
```

Open the exact same video, then **Analysis tools → Import GPU analysis**. Expand **Raw evidence** and search for “temporal”. Only the bundled sample has a precomputed replay. It is possible for multiple overlapping crops to refer to one event or for an action to have no crop at all.

## Retrain

Use a private working directory outside the checkout with the absolute PYTHONPATH above. Install the dependencies in RECOGNITION.md and GPU.md plus xlrd and scikit-learn. Copy the pinned UT-Interaction 110912 workbook as ut.xls, the original sample video as campus.mp4, the previous private interaction.npz as the reference and benchmark/research/contact-windows.json as the immutable time and location list. Place the Kinetics snapshot in kin. The window list contains only detector proposals from the existing scan. It excludes the primary judgments. Each UT archive is checked before extracting the 10 named files. The Oxford archive is fetched and verified by research_inputs.py.

```sh
umask 077
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=3 CUBLAS_WORKSPACE_CONFIG=:4096:8
for n in 1 2
do
  curl -fLsS --retry 3 "https://cvrc.ece.utexas.edu/SDHA2010/videos/competition_1/ut-interaction_set$n.zip" -o "$n.zip"
done
python -m scene_features
python -m scene_train
python -m scene_discovery
python -m scene_temporal
python -m scene_robust
```

The 109 UT development proposals are from recordings 1–10. All 114 test proposals are from recordings 11–20. Six ambiguous test windows overlap multiple different annotated classes and are excluded from single-label scores. The remaining 108 have 66 annotated actions and 42 residual windows. A residual is an unmatched timestamp and position, which can include an unlabeled action. Oxford contributes 180 development clips and 120 test clips under the earlier custom split. The previous checkpoint was replayed on this extraction, giving 87/120 instead of the earlier 88/120. These runs are sensitive to preprocessing and numerical differences. The cause of the one-clip change is unverified.

The 24 ridge settings and 12 temporal settings use five grouped development folds and two temporal seeds. Variants from one source stay together. The new low-light run compared three checkpoints, lost development macro F1 and regressed on a new synthetic blur test. Server output and independent replay agreed on all 21 top campus labels. The second greeting was still classified as a hug. Evaluation locations and test recordings have been inspected during development. Each iteration on these results reduces their independence.

The open-set experiment leaves one class out of the head at a time and selects one of 10 rankings on development folds. Uncertainty recovered 26 of 66 withheld positive windows, compared with four for the distance baseline, using 16 review slots per experiment. Six separate tests reuse windows. This does not discover or name arbitrary activities.

## Movement and controls

For CAVIAR follow the camera instructions in RECOGNITION.md and run `python -m context_train cameras`. The 31 development files supply linked reference paths. Test uses 12 files from six additional scenes, retaining both views together. Group labels are joining, interacting or splitting at the center sample. Only 22 of 89 positive person-pair samples survive automatic association. Overlapping windows are correlated.

For the controls, prepare three private folders (working directory, repeat, final). Use camera-control.json, camera-repeat.json and camera-final.json respectively, naming the local copy camera-control.json in each folder. Make yolo.onnx, kin and the two temporal heads and their results available in each. In each folder run `python -m context_scan`, `gzip -c controls.jsonl > controls.jsonl.gz`, then `python -m scene_controls`. Source is mteb/ucf-crime at the pinned revision in MOTION.md and GPU.md. The first 20 seconds of each clip are sampled where available. The 150 requested inputs yielded 146 distinct usable sources. The remaining four are not counted. The control proposer uses proximity at 5 Hz, without pose. The dashboard workload replay uses the same tracker at 2 Hz. It is a measure of queue size only.

After examining five-frame sheets around proposals, we tried 23 weak negative labels from four recordings in repeat. These did not show clear support for the classifier's guessed actions. They are not definitive negative annotations. Run `python -m scene_feedback` from the working directory. Copy feedback-results.json to feedback/temporal-results.json and feedback-75.safetensors and feedback-928.safetensors to feedback/temporal-75.safetensors and feedback/temporal-928.safetensors. Run `python -m scene_followup`, then `python -m workload .`. On the final batch of 50 recordings the revision reduced 4 suggestions to 0, while losing all campus suggestions. The release stays blocked. Only derived measurements and code belong in source control.
