# Can a short scene sample warn of an incident?

**No dependable early warning demonstrated.** The fitted model separated some pre-event recordings from ordinary recordings, but did not consistently score the same scene higher closer to onset. The dashboard does not apply this score to people, footage or alerts.

## Design

We used the official [UCF-Crime temporal annotations](https://www.crcv.ucf.edu/projects/real-world/) and corresponding [video mirror](https://huggingface.co/datasets/mteb/ucf-crime). Of 290 official test recordings, 150 were labeled normal and 114 had sufficient lead-in (at least 181 frames before or at first annotated onset). We excluded 26 early-onset videos. All evaluated clips were at 30 fps. We used a research split within this subset. The results are not official UCF benchmark scores.

One five-second observation per recording. Positive intervals ended one second before first annotated onset. For ordinary footage we chose one deterministic offset using the filename hash. Scores use three frame-difference statistics from ten frames and the mean and range of person and motor vehicle counts from four sampled frames. Only these seven scene descriptors entered a ridge-regularized logistic regression. No face matching, personal information, filename or category features. We assigned entire recordings by a fixed salted SHA-256 hash before evaluation. 162 fit videos (75 positives), 102 holdout (39 positives). The split does not guarantee independent locations or cameras. Unannotated precursors, editing and scene composition can leak class information. Test windows are selected relative to known onset, unlike a continuous deployment.

## Results

| Holdout | Result |
| --- | --- |
| ROC AUC | 0.674 (video bootstrap 95% interval 0.563–0.778) |
| Point-biserial correlation | 0.273 |
| Brier score, lower is better | 0.222 vs constant training prevalence 0.243 |
| At 0.50 | 24 hits, 15 misses, 23 false alarms, 40 correct negatives |
| Sensitivity | 24/39 = 61.5% |
| False-positive rate | 23/63 = 36.5% |
| Positive predictive value in this artificial mix | 24/47 = 51.1% |

At a hypothetical deployment event rate of 1% of windows and unchanged sensitivity and false-positive rate, only about 1.7% of flags would be true. This illustration is not a deployment estimate. The selected dataset cannot estimate alerts per hour, calibration in homes, action intent or probability of future crime.

The theft-related holdout subset included six shoplifting, two burglary and one robbery clips, plus the same 63 normal controls. Five of nine positive clips were flagged. AUC was 0.686 with interval 0.496–0.863. This small subset cannot support a theft-specific claim. The broader target includes accidents and other non-criminal incidents.

**Follow-up diagnostic.** Keeping the model fixed, 26 eligible holdout positives also had a five-second interval ten seconds earlier. Scores increased in 14/26 pairs. The mean change was −0.028 and the median +0.00069. No consistent advance signal was established. The earlier intervals are comparisons within the same clip, not independently certified normal controls. The highest score bin had only six examples (mean 65%, observed 50%). Do not interpret this as a calibrated forecast.

Before deployment, test continuous recordings with known incident timestamps across independently held-out cameras and dates, measure precision, false alarms per camera-hour, misses, lead time and reliability at realistic prevalence, and validate against ordinary activities in the same scenes. Calibrate on a distinct development set before any final evaluation.

## Reproduction

Use the parent environment, including NanoDet, and a fresh disposable directory. The following downloads hundreds of videos temporarily. Check usage permissions and bandwidth first. No benchmark recordings or raw frames are committed.

```sh
BENCH=/absolute/path/to/experiments/scene-log/benchmark
curl -fsSL https://www.crcv.ucf.edu/projects/real-world/Temporal_Anomaly_Annotation_For_Testing_Videos.zip -o labels.zip
unzip -p labels.zip '*.txt' >labels.txt
curl -fsSL https://huggingface.co/api/datasets/mteb/ucf-crime | python -c 'import json,sys;print(json.dumps([s["rfilename"] for s in json.load(sys.stdin)["siblings"]]))' >mteb.json
python "$BENCH/extract.py"
python "$BENCH/extract.py" --earlier
python "$BENCH/score.py"
```

Expect 264 and 26 extracted observations. Check failures before scoring. See [output](results.txt). Mirrors can change. Counts depend on decoder and detector versions.

## Further reading

- [Sultani, Chen and Shah, CVPR 2018](https://openaccess.thecvf.com/content_cvpr_2018/html/Sultani_Real-World_Anomaly_Detection_CVPR_2018_paper.html) describes anomaly detection in long videos. Detection and forecasting have different information available.
- [Guo et al., ICML 2017](https://proceedings.mlr.press/v70/guo17a.html) explains why confidence needs calibration.
- [DoTA](https://arxiv.org/abs/2004.03044) motivates evaluating event timing and location separately on moving cameras.
- [ByteTrack](https://arxiv.org/abs/2110.06864) describes stronger detection association. Our browser uses short geometric matches, not a trained re-identification system.

See the [video model lab](lab/README.md) for continuous localization, clip recognition, training results and offline scan instructions.
