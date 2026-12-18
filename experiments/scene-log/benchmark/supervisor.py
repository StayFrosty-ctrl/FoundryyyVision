"""Score paired, grouped predictions after inference. No dependency on any model."""

import argparse
import json
import math
import random
from collections import Counter
from pathlib import Path

ACTIONS = ("handshake", "hug", "kick", "point", "punch", "push")


def metrics(truth, guesses):
    rows = {}
    for i, label in enumerate(ACTIONS):
        tp = sum(x == i == y for x, y in zip(truth, guesses, strict=True))
        n = truth.count(i)
        flags = guesses.count(i)
        rows[label] = dict(
            tp=tp,
            fp=flags - tp,
            fn=n - tp,
            precision=tp / flags if flags else None,
            recall=tp / n if n else None,
            f1=2 * tp / (n + flags) if n + flags else None,
        )
    correct = sum(x["tp"] for x in rows.values())
    return dict(
        n=len(truth),
        correct=correct,
        accuracy=correct / len(truth),
        macro_f1=sum(x["f1"] or 0 for x in rows.values()) / len(rows),
        classes=rows,
    )


def index(rows):
    out = {}
    for r in rows:
        if any(
            type(r[k]) is not int or r[k] not in range(6) for k in ("truth", "prediction", "small")
        ):
            raise ValueError("Bad class")
        key = r["sequence"], r["truth"]
        if key in out:
            raise ValueError("Duplicate sequence/class")
        out[key] = r
    if set(out) != {(s, c) for s in range(11, 21) for c in range(6)}:
        raise ValueError("Expected every set 2 sequence and class exactly once")
    return out


def comparison(report):
    old, new = (index(report[k]["examples"]) for k in ("baseline", "candidate"))
    reasons = []
    result = {}
    for mode, key in [("clean", "prediction"), ("small", "small")]:
        truth = [c for s, c in old]
        a, b = ([idx[k][key] for k in old] for idx in (old, new))
        before, after = metrics(truth, a), metrics(truth, b)
        changes = []
        delta = Counter()
        for (s, c), x, y in zip(old, a, b, strict=True):
            delta[s] += int(y == c) - int(x == c)
            if x != y:
                changes.append(
                    dict(
                        sequence=s,
                        truth=ACTIONS[c],
                        baseline=ACTIONS[x],
                        candidate=ACTIONS[y],
                        outcome="gain" if y == c else "loss" if x == c else "still wrong",
                    )
                )
        # Resample complete recordings together. Never count transformed copies as independent.
        rng = random.Random(2526)
        samples = sorted(sum(rng.choices(list(delta.values()), k=10)) / 60 for _ in range(5000))
        lo, hi = samples[125], samples[4874]
        result[mode] = dict(
            baseline=before,
            candidate=after,
            changes=changes,
            accuracy_change=after["accuracy"] - before["accuracy"],
            recording_bootstrap_95=[lo, hi],
        )
        if after["accuracy"] < before["accuracy"] or after["macro_f1"] < before["macro_f1"]:
            reasons.append(mode + " aggregate regression")
        for label in ACTIONS:
            if after["classes"][label]["recall"] < before["classes"][label]["recall"]:
                reasons.append(mode + " " + label + " recall decreased")
        if (after["classes"]["handshake"]["precision"] or 0) < (
            before["classes"]["handshake"]["precision"] or 0
        ):
            reasons.append(mode + " handshake precision decreased")
        if mode == "clean" and lo <= 0:
            reasons.append("no clear clean gain across recordings")
    return dict(
        results=result,
        decision="hold" if reasons else "eligible for independent testing",
        reasons=reasons,
    )


def clip_checks(report, *, speed=1.0, offset=0.0, mirror=False, frozen=False):
    # Test annotations never used to pick inference windows. These are development probes.
    def match(r, t, x, y):
        return (
            abs(r["t"] * speed + offset - t) <= 0.45
            and math.hypot(r["x"] - (1 - x if mirror else x), r["y"] - y) < 0.065
        )

    flags = []
    for r in report["candidates"]:
        if r["answer"] == "handshake" and r.get("checks", []).count("A") >= 2:
            flags.append(r)

    def check(target):
        candidates = [r for r in report["candidates"] if match(r, *target)]
        return dict(
            window=bool(candidates),
            primary=any(r["answer"] == "handshake" for r in candidates),
            supported=any(r in flags for r in candidates),
            review=any(r.get("review_contact") or r["answer"] == "handshake" for r in candidates),
        )

    if frozen:
        return dict(alerts=len(flags), gestures=len(report.get("gestures", [])))
    probes = [(4, 0.518, 0.38), (17.2, 0.59, 0.45)]
    return dict(
        first=check(probes[0]),
        second=check(probes[1]),
        repeated_open=any(
            e.get("salient") and len(e["peaks"]) >= 2 and match(e, 6.5, 0.50, 0.34)
            for e in report.get("gestures", [])
        ),
        extra_alerts=[r["t"] for r in flags if not any(match(r, *target) for target in probes)],
        windows=len(report["candidates"]),
        frames=report.get("samples", len(report.get("tracks", []))),
    )


def supported(row):
    return row["answer"] == "handshake" and row.get("checks", []).count("A") >= 2


def replay_scores(replays):
    """Clip-level presence. UT segment filenames provide labels only in this scorer."""
    settings = {
        "mirror": {"mirror": True},
        "shift": {"offset": 1.5},
        "faster": {"speed": 1.5},
        "slower": {"speed": 0.75},
        "frozen": {"frozen": True},
        "control": {},
    }
    results = {}
    baseline = replays["standard"]
    if len(set(r["video_sha256"] for r in baseline.values())) != 86:
        raise ValueError("Duplicate or missing footage")
    for name in ["standard", "dense"]:
        runs = replays[name]
        if runs.keys() != baseline.keys():
            raise ValueError("Unpaired input")
        hits, misses, false = [], [], []
        normal = []
        diag = {}
        review = []
        proposals = 0
        duration = 0.0
        for path, row in sorted(runs.items()):
            if row["video_sha256"] != baseline[path]["video_sha256"]:
                raise ValueError("Hash mismatch")
            if not math.isclose(row["duration"], baseline[path]["duration"]) or row["samples"] < 1:
                raise ValueError("Mismatched duration or missing samples")
            flagged = any(supported(e) for e in row["candidates"])
            stem = Path(path).stem
            if path.startswith("ut/data/set2/"):
                positive = stem.endswith("_shake_hands")
                if positive:
                    proposals += bool(row["candidates"])
                    (hits if flagged else misses).append(stem)
                elif flagged:
                    false.append(stem)
                if any(
                    e["answer"] == "handshake" or e.get("review_contact") for e in row["candidates"]
                ):
                    review.append(stem)
            elif path.startswith("normal/"):
                duration += row["duration"]
                normal.append(
                    dict(
                        id=stem,
                        windows=len(row["candidates"]),
                        empty=row["empty"],
                        samples=row["samples"],
                        supported=[e["t"] for e in row["candidates"] if supported(e)],
                        gestures=[e["t"] for e in row["gestures"] if e["salient"]],
                    )
                )
            else:
                diag[stem] = clip_checks(row, **settings[stem])
        if (
            len(hits) + len(misses) != 10
            or len(normal) != 20
            or set(diag) != set(settings)
            or len(runs) != 86
        ):
            raise ValueError("Expected full replay corpus")
        results[name] = dict(
            ut=dict(
                tp=len(hits),
                fn=len(misses),
                fp=len(false),
                tn=50 - len(false),
                precision=len(hits) / (len(hits) + len(false)) if hits or false else None,
                recall=len(hits) / 10,
                f1=2 * len(hits) / (10 + len(hits) + len(false)),
                hits=hits,
                misses=misses,
                false_positives=false,
                positive_with_any_window=proposals,
                review_queue=review,
            ),
            diagnostics=diag,
            normal_seconds=duration,
            normal=normal,
        )
    return results


def track_probes(report):
    """Visually selected anchors in the campus clip. No interpolation or identity hints."""
    frames = report.get("tracks", [])

    def find(t, x, y):
        if not frames:
            return None
        at, boxes = min(frames, key=lambda f: abs(f[0] - t))
        if abs(at - t) > 0.051:
            return None
        distance = lambda b: math.hypot((b[1] + b[3]) * 384 - x, (b[2] + b[4]) * 288 - y)
        best = min(boxes, key=distance, default=None)
        return best if best and distance(best) < 16 else None

    paths = [
        [(9.9, 394, 216), (10.7, 392, 216), (11.2, 384, 216)],
        [(9.9, 357, 235), (10.7, 416, 243), (11.2, 455, 245)],
    ]
    ids = [[b[0] if (b := find(*p)) else None for p in path] for path in paths]
    visible = []
    weak = 0
    for i, x in enumerate([452, 445, 438, 433, 420, 414]):
        a = find(17 + i / 10, x, 260)
        b = find(17 + i / 10, 470 + 2 * i, 256)
        if a and b and a[0] != b[0]:
            visible.append((a[0], b[0]))
            weak += int(a[-1] < 0.45) + int(b[-1] < 0.45)
    return dict(
        crossing_ids=ids,
        crossing_preserved=all(None not in path and len(set(path)) == 1 for path in ids)
        and ids[0][0] != ids[1][0],
        paired_frames=len(visible),
        weak_boxes=weak,
        paired_consistent=len(visible) == 6 and len(set(visible)) == 1,
    )


def pipeline_gate(result):
    reasons = []
    if "campus" in result:
        after = result["campus"][1]
        if not after["first"]["supported"]:
            reasons.append("lost first handshake")
        if not after["second"]["review"]:
            reasons.append("missed second review")
        if not after["repeated_open"]:
            reasons.append("missed repeated gesture")
        if not after["tracking"]["crossing_preserved"]:
            reasons.append("crossing ID switch or gap")
        if not after["tracking"]["paired_consistent"]:
            reasons.append("second pair missing or changed")
    if "pipeline" in result:
        a, b = (result["pipeline"][name] for name in ("standard", "dense"))
        for metric in ["precision", "recall", "f1"]:
            if (b["ut"][metric] or 0) < (a["ut"][metric] or 0):
                reasons.append("handshake " + metric + " decreased")
        if sum(len(r["supported"]) for r in b["normal"]) > sum(
            len(r["supported"]) for r in a["normal"]
        ):
            reasons.append("more alerts on ordinary footage")
        if (
            len(b["ut"]["review_queue"]) > len(a["ut"]["review_queue"])
            and b["ut"]["tp"] <= a["ut"]["tp"]
        ):
            reasons.append("review workload increased without additional supported hits")
        if any(b["diagnostics"]["frozen"].values()):
            reasons.append("frozen control triggered")
        for variant in b["diagnostics"]:
            if variant == "frozen":
                continue
            for probe in ("first", "second"):
                if (
                    a["diagnostics"][variant][probe]["supported"]
                    and not b["diagnostics"][variant][probe]["supported"]
                ):
                    reasons.append(variant + " lost " + probe + " supported handshake")
    return reasons


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("comparison", type=Path)
    parser.add_argument("--campus", type=Path, nargs=2)
    parser.add_argument("--replay", type=Path)
    parser.add_argument("--transfer", type=Path)
    parser.add_argument("--gate", action="store_true")
    args = parser.parse_args()
    result = comparison(json.loads(args.comparison.read_text()))
    if args.gate and not (args.replay and args.campus):
        parser.error("--gate requires the replay and both campus profiles")
    if args.replay:
        result["pipeline"] = replay_scores(json.loads(args.replay.read_text()))
    if args.campus:
        baseline, candidate = (json.loads(p.read_text()) for p in args.campus)
        if any(
            p["video_sha256"] != "fdaae4b4057cdc95e6ac29206217a1ca758db588ce9dfd1dc768e665421c8818"
            for p in (baseline, candidate)
        ):
            raise ValueError("Expected the campus clip")
        result["campus"] = [
            dict(clip_checks(p), tracking=track_probes(p)) for p in (baseline, candidate)
        ]
    if args.transfer:
        if not args.campus:
            parser.error("Window transfer requires --campus")
        result["window_transfer"] = []
        for row in json.loads(args.transfer.read_text()):
            event = candidate["candidates"][row["index"]]
            if any(row[k] != event[k] for k in ("pair", "t", "x", "y")):
                raise ValueError("Window mismatch")
            if (
                abs(row["t"] - 4) <= 0.2
                and abs(row["x"] - 0.518) < 0.05
                or abs(row["t"] - 17.2) <= 0.2
                and abs(row["x"] - 0.59) < 0.05
            ):
                result["window_transfer"].append(
                    dict(
                        t=row["t"],
                        baseline=ACTIONS[row["baseline"]],
                        candidate=ACTIONS[row["candidate"]],
                    )
                )
    result["pipeline_regressions"] = pipeline_gate(result)
    print(json.dumps(result, indent=2, allow_nan=False))
    if args.gate and (result["reasons"] or result["pipeline_regressions"]):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
