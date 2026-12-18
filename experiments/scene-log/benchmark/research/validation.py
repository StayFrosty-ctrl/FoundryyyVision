"""Check predictions and compose the paired action and site scorecard."""

from pathlib import Path
import sys, json
import numpy as np
from interaction_probe import LABELS, TV, UT, metrics, proposal_hash

ROOT = Path(__file__).resolve().parents[1]


def assess(probe, ablation, camera, adaptation, previous):
    if len(probe["test"]) != 180 or len({item["sha"] for item in probe["test"]}) != 180:
        raise ValueError("Missing or repeated evaluation samples")
    y = np.array([r["truth"] for r in probe["test"]])
    domain = np.array([r["domain"] for r in probe["test"]])
    result = dict(
        labels=LABELS,
        selected=probe["selected"],
        quality={},
        sets={},
        stress={},
        cameras={},
        calibration={},
        holds=[],
    )
    for trial in probe["trials"]:
        name = trial["encoder"]
        result["quality"][name] = max(trial["quality"], result["quality"].get(name, 0))
    for name, labels, n in [("ut", UT, 60), ("tv", tuple(TV.values()), 120)]:
        mask = domain == name
        truth = y[mask]
        if len(truth) != n or set(truth) != set(labels):
            raise ValueError("Invalid partition")
        s = {}
        for model in ["baseline", "candidate"]:
            pred = np.array(probe[model]["predictions"])[mask]
            if not np.isin(pred, range(9)).all():
                raise ValueError("Bad prediction")
            m = metrics(truth, pred, labels)
            if any(probe[model][name][k] != v for k, v in m.items()):
                raise ValueError("Prediction mismatch")
            s[model] = m
        old = np.array(probe["baseline"]["predictions"])[mask]
        if name == "ut":
            if previous is None or [r["truth"] for r in previous] != truth.tolist():
                raise ValueError("Historical clip ordering mismatch")
            old = np.array([r["prediction"] for r in previous])
        kept = np.array(probe["candidate"]["accepted"], dtype=bool)[mask]
        s.update(
            prior=int(sum(old == truth)),
            gains=int(sum((old != truth) & (pred == truth))),
            losses=int(sum((old == truth) & (pred != truth))),
            retained=int(sum(kept)),
            retained_correct=int(sum(kept & (pred == truth))),
            confident_misses=int(sum(kept & (truth == 0) & (pred != 0))),
        )
        result["sets"][name] = s
        if s["confident_misses"]:
            result["holds"].append(name + " handshake misses above the cutoff")
        for view in ["original", "degraded", "tighter"]:
            a, b = (ablation[k][view][name]["correct"] for k in ("reference", "augmented"))
            result["stress"].setdefault(view, {})[name] = [a, b]
            if b < a:
                result["holds"].append(name + " " + view + " accuracy fell after augmentation")
    # Detection coverage is separate from movement accuracy.
    result["tracking"] = {k: v["counts"] for k, v in camera["cameras"].items()}
    for key in ["corridor", "front"]:
        r = camera["cameras"][key]
        stats = {k: r[k] for k in ("counts", "candidate", "baseline", "annotated")}
        if stats["candidate"]["macro_f1"] < stats["baseline"]["macro_f1"]:
            result["holds"].append(key + " walking macro F1 fell")
        if (
            stats["candidate"]["n"] != stats["baseline"]["n"]
            or stats["candidate"]["n"] > stats["counts"]["eligible"]
        ):
            raise ValueError("Unpaired camera test")
        result["cameras"][key] = stats
    for view, key in [("cor", "Corridor"), ("front", "Front")]:
        item = adaptation[view]
        n = item["after"]["n"]
        if n != item["before"]["n"] or n > item["counts"]["eligible"] or len(item["clips"]) != 6:
            raise ValueError("Incomplete calibrated comparison")
        if (
            sum(c["scored"] for c in item["clips"]) != n
            or sum(c["correct"] for c in item["clips"]) != item["after"]["correct"]
        ):
            raise ValueError("Mismatched clip metrics")
        for profile in ("before", "after"):
            m = item[profile]
            cm = np.array(m["matrix"])
            if cm.sum() != n or cm.trace() != m["correct"]:
                raise ValueError("Wrong camera matrix")
        if (
            item["after"]["macro_f1"] < item["before"]["macro_f1"]
            or item["after"]["correct"] < item["before"]["correct"]
        ):
            result["holds"].append(key + " calibration regressed")
        if n <= 0.70 * item["counts"]["eligible"]:
            result["holds"].append(key + " track coverage at or below 70%")
        if item["after"]["macro_f1"] <= 0.70:
            result["holds"].append(key + " movement macro F1 at or below 70%")
        result["calibration"][key] = item
    result["greeting_checks"] = []
    sample = json.loads(
        (ROOT.parent / "web" / "sample-motion.js").read_text().split("const sampleMotion=")[1]
    )
    events = sample["candidates"]
    votes = probe["candidate"]["campus"]
    if (
        probe["proposal_sha256"] != proposal_hash(sample)
        or probe["head_sha256"] != sample["shadow_head_sha256"]
    ):
        raise ValueError("Campus window or model mismatch")
    if len(events) != len(votes):
        raise ValueError("Unpaired campus predictions")
    for target, x in ((4.0, 0.518), (17.2, 0.59)):
        match = [
            (r, v)
            for r, v in zip(events, votes, strict=True)
            if abs(r["t"] - target) <= 0.21 and abs(r["x"] - x) < 0.05
        ]
        if not match:
            raise ValueError("Missing handshake probe")
        r, v = min(match, key=lambda rv: abs(rv[0]["t"] - target))
        result["greeting_checks"].append(
            dict(t=r["t"], recognized=v["choice"] == "handshake", replay=r["shadow"]["status"])
        )
        if v["choice"] != "handshake" or v["review"] or r["shadow"]["status"] != "agree":
            result["holds"].append(f"campus handshake missed near {target}s")
    return result


if __name__ == "__main__":
    folder = Path(sys.argv[1])
    prior = json.loads((ROOT / "results/video-mae-trials.json").read_text())["baseline"]["examples"]
    scores = assess(
        *(
            json.loads((folder / name).read_text())
            for name in ("probe.json", "ablation.json", "camera.json", "adaptation.json")
        ),
        prior,
    )
    print(json.dumps(scores, indent=2, allow_nan=False))
    if "--gate" in sys.argv and scores["holds"]:
        raise SystemExit(1)
