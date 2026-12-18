"""Recompute per-class results and release holds from saved predictions."""

import json
import sys
from html import escape
from pathlib import Path
import numpy as np
from scene_train import VIEWS, score, LABELS
from scorecard import table, pct

ROOT = Path(__file__).resolve().parents[2]
RESULTS = ROOT / "benchmark/results/scene"


def get(name):
    return json.loads((RESULTS / (name + ".json")).read_text())


def audit():
    base = get("scene-results")
    y = np.array(base["test_truth"])
    d = np.array(base["domain"])
    if len(y) != 228 or sum(d == "ut") != 108 or sum(d == "tv") != 120 or base["ambiguous"] != 6:
        raise ValueError("Window coverage changed")
    if list(LABELS) != base["labels"]:
        raise ValueError("Class mismatch")
    temporal = get("temporal-results")
    feedback = get("feedback-results")
    robust = get("robust-results")
    models = {
        "Previous": (base, "previous"),
        "Retrained": (base, "new"),
        "Temporal": (temporal, None),
        "Low light": (robust, "augmented"),
        "Feedback": (feedback, None),
    }
    scores = {}
    for name, (r, key) in models.items():
        scores[name] = {}
        for view in VIEWS:
            pred = r["predictions"][view]
            if key:
                pred = pred[key]
            if not np.isin(pred, range(9)).all() or len(pred) != len(y):
                raise ValueError("Invalid output")
            computed = score(y, d, np.array(pred))
            if computed != (r["views"][view][key] if key else r["views"][view]):
                raise ValueError("Mismatched predictions")
            scores[name][view] = computed
    for view in (*VIEWS, "blur"):
        for name, p in robust["predictions"][view].items():
            if score(y, d, np.array(p)) != robust["views"][view][name]:
                raise ValueError("Incorrect stress results")
            if name == "reference" and view != "blur" and p != temporal["predictions"][view]:
                raise ValueError("Replay mismatch")
    for r in (base, temporal, robust):
        if max(r["trials"], key=lambda t: t["quality"]) != r["best"]:
            raise ValueError("Incorrect validation selection")
    raw = json.loads((ROOT / "web/sample-motion.js").read_text().split("const sampleMotion=")[1])
    proposals = [
        r
        for r in json.loads(Path(__file__).with_name("contact-windows.json").read_text())
        if r["video"] == "campus"
    ]
    if len(proposals) != 21:
        raise ValueError("Missing campus proposals")
    for e, p, v in zip(raw["candidates"], proposals, temporal["campus"], strict=True):
        if (
            any(e[k] != p[k] for k in ("t", "x", "y", "scale"))
            or e["temporal_action"]["label"] != v["label"]
            or e["temporal_action"]["review"] != v["review"]
        ):
            raise ValueError("Independent inference mismatch")
    holds = []
    for t in (4, 17.3):
        e = next(e for e in raw["candidates"] if e["t"] == t)
        a = e["temporal_action"]
        if a["label"] != "handshake" or not a["review"]:
            holds.append(f"Temporal classifier missed the {t}s sample handshake")
    for k in ("ut", "tv"):
        for view, r in scores["Temporal"].items():
            m = r[k]
            if m["correct"] / m["n"] <= 0.7:
                holds.append(f"{k.upper()} {view} at or below 70%")
        if (
            scores["Temporal"]["clean"][k]["handshake_tp"]
            < scores["Previous"]["clean"][k]["handshake_tp"]
        ):
            holds.append(k.upper() + " handshake recall fell")
    cam = get("context-results")
    if cam["tracked"]["group"]["f1"] < cam["tracked"]["distance"]["f1"]:
        holds.append("Group classifier underperformed simple proximity")
    return scores, holds


def render():
    scores, holds = audit()
    rows = get("workload")
    counts = lambda key: sum(b[key] for b in rows["batches"])

    def correct(m):
        return f"{m['correct']}/{m['n']} · {pct(m['correct'] / m['n'])}"

    def col(k):
        return [scores[name]["clean"][k] for name in ("Previous", "Temporal")]

    cards = []
    for k, title in [("ut", "Fixed cameras"), ("tv", "Oxford TV")]:
        old, m = col(k)
        cards.append(
            f'<article><small>{title}</small><strong>{pct(m["correct"] / m["n"])}</strong><meter min="0" max="1" value="{m["correct"] / m["n"]}"></meter><p>{m["correct"]} of {m["n"]} correct · previously {old["correct"]}</p></article>'
        )
    out = [
        """<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>Scene evaluation · FoundryyyVision</title>
<style>
*{box-sizing:border-box}body{background:#101313;color:#f3f5f4;max-width:1080px;margin:auto;padding:18px clamp(16px,4vw,48px) 70px;font:16px/1.55 system-ui,sans-serif;font-variant-numeric:tabular-nums}
nav,.stats{display:flex;gap:16px;flex-wrap:wrap}nav{justify-content:space-between;border-bottom:1px solid #343d3a;padding:8px 0 20px}
a,summary{color:#7fe6ce;text-decoration:none;cursor:pointer}a:hover,summary:hover{text-decoration:underline}
h1,h2,h3{letter-spacing:-.035em;line-height:1.12}h1{font-size:clamp(34px,6vw,58px);margin:12px 0}h2{font-size:26px;margin:38px 0 14px}
p{max-width:80ch;margin:10px 0 18px;color:#c0ccc9}small{color:#8de7d2;font-weight:650;letter-spacing:.075em;text-transform:uppercase;font-size:12px}
header{padding:34px 0 12px}article{border:1px solid #35413d;border-radius:18px;padding:20px 24px;background:#19201f;flex:1 1 280px}
article strong{display:block;font-size:42px;letter-spacing:-.045em}article p{margin:8px 0 0;font-size:14px}meter{display:block;width:100%;height:14px}meter::-webkit-meter-bar{background:#343d3b;border:0}meter::-webkit-meter-optimum-value{background:#69ddc5}
aside{border-left:3px solid #ffb761;padding:16px 20px;margin:18px 0;background:#26221d;color:#ffdaac}details{border-top:1px solid #33413d;padding:13px 0}
.scroll{overflow:auto}table{width:100%;white-space:nowrap;border-collapse:collapse;font-size:14px;text-align:right}th,td{padding:11px;border-bottom:1px solid #303c39}th{color:#b0c1bc;font-weight:500}th:first-child,td:first-child{text-align:left;padding-left:0}footer{color:#93a49e;font-size:13px;margin-top:30px}
</style><nav><a href="live.html#machine">← Video review</a><a href="research.html">Earlier tests ↗</a></nav><header><small>FoundryyyVision &nbsp; / &nbsp; Model evaluation</small><h1>What the system caught</h1><p>Compare interaction labels, inspect missed events and check how much footage a reviewer would need to revisit.</p></header>""",
        '<div class="stats">' + "".join(cards) + "</div>",
        "<aside><b>Review only</b> · These scores measure classification of selected windows. They cannot tell us how many events the detector missed before classification.</aside>",
        "<details><summary>Why automatic release is blocked</summary><ul>"
        + "".join("<li>" + escape(h) + "</li>" for h in holds)
        + "</ul><p>On the campus sample the temporal model proposed a handshake near 4s and a hug at 17.3s. The existing contact alert still points to the second handshake. Filter Raw evidence by “temporal” to compare the views.</p></details>",
        "<h2>Action breakdown</h2><p>The temporal model sees 16 frames in order. Counts below include its top choice even when the review threshold would make it abstain. Several windows may show the same event.</p>",
    ]
    for k, title in [
        ("ut", "UT-Interaction · 10 staged recordings"),
        ("tv", "Oxford · 120 pretrimmed clips"),
    ]:
        before, m = col(k)
        cm = np.array(m["matrix"])
        out += [
            "<h3>" + title + "</h3>",
            table(
                ["Action", "Examples", "Earlier correct", "Correct", "Misses", "False calls"],
                [
                    [
                        label.title(),
                        sum(cm[i]),
                        before["matrix"][i][i],
                        cm[i, i],
                        sum(cm[i]) - cm[i, i],
                        sum(cm[:, i]) - cm[i, i],
                    ]
                    for i, label in enumerate(LABELS)
                    if sum(cm[i]) + sum(cm[:, i])
                ],
            ),
        ]
    out += [
        "<p>UT windows use published time and position labels. Six overlapping windows with conflicting classes were excluded. “Other” means outside the source’s labeled actions. The test recordings have been examined before. Oxford splits may share shows. These are development benchmarks.</p>",
        "<h2>Training rounds</h2>",
        table(
            ["Model", "Fixed cameras", "Oxford TV"],
            [
                [name, correct(r["clean"]["ut"]), correct(r["clean"]["tv"])]
                for name, r in scores.items()
            ],
        ),
        "<p>Training used 109 proposed camera windows and 180 Oxford clips, with all variants in the same development fold. The feedback run added 23 weak negatives from four further recordings. That revision suppressed the first sample greeting. It remains disabled.</p>",
        "<details><summary>Resolution and obstruction tests</summary>",
        table(
            ["View", "Previous UT", "Temporal UT", "Previous TV", "Temporal TV"],
            [
                [label]
                + [correct(scores[m][v][k]) for k in ("ut", "tv") for m in ("Previous", "Temporal")]
                for v, label in zip(
                    VIEWS,
                    [
                        "Original",
                        "56 pixels",
                        "56 px + screen",
                        "Moving screen",
                        "43 px + wider screen",
                    ],
                )
            ],
        ),
        "<p>These are simulated obstructions and reduced crops of the same source windows. The number of independent videos does not increase.</p></details>",
        "<h2>Finding unfamiliar actions</h2><p>We removed one action at a time from the classifier training set. In each run we inspected the 16 highest ranked UT windows out of 108. The frozen video encoder may already know these actions. A flagged window still needs a reviewer.</p>",
        table(
            ["Withheld", "Examples", "Distance ranking", "Uncertainty ranking"],
            [
                [r["label"].title(), r["examples"], r["baseline"], r["found"]]
                for r in get("discovery")["rows"]
            ],
        ),
        "<h2>Review workload</h2>",
        f"<p>{counts('clips')} distinct surveillance clips · {counts('seconds') / 60:.1f} minutes · {counts('proposals')} proposed pair windows. The clips have no exhaustive interaction annotations. Counts describe workload only.</p>",
        table(
            ["Batch", "Videos", "Pair windows", "Action flags", "Path and object flags"],
            [
                [i, b["clips"], b["proposals"], b["classified"], sum(b["counts"].values())]
                for i, b in enumerate(rows["batches"], 1)
            ],
        ),
        "<p>On the last batch the feedback model reduced four action suggestions to zero. That could hide real interactions. The dashboard keeps temporal guesses in Raw evidence. Scene changes lists track-based cues separately.</p>",
    ]
    c = get("context-results")
    out += [
        "<h2>Group interaction check</h2>",
        table(
            ["Tracks", "Covered group samples", "True flags", "Unmatched flags", "F1"],
            [
                [
                    name,
                    str(c[k]["covered"]) + " / " + str(c[k]["eligible"]),
                    c[k]["group"]["tp"],
                    c[k]["group"]["fp"],
                    pct(c[k]["group"]["f1"]),
                ]
                for k, name in [("annotated", "Published tracks"), ("tracked", "YOLO + tracker")]
            ],
        ),
        "<p>The experimental group model trained on 31 CAVIAR videos and failed on 12 additional videos. The F1 score covers eligible tracked pairs only. A missing track can hide a group before scoring. Automatic group labels are disabled.</p>",
        "<footer>UT-Interaction · Oxford TV Human Interactions · CAVIAR, EC project IST 2001 37540 · UCF-Crime Testing_Normal. Research evaluation only.</footer></html>",
    ]
    return "\n".join(out)


if __name__ == "__main__":
    if "--gate" in sys.argv:
        _, holds = audit()
        print(json.dumps(holds))
        raise SystemExit(bool(holds))
    print(render())
