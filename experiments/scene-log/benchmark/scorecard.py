"""Build a portable, script-free scorecard from the supervisor JSON."""

import json
import sys
from html import escape
from pathlib import Path
from collections import Counter


def pct(n):
    return "—" if n is None else f"{100 * n:.1f}%"


def table(names, rows):
    def row(tag, values):
        return "<tr>" + "".join(f"<{tag}>{escape(str(v))}</{tag}>" for v in values) + "</tr>"

    return (
        '<div class="scroll"><table><thead>'
        + row("th", names)
        + "</thead><tbody>"
        + "".join(row("td", r) for r in rows)
        + "</tbody></table></div>"
    )


def change(a, b):
    return str(a) + " → " + str(b)


def render(data):
    body = [
        """<!doctype html><html lang="en"><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Evaluation report · FoundryyyVision</title>
<style>
*{box-sizing:border-box}body{margin:auto;max-width:1040px;padding:24px clamp(16px,4vw,40px);background:#101313;color:#f1f4f3;font:16px/1.55 system-ui,sans-serif}
nav,.key{display:flex;justify-content:space-between;align-items:center;gap:14px;flex-wrap:wrap}
nav{padding-bottom:18px;border-bottom:1px solid #38413f} a,summary{color:#ffbf77;text-decoration:none;cursor:pointer}
h1{font-size:clamp(32px,5vw,52px);letter-spacing:-.045em;line-height:1.05;margin:32px 0 12px}h2{letter-spacing:-.025em;font-size:23px;margin:34px 0 8px}
h3{font-size:18px}p{color:#c2ceca;margin:8px 0 16px;max-width:80ch}strong,small{color:#6de2c3}
.key{align-items:stretch}article{flex:1 1 210px;border-radius:13px;background:#1a201f;padding:16px;border:1px solid #343d3a}
b{display:block;font-size:25px;margin:4px 0;font-variant-numeric:tabular-nums}small{font-weight:650;letter-spacing:.08em}
.scroll{overflow:auto;margin:14px 0 20px}table{border-collapse:collapse;text-align:right;width:100%;font-size:14px;white-space:nowrap;font-variant-numeric:tabular-nums}
td,th{padding:10px 12px;border-bottom:1px solid #333b38}td:first-child,th:first-child{text-align:left;padding-left:3px}th{font-weight:500;color:#adbbb6}summary{padding:10px 0}
details{border-top:1px solid #333b38}footer{margin:36px 0 18px;color:#aebbb6;font-size:14px}
</style><nav><strong>FoundryyyVision</strong><a href="live.html#machine">Open automated review ↗</a></nav>
<h1>Model evaluation</h1><p>RTX 4090 · Paired replay · Baseline → candidate</p>"""
    ]

    def card(name, value, note):
        return (
            "<article><small>"
            + escape(name)
            + "</small><b>"
            + escape(value)
            + "</b>"
            + escape(note)
            + "</article>"
        )

    cards = [card("ACTION MODEL", data["decision"].capitalize(), "Release recommendation")]
    for name, label in [("clean", "ORIGINAL CLIPS"), ("small", "LOW RESOLUTION")]:
        s = data["results"][name]
        cards.append(
            card(
                label,
                change(pct(s["baseline"]["accuracy"]), pct(s["candidate"]["accuracy"])),
                change(s["baseline"]["correct"], s["candidate"]["correct"]) + " correct out of 60",
            )
        )
    body.append('<div class="key">' + "".join(cards) + "</div>")
    body.append("<p>" + escape(" · ".join(data["reasons"])) + "</p>")
    if "campus" in data:
        body.append(
            "<h2>Campus crossing</h2><p>Development probes on a known 20-second clip. The scanner received the video without annotations. The evaluator joined time and position labels afterward. The original clip influenced development.</p>"
        )

        def event(r):
            if r["supported"]:
                return "Supported candidate"
            if r["review"]:
                return "Review only"
            if r["window"]:
                return "Window only"
            return "Missed"

        a, b = data["campus"]

        def yes(x):
            return "Yes" if x else "No"

        body.append(
            table(
                ["Check", "Standard", "Dense"],
                [
                    ["First handshake · 4.0s", event(a["first"]), event(b["first"])],
                    [
                        "Repeated arm spread · 6.5–7.0s",
                        yes(a["repeated_open"]),
                        yes(b["repeated_open"]),
                    ],
                    ["Second handshake · 17.2s", event(a["second"]), event(b["second"])],
                    ["Pair windows", a["windows"], b["windows"]],
                    ["Track samples", a["frames"], b["frames"]],
                ],
            )
        )
        t = b["tracking"]
        body.append(
            f"<p>ID continuity at the selected crossing anchors · {yes(t['crossing_preserved'])}. Both people were localized in {t['paired_frames']}/6 frames from 17.0 to 17.5s, including {t['weak_boxes']} weak boxes. A gap during occlusion still counts as missing evidence. These spot checks cannot establish general tracking accuracy.</p>"
        )
    if data.get("window_transfer"):
        body.append(
            "<h3>Action model on campus crops</h3><p>Both VideoMAE checkpoints received all automatically selected windows. These rows show their forced choices near the two reviewed handshakes. A wrong label here is a classification error, never evidence that an incident occurred.</p>"
        )
        body.append(
            table(
                ["Time", "Reviewed", "Old model", "New model"],
                [
                    [r["t"], "handshake", r["baseline"], r["candidate"]]
                    for r in data["window_transfer"]
                ],
            )
        )
    if "pipeline" in data:
        a, b = (data["pipeline"][k] for k in ["standard", "dense"])
        body.append(
            """<h2>Handshake detection across complete clips</h2><p>YOLO11n, tracking, pose proposals and Qwen3-VL. This pipeline runs separately from the six-class action model. A supported alert requires a primary handshake and at least two agreeing views. One alert per clip is counted. The review queue also includes weaker and disputed candidates.</p>"""
        )

        def stats(label, r):
            u = r["ut"]
            return [
                label,
                u["tp"],
                u["fn"],
                u["fp"],
                pct(u["precision"]),
                pct(u["recall"]),
                pct(u["f1"]),
                len(u["review_queue"]),
            ]

        body.append(
            table(
                [
                    "Profile",
                    "Found / 10",
                    "Missed",
                    "False / 50",
                    "Precision",
                    "Recall",
                    "F1",
                    "Queue / 60",
                ],
                [stats("Standard", a), stats("Dense", b)],
            )
        )
        for label, r in [("Standard", a), ("Dense", b)]:
            cases = r["ut"]["misses"] + r["ut"]["false_positives"]
            if cases:
                body.append("<p>" + label + " errors · " + escape(", ".join(cases)) + "</p>")
        body.append(
            "<h3>Ordinary footage</h3><p>20 UCF-Crime Testing_Normal excerpts, "
            + str(round(b["normal_seconds"], 1))
            + " seconds in total. A normal scene may include greetings. Counts below measure review workload. The footage has no exhaustive gesture labels.</p>"
        )
        body.append(
            table(
                ["Profile", "Supported windows", "Gesture cues", "Empty samples", "Samples"],
                [
                    [
                        name,
                        sum(len(r["supported"]) for r in run["normal"]),
                        sum(len(r["gestures"]) for r in run["normal"]),
                        sum(r["empty"] for r in run["normal"]),
                        sum(r["samples"] for r in run["normal"]),
                    ]
                    for name, run in [("Standard", a), ("Dense", b)]
                ],
            )
        )
        body.append(
            "<details><summary>Inspect all 20 clips</summary>"
            + table(
                ["Clip", "Standard alerts (s)", "Dense alerts (s)", "Dense gestures (s)"],
                [
                    [x["id"], x["supported"], y["supported"], y["gestures"]]
                    for x, y in zip(a["normal"], b["normal"], strict=True)
                ],
            )
            + "</details>"
        )
        body.append(
            "<h3>Stress tests</h3><p>Five transformations of the same campus clip plus a frozen control. These contribute no independent footage.</p>"
        )
        rows = []
        for key in a["diagnostics"]:
            x, y = a["diagnostics"][key], b["diagnostics"][key]
            if key == "frozen":
                continue
            rows.append(
                [
                    key,
                    event(x["first"]),
                    event(y["first"]),
                    event(x["second"]),
                    event(y["second"]),
                    yes(y["repeated_open"]),
                ]
            )
        body.append(
            table(
                [
                    "Variant",
                    "First · std",
                    "First · dense",
                    "Second · std",
                    "Second · dense",
                    "Arms · dense",
                ],
                rows,
            )
        )
        body.append(
            "<p>Frozen control · "
            + change(a["diagnostics"]["frozen"]["alerts"], b["diagnostics"]["frozen"]["alerts"])
            + " supported alerts. "
            + escape(" · ".join(data["pipeline_regressions"]))
            + "</p>"
        )
    body.append(
        """<h2>VideoMAE action classifier</h2><p>Four training configurations, five recording-level folds on UT-Interaction set 1 and a paired test on set 2. The same 60 test clips appear in both views. The lower-resolution version passes through an 80 × 80 resize. Prior experiments used this benchmark. Treat it as a regression suite.</p>"""
    )
    for mode, label in [("clean", "Original"), ("small", "Low resolution")]:
        r = data["results"][mode]
        a, b = r["baseline"], r["candidate"]
        lo, hi = r["recording_bootstrap_95"]
        counts = Counter(c["outcome"] for c in r["changes"])
        body.append(
            f"<h3>{label} · {counts['gain']} gained, {counts['loss']} lost</h3><p>Macro F1 {change(pct(a['macro_f1']), pct(b['macro_f1']))}. Accuracy change {100 * r['accuracy_change']:+.1f} percentage points. Approximate 95% interval {lo * 100:+.1f} to {hi * 100:+.1f} points from 5,000 paired resamples of ten recordings.</p>"
        )
        rows = []
        for cls, x in a["classes"].items():
            y = b["classes"][cls]
            rows.append(
                [
                    cls,
                    *(change(x[k], y[k]) for k in ("tp", "fp", "fn")),
                    *(change(pct(x[k]), pct(y[k])) for k in ("precision", "recall", "f1")),
                ]
            )
        body.append(
            table(["Action", "Correct", "False", "Missed", "Precision", "Recall", "F1"], rows)
        )
        body.append(
            "<details><summary>Inspect changed predictions</summary>"
            + table(
                ["Recording", "Label", "Baseline", "Candidate", "Result"],
                [list(c.values()) for c in r["changes"]],
            )
            + "</details>"
        )
    body.append(
        """<footer>These measurements apply to the clips shown. A six-class model must choose one of its known actions even when none fits. It cannot verify paper, handoffs, intent or the meaning of gestures. The final release decision needs fresh camera footage with independently reviewed labels.</footer></html>"""
    )
    return "\n".join(body)


if __name__ == "__main__":
    print(render(json.loads(Path(sys.argv[1]).read_text())))
