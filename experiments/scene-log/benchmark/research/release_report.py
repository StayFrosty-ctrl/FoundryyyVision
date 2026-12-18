"""Render the checked experiment results without shipping any footage or weights."""

import sys, json
from pathlib import Path
from html import escape

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scorecard import pct, table


def render(d):
    def bar(name, m):
        a = m["correct"] / m["n"]
        return f'<div class="bar"><div><span>{escape(name)}</span><b>{m["correct"]} / {m["n"]} · {pct(a)}</b></div><meter min="0" max="1" value="{a}"></meter></div>'

    def count(m):
        return f"{m['correct']}/{m['n']}"

    out = [
        """<!doctype html><html lang="en"><meta charset=utf-8>
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>Recognition tests · FoundryyyVision</title>
<style>
*{box-sizing:border-box}body{max-width:1100px;margin:0 auto;padding:22px clamp(16px,4vw,42px) 56px;background:#101313;color:#f1f5f4;font:16px/1.52 system-ui,sans-serif}
nav,.row,.bar>div{display:flex;align-items:center;justify-content:space-between;flex-wrap:wrap;gap:10px}
nav{padding-bottom:20px;border-bottom:1px solid #39403e}a,summary{color:#ffbc70;text-decoration:none;cursor:pointer}nav b,.eyebrow{color:#78e7d0}
a:hover,summary:hover{text-decoration:underline}header{margin:34px 0}h1,h2,h3{margin:6px 0;line-height:1.15;letter-spacing:-.035em}
h1{font-size:clamp(32px,5vw,48px)}h2{font-size:clamp(23px,3vw,30px);margin:36px 0 14px}h3{font-size:21px}
.eyebrow{font-weight:650;letter-spacing:.1em;font-size:12px}p{max-width:82ch;color:#bfcbc8;margin:10px 0 18px}
.row{align-items:stretch;gap:16px;margin-bottom:18px}.row>article{flex:1 1 320px}article{background:#1a201f;border:1px solid #373f3e;border-radius:15px;padding:20px}
article p{font-size:14px;margin-bottom:0}.bar{font-size:14px;margin:22px 0 0}.bar span{color:#bdcbc7}
meter{margin-top:6px;background:transparent;width:100%;height:12px;appearance:none}meter::-webkit-meter-bar{background:#343d3b;border:0}meter::-webkit-meter-optimum-value{background:#66e1c5}meter::-moz-meter-bar{background:#66e1c5}
.notice{padding:14px 16px;background:#241f19;border-left:3px solid #ffbc70;color:#f7ddbf}
.scroll{overflow:auto;margin:12px 0 20px}table{border-collapse:collapse;width:100%;white-space:nowrap;text-align:right;font-size:14px}body{font-variant-numeric:tabular-nums}
td,th{padding:10px 12px;border-bottom:1px solid #343c3b}td:first-child,th:first-child{text-align:left;padding-left:2px}th{color:#aebbb7;font-weight:500}
details{border-top:1px solid #38413f}summary{padding:12px 0}footer{margin:30px 0;color:#aebbb7;font-size:14px}
</style><nav><b>FoundryyyVision</b><a href="live.html#machine">Review sample ↗</a><a href="evals.html">Earlier benchmark ↗</a></nav>
<header><div class=eyebrow>MODEL LAB &nbsp; / &nbsp; RESEARCH RUN</div><h1>Recognition tests</h1>
<p>We trained a nine-class action model on 240 clips. We also tested walking estimates across camera angles. Each experiment uses its own comparison and its own test footage.</p></header>
<div class=notice><strong>Release on hold.</strong> The action model runs in review mode. Its output cannot confirm an action or suppress a review alert.</div>
"""
    ]
    for key, title, comparator in [
        ("ut", "UT-Interaction", "Previous six-class model"),
        ("tv", "Oxford TV interactions", "Base nine-class model"),
    ]:
        s = d["sets"][key]
        m = s["candidate"]
        out.append(
            "<article><h3>"
            + title
            + "</h3>"
            + bar(comparator, dict(correct=s["prior"], n=m["n"]))
            + bar("New nine-class model", m)
        )
        out.append(
            f"<p>{s['gains']} fixed · {s['losses']} newly missed<br>Handshakes · {m['handshake_tp']} found, {m['handshake_fn']} missed, {m['handshake_fp']} false calls</p></article>"
        )
    out.append("""</div><p>Each clip already contains a labeled example. This checks classification, not discovery in a long recording. The 60 UT test clips have been used before. The 120 Oxford test clips are separate from training, although the same shows may occur in both splits.</p>
<details><summary>Check every action class</summary>""")
    for key, name in [("ut", "UT-Interaction"), ("tv", "Oxford")]:
        cm = d["sets"][key]["candidate"]["matrix"]
        out.append(
            "<h3>"
            + name
            + "</h3>"
            + table(
                ["Action", "Examples", "Correct", "Missed", "False calls"],
                [
                    [
                        k,
                        sum(cm[i]),
                        cm[i][i],
                        sum(cm[i]) - cm[i][i],
                        sum(r[i] for r in cm) - cm[i][i],
                    ]
                    for i, k in enumerate(d["labels"])
                    if sum(cm[i]) + sum(r[i] for r in cm)
                ],
            )
        )
    out.append("""<p>“Other” covers clips without an Oxford target interaction. A model forced to choose one label can miss simultaneous actions.</p></details>
<details><summary>Inspect the confidence threshold</summary><p>We reserved the lowest fifth of score margins on the development folds for review. The margin is the difference between the top two classifier scores. It is not a probability.</p>""")
    out.append(
        table(
            ["Dataset", "Above cutoff", "Correct above cutoff", "Missed handshakes above cutoff"],
            [
                [key.upper(), s["retained"], s["retained_correct"], s["confident_misses"]]
                for key, s in d["sets"].items()
            ],
        )
    )
    out.append("""<p>Six Oxford handshake misses cleared the cutoff. A low margin can flag uncertainty, but a high margin cannot establish that an action happened.</p></details>
<details><summary>Compare encoders and stress tests</summary><p>Best development macro F1 for each frozen encoder combination, averaged equally across UT and Oxford. We tried 30 configurations in five folds. Only the linear head was trained.</p>""")
    names = {
        "kin": "VideoMAE · Kinetics",
        "jepa": "V-JEPA 2",
        "vmae": "VideoMAE · base",
        "kin+jepa": "Kinetics + V-JEPA 2",
        "all": "All three",
    }
    out.append(
        table(
            ["Encoder", "Development F1"],
            [[names[k], pct(v)] for k, v in sorted(d["quality"].items(), key=lambda kv: -kv[1])],
        )
    )
    out.append(
        "<p>A second head learned from lower-resolution and tighter clips. Its 8 additional errors on original Oxford clips blocked adoption. Stress copies do not count as new evidence.</p>"
    )
    out.append(
        table(
            ["Test view", "UT / 60", "UT augmented", "Oxford / 120", "Oxford augmented"],
            [[k, *r["ut"], *r["tv"]] for k, r in d["stress"].items()],
        )
    )
    out.append("""</details><h2>Walking across camera angles</h2>
<p>We trained a walking versus little displacement model on annotated tracks from 15 lobby videos. The first test uses eight mall scenes from two views. Each two-second window must have a stable label and a usable track. Missing tracks reduce coverage.</p>""")
    out.append(
        "<details><summary>Check person tracking by camera</summary>"
        + table(
            [
                "Camera",
                "Sampled frames",
                "Matched person boxes",
                "Match rate",
                "Adjacent ID changes",
            ],
            [
                [
                    k.title(),
                    r["frames"],
                    str(r["matched"]) + " / " + str(r["people"]),
                    pct(r["matched"] / r["people"]),
                    r.get("switches", 0),
                ]
                for k, r in d["tracking"].items()
            ],
        )
        + "<p>Each visible annotated walker or inactive person above the size cutoff counts once per sample. A match needs at least 50% intersection over union. ID changes only count consecutive matches. Missing boxes can hide further switches.</p></details>"
    )
    rows = []
    for k, s in d["cameras"].items():
        rows.append(
            [
                k.title(),
                s["counts"]["eligible"],
                s["candidate"]["n"],
                pct(s["candidate"]["n"] / s["counts"]["eligible"]),
                count(s["annotated"]["candidate"]),
                count(s["candidate"]),
            ]
        )
    out.append(
        table(
            [
                "View",
                "Eligible",
                "Tracked",
                "Coverage",
                "Correct with labels¹",
                "Correct with tracker",
            ],
            rows,
        )
    )
    out.append("""<p>¹ Annotated boxes provide the path without running the detector. The tracked result uses YOLO11n and ByteTrack. The lobby model missed many walkers approaching the corridor camera.</p>
<h2>After camera calibration</h2><p>We then used the 16 mall videos for calibration and checked six more scenes from both cameras. The following comparison uses the same new windows for both models. The camera locations were already known.</p>""")
    out.append(
        table(
            [
                "View",
                "Tracked / eligible",
                "Lobby model",
                "Calibrated",
                "Macro F1 before",
                "Macro F1 after",
            ],
            [
                [
                    k,
                    str(s["after"]["n"]) + " / " + str(s["counts"]["eligible"]),
                    count(s["before"]),
                    count(s["after"]),
                    pct(s["before"]["macro_f1"]),
                    pct(s["after"]["macro_f1"]),
                ]
                for k, s in d["calibration"].items()
            ],
        )
    )
    out.append(
        "<p>Most tracked examples show walking. Always predicting walking would score "
        + " and ".join(
            f"{sum(s['after']['matrix'][1])}/{s['after']['n']} in the {k.lower()} view"
            for k, s in d["calibration"].items()
        )
        + ". Macro F1 gives each class equal weight. The release check requires both macro F1 and track coverage above 70% in each view.</p>"
    )
    out.append("<details><summary>Inspect coverage by clip</summary>")
    for k, s in d["calibration"].items():
        out.append(
            "<h3>"
            + k
            + "</h3>"
            + table(
                ["Clip", "Eligible", "Scored", "Correct"],
                [[r["name"], r["eligible"], r["scored"], r["correct"]] for r in s["clips"]],
            )
        )
        cm = s["after"]["matrix"]
        out.append(
            table(
                ["Annotation", "Little displacement", "Walking"],
                [["Inactive", *cm[0]], ["Walking", *cm[1]]],
            )
        )
    out.append(
        """</details><footer>Academic research evaluation · UT-Interaction, Oxford TV Human Interactions and CAVIAR (EC project IST 2001 37540). Overlapping windows and paired views are correlated. No person identification or intent is inferred.</footer></html>"""
    )
    out.insert(
        1,
        "<details><summary>Why release is on hold</summary><ul>"
        + "".join("<li>" + escape(reason) + "</li>" for reason in d["holds"])
        + "</ul><p>On the campus sample the classifier abstained on all 21 windows. That includes both handshakes near 4 and 17 seconds. The existing alerts remain available in the sample review.</p></details><h2>What the new classifier recognized</h2><div class=row>",
    )
    return "\n".join(out)


if __name__ == "__main__":
    print(render(json.loads(Path(sys.argv[1]).read_text())))
