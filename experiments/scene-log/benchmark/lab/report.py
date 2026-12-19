"""Derive the static, private playback audit from the exported evaluator outputs."""

from pathlib import Path
import json
import statistics

ROOT = Path(__file__).resolve().parents[2]
RESULTS = ROOT / "benchmark/results/lab"


def read(name):
    return json.loads((RESULTS / (name + ".json")).read_text())


def build():
    q = read("qwen-result")
    pairs = {k: read(k + "-result") for k in ("pair", "alt-pair", "joint", "adapter")}
    clips = {}
    for name in ("hmdb", "ucf"):
        kin = read(name + "-result")
        alt = read("alt-" + name + "-result")
        zero = q["zero"][name]
        assert kin["truth"] == alt["truth"] == [v[1] for v in zero["pairs"]]
        assert kin["classes"] == alt["classes"]
        assert len(set(v[0] for v in zero["pairs"])) == len(kin["truth"])
        assert sum(v[1] == v[2] for v in zero["pairs"]) == zero["correct"]

        def totals(r):
            assert all(
                sum(i == j for i, j in zip(kin["truth"], v["pred"], strict=True)) == v["correct"]
                for v in r["views"].values()
            )
            return {k: v["correct"] for k, v in r["views"].items()}

        clips[name] = dict(
            counts=kin["counts"],
            classes=len(kin["classes"]),
            kin=totals(kin),
            alt=totals(alt),
            qwen=zero["correct"],
            retrieval=kin["retrieval"],
            gate=read("gate-" + name + "-result")["views"],
        )
    campus = []
    for i, t in enumerate(q["campus_times"]):

        def decision(r):
            z = r["campus"][i]
            return z["label"] if z["review"] else "abstained"

        campus.append(
            dict(
                t=t,
                labels=[decision(v) for v in pairs.values()]
                + [q["labels"][q["views"][k]["campus"][i]] for k in ("square", "majority")],
                votes=[q["labels"][q["views"][f"crop{j}"]["campus"][i]] for j in range(5)],
            )
        )
    trials = [v["typed"]["f1"] for i in range(8) for v in read(f"seed-{i}")]
    pairMetrics = [
        [a["correct"] for a in m["metrics"].values()]
        for m in [v["views"]["clean"] for v in pairs.values()]
        + [q["views"]["square"], q["views"]["majority"]]
    ]
    return dict(
        clips=clips,
        campus=campus,
        metrics=pairMetrics,
        scans=[read(k + "-result")["test"] for k in ["dense", "blend"]],
        repeat=dict(n=len(trials), mean=statistics.mean(trials), low=min(trials), high=max(trials)),
        captions=read("campus"),
        cost=read("cost"),
    )


if __name__ == "__main__":
    (ROOT / "web/lab-data.json").write_text(json.dumps(build(), indent=2) + "\n")
