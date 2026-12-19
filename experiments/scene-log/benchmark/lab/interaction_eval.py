"""Recompute a paired comparison on identical evaluation rows. No model selection."""
from pathlib import Path
import json
import numpy as np
from interaction_fit import metrics, LABELS

ROOT = Path(__file__).resolve().parents[2]
ART = ROOT / "benchmark/results/interaction"


def audit():
    def read(p):
        return json.loads(p.read_text())
    models = {k:read(ART / f"{k}.json") for k in ("flow", "multiview", "neural")}
    base = models["multiview"]
    y, domains = np.array(base["truth"]), np.array(base["domains"])
    assert len(y) == 228 and sum(domains=="tv")==120
    preds = {}
    for k in ("pair","joint","adapter","alt-pair"):
        saved = read(ROOT / f"benchmark/results/lab/{k}-result.json")
        assert saved["truth"] == base["truth"] and saved["domain"] == base["domains"]
        preds[k] = np.asarray(saved["views"]["clean"]["pred"])
    for k, run in models.items():
        preds[k] = np.array(run["candidate_pred"])
        assert metrics(y, preds[k], domains) == run["candidate"]
        if k != "neural":
            assert run["truth"] == base["truth"] and run["domains"] == base["domains"]
            preds[k+"-single"] = np.array(run["reference_pred"])
            assert metrics(y,preds[k+"-single"],domains) == run["reference"]
        trials = run.get("configs", run.get("trials"))
        assert run["selected"] == max(trials,key=lambda v:v["score"])
    summary = {}
    for k,p in preds.items():
        ok = p == y
        prior = preds["pair"] == y
        summary[k] = dict(correct=int(ok.sum()), ut=int(ok[domains=="ut"].sum()),
                          tv=int(ok[domains=="tv"].sum()), recovered=int((ok&~prior).sum()),
                          lost=int((~ok&prior).sum()), background_errors=int(((y==8)&(p!=8)).sum()),
                          missed_actions=int(((y!=8)&(p==8)).sum()),
                          classes={label:[int(ok[y==i].sum()),int((y==i).sum())]
                                   for i,label in enumerate(LABELS)})
    # Fixed diagnostic only. Never relabel a scene from the test results.
    panel = np.stack([preds[k] for k in ("pair","alt-pair","joint","neural")])
    queue = (panel == panel[0]).sum(0) < 3
    wrong = preds["pair"] != y
    conflict = dict(review=int(queue.sum()), primary_errors=int(wrong.sum()),
                    errors_in_queue=int((wrong & queue).sum()), missed=int((wrong & ~queue).sum()))
    stress = read(ART / "stress.json")
    return dict(total=len(y), comparisons=summary, conflict=conflict,
                stress={k:sum(r["correct"] for r in v["metrics"].values()) for k,v in stress.items()},
                fits=sum(m["fits"] for m in models.values()))


if __name__ == "__main__":
    print(json.dumps(audit(),indent=2))
