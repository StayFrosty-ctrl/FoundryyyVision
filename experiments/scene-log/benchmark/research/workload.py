"""Summarize disjoint control batches. No inference about whether an event was real."""

from pathlib import Path
import json
import gzip
import subprocess
import sys


def count(root):
    seen = set()
    batches = []
    for path in (root, root / "repeat", root / "final"):
        for line in gzip.open(path / "controls.jsonl.gz"):
            sha = json.loads(line)["sha"]
            if sha in seen:
                raise ValueError("Duplicate control")
            seen.add(sha)
        row = json.loads(
            subprocess.check_output(
                ["node", str(Path(__file__).with_name("control-workload.cjs")), str(path)]
            )
        )
        del row["examples"]
        batches.append(row)
    feedback = json.loads((root / "followup.json").read_text())
    if sum(r["old"]["review"] for r in feedback) != batches[-1]["classified"]:
        raise ValueError("Wrong followup")
    return dict(
        batches=batches,
        followup=dict(n=len(feedback), flags=sum(r["new"]["review"] for r in feedback)),
    )


if __name__ == "__main__":
    print(json.dumps(count(Path(sys.argv[1])), indent=2))
