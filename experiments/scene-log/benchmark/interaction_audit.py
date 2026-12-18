"""Score every annotated UT handshake, allowing one match per event."""

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "temporal"))
from pair_audit import count_hits, ground_truth


def audit(path, truth, expected):
    rows = [json.loads(l) for l in path.read_text().splitlines() if l.startswith('{"video"')]
    if len(rows) != expected:
        raise ValueError("Unexpected number of candidate windows")
    for first in [1, 11]:
        found = total = flags = 0
        for i in range(first, first + 10):
            picks = [r for r in rows if r["video"] == "seq" + str(i) and r["answers"][0] == "handshake"]
            found += count_hits(picks, truth[i])
            total += len(truth[i])
            flags += len(picks)
        print(
            path.name,
            first,
            dict(
                found=found,
                total=total,
                flags=flags,
                precision=round(found / max(1, flags), 4),
                recall=round(found / total, 4),
                f1=round(2 * found / (flags + total), 4),
            ),
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("workbook", type=Path)
    parser.add_argument("logs", type=Path, nargs="+")
    parser.add_argument("--expected", type=int, default=236)
    args = parser.parse_args()
    truth = ground_truth(args.workbook)
    for path in args.logs:
        audit(path, truth, args.expected)
