"""Temporal evidence for possible changes of holder. No candidate confirms ownership."""

from collections import defaultdict


def transfers(frames):
    history = defaultdict(list)
    out = []
    for frame in frames:
        t = frame["t"]
        for item in frame["items"]:
            scored = sorted(item["scores"], key=lambda r: -r["value"])
            if not scored:
                continue
            possible = [r for r in scored if r["value"] >= 0.62 and r["distance"] <= 0.17]
            if not possible or len(possible) > 2:
                continue
            confident = [r for r in possible if r["value"] >= 0.8 and r["distance"] <= 0.12]
            shared = len(possible) == 2
            if not shared and len(confident) != 1:
                continue
            oid = item["object_id"]
            path = history[oid]
            if path and (t - path[-1][0] > 0.42 or path[-1][2] != item["label"]):
                path.clear()
            ids = tuple(sorted(r["person"] for r in possible))
            path.append((t, ids, item["label"], item))
            del path[:-12]
            if shared or len(path) < 5:
                continue
            after = ids[0]
            j = len(path) - 1
            while j >= 0 and path[j][1] == (after,):
                j -= 1
            if j < 2 or j > len(path) - 3 or len(path[j][1]) != 2 or after not in path[j][1]:
                continue
            before = next(p for p in path[j][1] if p != after)
            k = j
            while k >= 0 and path[k][1] == path[j][1]:
                k -= 1
            if k < 1 or path[k][1] != (before,) or path[k - 1][1] != (before,):
                continue
            central = path[j][3]
            out.append(
                dict(
                    kind="transferReview",
                    label=item["label"],
                    t=path[j][0],
                    start=path[k - 1][0],
                    end=t,
                    x=central["x"],
                    y=central["y"],
                    scale=central["scale"],
                    object_id=oid,
                    from_id=before,
                    to_id=after,
                    verified=False,
                    source="Holding classifier and tracked wrists",
                )
            )
            path.clear()
    return out
