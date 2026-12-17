"""Progress alignment and equations 6–10 of RGraph-Eval."""

import json
from pathlib import Path

import numpy as np

from .matching import PrefixMatcher


def _graph(root):
    data = json.loads((root / "scene_graph.json").read_text())
    frames = data["frames"]
    if not frames or data.get("frame_count", len(frames)) != len(frames):
        raise ValueError(f"{root}: expected a nonempty, complete graph")
    indices = set()
    roles = {}
    for frame in frames:
        index = frame["frame_index"] = int(frame["frame_index"])
        if index < 0 or index in indices:
            raise ValueError(f"{root}: invalid or repeated frame {index}")
        indices.add(index)
        seen = set()
        for node in frame["nodes"]:
            key = node["entity_id"]
            if (
                not isinstance(key, str)
                or not key
                or Path(key).name != key
                or key == ".."
            ):
                raise ValueError(f"Invalid track identifier {key!r}")
            if key in seen or roles.setdefault(key, node["role"]) != node["role"]:
                raise ValueError(f"{root}: duplicate or inconsistent track {key}")
            seen.add(key)
    manipulated = [k for k, v in roles.items() if v == "manipulated_object"]
    if len(manipulated) > 1:
        raise ValueError(f"{root}: expected at most one manipulated object")
    return (
        sorted(frames, key=lambda x: x["frame_index"]),
        roles,
        next(iter(manipulated), None),
    )


def _align(ref, pred):
    n = min(len(ref), len(pred), 30)

    def sample(frames):
        indices = np.rint(np.linspace(0, len(frames) - 1, n)).astype(int)
        return [frames[i] for i in indices]

    return sample(ref), sample(pred)


def _visible(frame, ids):
    return {
        ids[node["entity_id"]]
        for node in frame["nodes"]
        if node["role"] != "robot" and node["status"] == "visible"
    }


def _events(frames, ids, manipulated, kind):
    """Keep repeated changes. The first sampled frame sets the initial state."""
    events = []
    previous = None
    for frame in frames:
        current = set()
        for edge in frame["state_edges" if kind == "state" else "actions"]:
            subject = edge["subject" if kind == "state" else "actor"]
            predicate = edge["relation" if kind == "state" else "action"]
            obj = edge["object"]
            if subject not in ids or (obj is not None and obj not in ids):
                raise ValueError(
                    f"Unknown entity at frame {frame['frame_index']}: {edge}"
                )
            if manipulated is not None and manipulated in (subject, obj):
                # Empty ID is reserved for unary predicates such as open/closed.
                current.add(
                    (ids[subject], predicate, ids[obj] if obj is not None else "")
                )
        if previous is not None:
            for op, edges in (
                ("remove", previous - current),
                ("add", current - previous),
            ):
                events.extend((op, *edge) for edge in sorted(edges))
        previous = current
    return events


def _lcs(a, b):
    """Length of a longest common subsequence using a single DP row."""
    row = [0] * (len(b) + 1)
    for x in a:
        diagonal = 0
        for j, y in enumerate(b, 1):
            old = row[j]
            row[j] = diagonal + 1 if x == y else max(row[j - 1], old)
            diagonal = old
    return row[-1]


def _trajectory(root, entity):
    data = json.loads((root / "trajectory_3d.json").read_text())
    if data["entity_id"] != entity:
        raise ValueError(f"{root}: trajectory belongs to a different entity")
    points = {}
    depth = None
    for point in sorted(data["points"], key=lambda p: int(p["frame_index"])):
        index = int(point["frame_index"])
        if index in points:
            raise ValueError(f"{root}: duplicate trajectory index {index}")
        points[index] = None
        if point["status"] != "valid":
            continue
        xyz = np.asarray(point.get("world_xyz"), dtype=float)
        if xyz.shape != (3,) or not np.isfinite(xyz).all():
            continue
        points[index] = xyz
        d = point.get("median_depth")
        if depth is None and d is not None and np.isfinite(d) and d > 0:
            depth = d
    return points, depth


def _path_shape(ref, pred, pairs):
    (rp, rd), (pp, pd) = ref, pred
    valid = [
        (rp[i], pp[j])
        for i, j in pairs
        if rp.get(i) is not None and pp.get(j) is not None
    ]
    m = len(valid)
    if m < 2 or rd is None or pd is None:
        return 0.0, m
    a, b = np.asarray(valid).transpose(1, 0, 2)
    a, b = (a - a[0]) / rd, (b - b[0]) / pd
    scale = max(np.linalg.norm(a, axis=1).max(), 1e-6)

    def distances(z):
        return np.linalg.norm(z[:, None] - z[None, :], axis=2)

    error = np.abs(distances(a) - distances(b)).mean()
    return float((m / len(pairs)) * np.exp(-error / scale)), m


def score_pair(reference, prediction, *, mapping=None, matcher=None):
    """Score two extracted runs. A supplied map goes from predicted to reference IDs."""
    reference, prediction = Path(reference), Path(prediction)
    ref, rroles, rman = _graph(reference)
    pred, proles, pman = _graph(prediction)
    if mapping is not None and matcher is not None:
        raise ValueError("Supply either mapping or matcher")
    if mapping is None:
        mapping, audit = (matcher or PrefixMatcher()).match(
            reference, prediction, ref[0], pred[0]
        )
    else:
        audit = {"method": "supplied"}
    if not isinstance(mapping, dict) or any(
        p not in proles or not isinstance(r, str) or r not in rroles
        for p, r in mapping.items()
    ):
        raise ValueError(
            "Expected a mapping from prediction IDs to known reference IDs"
        )
    if len(set(mapping.values())) != len(mapping):
        raise ValueError("Mapping must be one-to-one")
    if any(
        (proles[p] == "robot") != (rroles[r] == "robot") for p, r in mapping.items()
    ):
        raise ValueError("Robot and non-robot tracks cannot correspond")

    # Disjoint namespaces prevent unmatched tracks with identical local IDs
    # (often literal role strings) from producing accidental matches.
    rid = {k: "ref/" + k for k in rroles}
    pid = {k: rid[mapping[k]] if k in mapping else "pred/" + k for k in proles}
    ref, pred = _align(ref, pred)
    pairs = [(r["frame_index"], p["frame_index"]) for r, p in zip(ref, pred)]
    visible = [(_visible(r, rid), _visible(p, pid)) for r, p in zip(ref, pred)]
    count = sum(len(a) + len(b) for a, b in visible)
    hits = sum(len(a & b) for a, b in visible)
    objects = 2 * hits / count if count else 1.0

    changes = {}
    for kind in ("state", "action"):
        a = _events(ref, rid, rman, kind)
        b = _events(pred, pid, pman, kind)
        length = _lcs(a, b)
        total = len(a) + len(b)
        changes[kind] = dict(
            reference=len(a),
            prediction=len(b),
            lcs=length,
            score=2 * length / total if total else 1.0,
        )
    relations = (changes["state"]["score"] + changes["action"]["score"]) / 2

    matched = rman is not None and mapping.get(pman) == rman
    trajectory, valid = 0.0, 0
    if matched:
        trajectory, valid = _path_shape(
            _trajectory(reference, rman), _trajectory(prediction, pman), pairs
        )
    return dict(
        O=objects,
        R=relations,
        T=trajectory,
        score=(objects + relations + trajectory) / 3,
        mapping=mapping,
        matching=audit,
        frame_pairs=pairs,
        visible_matches=hits,
        visible_total=count,
        changes=changes,
        manipulated_match=matched,
        valid_pairs=valid,
    )
