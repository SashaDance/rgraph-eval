import json
import math

import numpy as np
import pytest
from PIL import Image

from rgraph_eval import PrefixMatcher, score_pair
from rgraph_eval.score import _align, _events, _lcs, _path_shape


def run(root, states, *, obj="cup", actions=None):
    root.mkdir()
    nodes = [
        dict(entity_id="arm", role="robot", status="visible"),
        dict(entity_id=obj, role="manipulated_object", status="visible"),
        dict(entity_id="tray", role="target", status="visible"),
    ]
    frames, points = [], []
    for i, state in enumerate(states):
        edge = dict(subject=obj, relation=state, object="tray")
        if state in ("open", "closed"):
            edge["object"] = None
        active = []
        if actions and actions[i]:
            active.append(dict(actor="arm", action=actions[i], object=obj))
        frames.append(
            dict(
                frame_index=i,
                nodes=nodes,
                state_edges=[edge] if state else [],
                actions=active,
            )
        )
        points.append(
            dict(frame_index=i, world_xyz=[i, 0, 0], status="valid", median_depth=1)
        )
    (root / "scene_graph.json").write_text(json.dumps(dict(frames=frames[::-1])))
    (root / "trajectory_3d.json").write_text(
        json.dumps(dict(entity_id=obj, points=points[::-1]))
    )
    return root


def test_identical_after_renaming_and_sorting(tmp_path):
    states = ["on", "open", "closed", "on"]
    a = run(tmp_path / "r", states)
    b = run(tmp_path / "p", states, obj="x")
    result = score_pair(a, b, mapping={"x": "cup", "arm": "arm", "tray": "tray"})
    assert result["score"] == 1
    assert result["changes"]["state"]["lcs"] == 6
    assert result["frame_pairs"] == [(i, i) for i in range(4)]


def test_unmatched_role_ids_never_match(tmp_path):
    a = run(tmp_path / "r", ["on", None], actions=["grab", None])
    b = run(tmp_path / "p", ["on", None], actions=["grab", None])
    result = score_pair(a, b, mapping={"tray": "tray", "arm": "arm"})
    assert result["O"] == 0.5
    assert result["T"] == result["R"] == 0
    assert result["score"] == pytest.approx(1 / 6)
    with pytest.raises(ValueError, match="one-to-one"):
        score_pair(a, b, mapping={"cup": "cup", "tray": "cup"})
    with pytest.raises(ValueError, match="Robot"):
        score_pair(a, b, mapping={"arm": "cup"})
    with pytest.raises(ValueError, match="known"):
        score_pair(a, b, mapping={"ghost": "tray"})


def test_lcs_counts_repetitions_and_order(tmp_path):
    a = run(
        tmp_path / "r",
        [None, "on", None, "on", None],
        actions=[None, "lift", None, "place", None],
    )
    b = run(
        tmp_path / "p",
        [None, "on", None, None, None],
        actions=[None, "place", None, "lift", None],
    )
    result = score_pair(a, b, mapping={x: x for x in ("arm", "cup", "tray")})
    assert result["changes"]["state"]["score"] == pytest.approx(4 / 6)
    assert result["changes"]["action"]["score"] == 0.5
    assert result["R"] == pytest.approx((4 / 6 + 0.5) / 2)
    assert _lcs("abba", "baba") == 3


def test_events_include_direction_and_endpoints():
    e = dict(subject="x", relation="on", object="y")
    frames = [
        {"state_edges": [e]},
        {"state_edges": [{**e, "subject": "y", "object": "x"}]},
    ]
    assert _events(frames, {"x": "a", "y": "b"}, "x", "state") == [
        ("remove", "a", "on", "b"),
        ("add", "b", "on", "a"),
    ]


def test_empty_visibility_and_changes(tmp_path):
    root = run(tmp_path / "r", [None])
    file = root / "scene_graph.json"
    data = json.loads(file.read_text())
    for node in data["frames"][0]["nodes"]:
        node["status"] = "not_visible"
    file.write_text(json.dumps(data))
    result = score_pair(root, root, mapping={})
    assert result["O"] == result["R"] == 1
    assert result["T"] == 0


def test_progress_sampling_and_coverage():
    a, b = _align(list(range(45)), list(range(93)))
    assert len(a) == len(b) == 30
    assert a[0] == b[0] == 0 and a[-1] == 44 and b[-1] == 92
    assert _align([0, 1, 2], list(range(7))) == ([0, 1, 2], [0, 3, 6])
    ref = ({0: [0, 0, 0], 1: [1, 0, 0], 2: [2, 0, 0]}, 1)
    pred = ({3: [9, 9, 9], 7: [9, 13, 9]}, 2)
    pairs = [(0, 3), (1, 5), (2, 7)]
    assert _path_shape(ref, pred, pairs) == (2 / 3, 2)
    assert _path_shape(ref, pred, pairs[:2]) == (0, 1)
    assert _path_shape(ref, (pred[0], None), pairs) == (0, 2)
    # Off-diagonal errors of 2, reference extent 2, m=2.
    t, _ = _path_shape(ref, (pred[0], 1), pairs)
    assert t == pytest.approx(2 / 3 * math.exp(-0.5))


def test_invalid_or_missing_points_keep_frame_grid(tmp_path):
    a = run(tmp_path / "r", [None] * 4)
    b = run(tmp_path / "p", [None] * 4)
    file = b / "trajectory_3d.json"
    data = json.loads(file.read_text())
    data["points"].pop(2)
    data["points"][1]["world_xyz"] = None
    file.write_text(json.dumps(data))
    result = score_pair(a, b, mapping={"cup": "cup"})
    assert result["T"] == 0.5
    assert result["valid_pairs"] == 2


def test_matching_uses_only_prefix_and_both_signals(tmp_path, monkeypatch):
    a = run(tmp_path / "r", [None, "on"])
    b = run(tmp_path / "p", [None, "on"])
    for root in (a, b):
        name = "frame_000000.png"
        (root / "frames").mkdir()
        Image.new("RGB", (30, 10), "green").save(root / "frames" / name)
        for i, key in enumerate(("arm", "cup", "tray")):
            folder = root / "masks" / key
            folder.mkdir(parents=True)
            mask = Image.new("L", (30, 10))
            mask.paste(255, (10 * i, 0, 10 * i + 10, 10))
            mask.save(folder / name)
    matcher = PrefixMatcher()
    # The cup is semantically compatible only with the spatially disjoint tray.
    features = np.eye(3)[[0, 2, 2, 0, 1, 2]]
    monkeypatch.setattr(matcher, "_encode", lambda crops: features)
    result = score_pair(a, b, matcher=matcher)
    assert result["mapping"] == {"arm": "arm", "tray": "tray"}
    assert result["T"] == 0
    assert result["O"] == 0.5
