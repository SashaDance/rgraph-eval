import json
import os
from pathlib import Path
import subprocess
import sys

from rgraph_eval.cli import main


def _sample(folder):
    folder.mkdir()
    node = {"entity_id": "x", "role": "manipulated_object", "status": "visible"}
    frames = [
        dict(frame_index=i, nodes=[node], actions=[], state_edges=[]) for i in range(2)
    ]
    points = [
        dict(frame_index=i, status="valid", world_xyz=[i, 0, 0], median_depth=1)
        for i in range(2)
    ]
    (folder / "scene_graph.json").write_text(json.dumps(dict(frames=frames)))
    (folder / "trajectory_3d.json").write_text(
        json.dumps(dict(entity_id="x", points=points))
    )


def test_batch_relative_paths_and_empty_mapping(tmp_path, monkeypatch, capsys):
    _sample(tmp_path / "clip")
    manifest = tmp_path / "pairs.json"
    manifest.write_text(
        json.dumps(
            [
                dict(id=i, reference="clip", prediction="clip", mapping=m)
                for i, m in enumerate([{"x": "x"}, {}])
            ]
        )
    )
    monkeypatch.setattr(sys, "argv", ["rgraph-eval", "--batch", str(manifest)])
    main()
    a, b = [json.loads(row) for row in capsys.readouterr().out.splitlines()]
    assert a["score"] == 1
    assert b["O"] == b["T"] == 0


def test_video_wrapper_uses_shared_image(tmp_path):
    inputs = tmp_path / "inputs"
    inputs.mkdir()
    for name in ["r.mp4", "p.mp4"]:
        (inputs / name).touch()
    docker = tmp_path / "docker"
    docker.write_text("""#!/usr/bin/env bash
set -eu
echo "$@" >> "$RGRAPH_WORK/commands"
case "$1" in
    run)
        if [[ "$*" == *"vllm/vllm-openai"* ]]; then echo server; fi
        if [[ "$*" == *" release:test score "* ]]; then echo '{"score":1}'; fi ;;
esac
""")
    docker.chmod(0o700)
    wrapper = Path(__file__).resolve().parents[1] / "evaluate_videos.sh"
    result = subprocess.run(
        [wrapper, "r.mp4", "p.mp4", "lift the cup", "trial"],
        cwd=tmp_path,
        env={
            **os.environ,
            "RGRAPH_WORK": str(tmp_path),
            "RGRAPH_IMAGE": "release:test",
            "PATH": str(tmp_path) + ":" + os.environ["PATH"],
        },
        check=True,
        capture_output=True,
        text=True,
    )
    assert json.loads(result.stdout)["score"] == 1
    commands = (tmp_path / "commands").read_text().splitlines()
    assert commands.count("stop server") == 2
    assert commands[-1].endswith(
        "release:test score /runs/trial/reference /runs/trial/prediction"
    )
    for side in ("reference", "prediction"):
        stages = [
            s.split(" release:test ")[1].split()[0]
            for s in commands[:-1]
            if s.endswith("/" + side)
        ]
        assert stages == [
            "prepare",
            "entities",
            "sam",
            "graph",
            "da3",
            "trajectory",
            "render",
            "validate",
        ]
