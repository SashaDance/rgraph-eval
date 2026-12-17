"""Fetch pinned runtime sources into the Docker build stage."""

import json
import tarfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from urllib.request import urlopen


def fetch(name, spec, folders):
    repository = spec["repository"].removeprefix("https://github.com/").removesuffix(".git")
    url = f"https://codeload.github.com/{repository}/tar.gz/{spec['commit']}"
    target = Path(name)
    with urlopen(url, timeout=180) as stream, tarfile.open(fileobj=stream, mode="r|gz") as archive:
        for member in archive:
            path = Path(member.name)
            if not member.isfile() or len(path.parts) < 2:
                continue
            if path.parts[1] not in folders and path.name != "LICENSE":
                continue
            if path.suffix not in {".py", ".yaml", ".yml", ".gz"} and path.name != "LICENSE":
                continue
            member.name = str(Path(*path.parts[1:]))
            archive.extract(member, target, filter="data")


if __name__ == "__main__":
    versions = json.loads(Path("VERSIONS.json").read_text())
    packages = {"sam3": ["sam3"], "sam2": ["sam2"], "depth_anything_3": ["src", "da3_streaming"]}
    with ThreadPoolExecutor(max_workers=3) as pool:
        jobs = [pool.submit(fetch, name, versions[name], folders) for name, folders in packages.items()]
        for job in jobs:
            job.result()
