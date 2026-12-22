"""Hash raw trajectory artifacts before launching any external evaluator."""

import hashlib
import json
import sys
from pathlib import Path

FILES = ("config.json", "summary.json", "segments.jsonl", "branch.pt")


def digest(file):
    with file.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def verify(folder):
    meta = json.loads((folder / "seal.json").read_bytes())
    if meta != {f: digest(folder / f) for f in FILES}:
        raise ValueError("trajectory failed SHA256 verification")
    return digest(folder / "seal.json")


def seal(folder):
    meta = {f: digest(folder / f) for f in FILES}
    with (folder / "seal.json").open("x") as stream:
        json.dump(meta, stream, sort_keys=True)
    return verify(folder)


if __name__ == "__main__":
    for path in sys.argv[1:]:
        print(path, seal(Path(path)))
