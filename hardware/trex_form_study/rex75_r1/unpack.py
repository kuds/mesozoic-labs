"""Restore byte-exact study inputs and ready-to-view R1 snapshots on a fresh checkout."""

import lzma
from hashlib import sha256
from pathlib import Path

ROOT = Path(__file__).resolve().parent
FILES = ("input/archived.xml", "input/archived.json", "rex75.xml", "rex75.step", "viewer.html")


def unpack(root=ROOT):
    for filename in FILES:
        target = root / filename
        data = lzma.decompress((root / "snapshots" / (target.name + ".xz")).read_bytes())
        if target.exists():
            if target.read_bytes() != data:
                raise FileExistsError(f"Local changes in {target}. Move that file before unpacking.")
        else:
            target.parent.mkdir(exist_ok=True)
            with target.open("xb") as output:
                output.write(data)
        print(sha256(data).hexdigest(), filename)


if __name__ == "__main__":
    unpack()
