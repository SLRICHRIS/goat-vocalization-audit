"""Record hashes of the actual resolved Linux x86-64 Python 3.12 wheels."""

import hashlib
import sys
from email.parser import BytesParser
from pathlib import Path
from zipfile import ZipFile


def lock(wheels):
    entries = {}
    for path in sorted(wheels.glob("*.whl")):
        with ZipFile(path) as package:
            (meta,) = [s for s in package.namelist() if s.endswith(".dist-info/METADATA")]
            info = BytesParser().parsebytes(package.read(meta))
        name, version = info["Name"], info["Version"]
        if name.lower() in entries:
            raise ValueError(f"Use a clean directory. Duplicate wheel for {name}")
        with path.open("rb") as stream:
            digest = hashlib.file_digest(stream, "sha256").hexdigest()
        entries[name.lower()] = f"{name}=={version} --hash=sha256:{digest}"
    if not entries:
        raise ValueError("No wheels found")
    print("# CPython 3.12, Linux x86-64. Rebuild instructions in environment/README.md.")
    for key in sorted(entries):
        print(entries[key])


if __name__ == "__main__":
    lock(Path(sys.argv[1]))
