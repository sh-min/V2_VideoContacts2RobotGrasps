"""Read and identify the numerical inputs shared between grasp stages."""
import hashlib
from pathlib import Path

import numpy as np


def digest(path):
    checksum = hashlib.sha256()
    with Path(path).open("rb") as source:
        for block in iter(lambda: source.read(1024 * 1024), b""):
            checksum.update(block)
    return checksum.hexdigest()


def save_npz(path, fields):
    path = Path(path)
    if path.suffix != ".npz":
        raise ValueError("Choose an .npz output file")
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("xb") as output:
        try:
            np.savez_compressed(output, **fields)
        except BaseException:
            path.unlink(missing_ok=True)
            raise
