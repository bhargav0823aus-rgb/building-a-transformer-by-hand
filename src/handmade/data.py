"""Training text: the source code of the Python standard library already on this machine.

Nothing is downloaded. Whole files go to train, validation or test, chosen by a hash of the path,
so no file is split between them.
"""
import hashlib
import sysconfig
from pathlib import Path

SKIP = {"site-packages", "test", "tests", "idlelib", "__pycache__", "encodings", "pydoc_data", "lib2to3"}


def load_corpus():
    root = Path(sysconfig.get_paths()["stdlib"])
    splits = {"train": [], "val": [], "test": []}
    for path in sorted(root.rglob("*.py")):
        relative = path.relative_to(root)
        if SKIP & set(relative.parts):
            continue
        try:
            text = path.read_text(encoding="utf-8")
        except UnicodeDecodeError:
            continue
        bucket = int(hashlib.md5(relative.as_posix().encode()).hexdigest(), 16) % 10
        splits["val" if bucket == 0 else "test" if bucket == 1 else "train"].append(text)
    return {name: "\n".join(texts) for name, texts in splits.items()}
