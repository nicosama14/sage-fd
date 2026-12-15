"""Portable project configuration and integrity; no historical imports."""
import hashlib
import json
import os
from pathlib import Path

REPOSITORY = Path(__file__).resolve().parents[2]


def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8-sig'))


def write_new(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('x', encoding='utf-8') as stream:
        json.dump(value, stream, ensure_ascii=False, indent=2)
        stream.write('\n')


def sha256(path):
    result = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            result.update(block)
    return result.hexdigest()


def external_root(override=None):
    root = override or os.environ.get("SAGEFD_ARTIFACTS")
    if not root:
        raise ValueError("Supply --external-root or set SAGEFD_ARTIFACTS to a verified artifact directory")
    path = Path(root).expanduser().resolve()
    if not path.is_dir():
        raise FileNotFoundError(f"Artifact directory does not exist: {path}")
    return path


def contained(root, relative):
    root = Path(root).resolve()
    path = (root / relative).resolve()
    if not path.is_relative_to(root):
        raise ValueError('Path escapes its declared root')
    return path
