"""Append-only request journals and automatically checked content fingerprints."""

import hashlib
import json
import os
from contextlib import contextmanager
from pathlib import Path


def file_hash(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def content_hash(value) -> str:
    raw = json.dumps(value, ensure_ascii=False, sort_keys=True).encode()
    return hashlib.sha256(raw).hexdigest()


def tree_hash(root: Path, suffixes: tuple[str, ...]) -> str:
    files = sorted(
        path
        for path in root.rglob("*")
        if path.is_file()
        and path.suffix in suffixes
        and ".git" not in path.parts
        and "__pycache__" not in path.parts
    )
    if not files:
        raise ValueError(f"No fingerprintable files found in {root}.")
    return content_hash({str(path.relative_to(root)): file_hash(path) for path in files})


def write_json(path: Path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    temporary.replace(path)


def write_jsonl(path: Path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w", encoding="utf-8") as target:
        for row in rows:
            target.write(json.dumps(row, ensure_ascii=False) + "\n")
    temporary.replace(path)


def read_jsonl(path: Path):
    with path.open(encoding="utf-8") as source:
        for number, line in enumerate(source, 1):
            if not line.strip():
                raise ValueError(f"Blank JSONL record at {path}:{number}.")
            try:
                yield json.loads(line)
            except json.JSONDecodeError as error:
                raise ValueError(f"Invalid JSONL at {path}:{number}.") from error


def journal(path: Path, *, latest_attempt=False) -> dict[str, dict]:
    """Recover only an incomplete final write, never a corrupt complete record."""
    if not path.exists():
        return {}
    with path.open("rb+") as source:
        offset = 0
        for line in source:
            if not line.endswith(b"\n"):
                source.truncate(offset)
                break
            offset += len(line)
    result = {}
    for row in read_jsonl(path):
        identifier = row["id"]
        if identifier in result and not latest_attempt:
            raise ValueError(f"Duplicate journal ID {identifier} in {path}.")
        result[identifier] = row
    return result


def append_jsonl(path: Path, row: dict):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as target:
        target.write(json.dumps(row, ensure_ascii=False) + "\n")
        target.flush()
        os.fsync(target.fileno())


def verify_files(root: Path, hashes: dict[str, str]):
    for name, expected in hashes.items():
        path = root / name
        if not path.is_file() or file_hash(path) != expected:
            raise ValueError(f"Missing or changed artifact: {path}.")


@contextmanager
def exclusive_directory(root: Path):
    import fcntl

    root.mkdir(parents=True, exist_ok=True)
    with (root / ".lock").open("a") as lock:
        try:
            fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as error:
            raise ValueError(f"Another process is writing to {root}.") from error
        try:
            yield
        finally:
            fcntl.flock(lock.fileno(), fcntl.LOCK_UN)
