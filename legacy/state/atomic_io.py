"""Atomic JSON / file write helpers for Windows and POSIX."""

from __future__ import annotations

import json
import itertools
import os
from pathlib import Path
import threading
import time
from typing import Any

from pydantic import BaseModel


_WRITE_LOCKS_GUARD = threading.Lock()
_WRITE_LOCKS: dict[str, threading.RLock] = {}
_TEMP_COUNTER = itertools.count()


def _write_lock(path: Path) -> threading.RLock:
    key = str(path.resolve())
    with _WRITE_LOCKS_GUARD:
        return _WRITE_LOCKS.setdefault(key, threading.RLock())


def _temporary_path(path: Path) -> Path:
    """Return a short process-unique sibling that stays below Windows MAX_PATH.

    Do not derive the temporary filename from the destination filename. Deep asset
    workspaces can leave only a few characters before MAX_PATH; appending a suffix
    to ``front_pick.json`` previously produced an exactly 260-character path.
    """
    return path.parent / f".t{os.getpid():x}{next(_TEMP_COUNTER):x}"


def _replace_with_retry(src: Path, dst: Path, *, attempts: int = 8) -> None:
    """Retry transient Windows sharing violations from concurrent readers."""
    for attempt in range(attempts):
        try:
            os.replace(src, dst)
            return
        except PermissionError:
            if attempt + 1 >= attempts:
                raise
            time.sleep(min(0.25, 0.01 * (2**attempt)))


def atomic_write_text(path: Path, text: str, encoding: str = "utf-8") -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with _write_lock(path):
        tmp = _temporary_path(path)
        try:
            with open(tmp, "w", encoding=encoding, newline="\n") as f:
                f.write(text)
                f.flush()
                os.fsync(f.fileno())
            _replace_with_retry(tmp, path)
        finally:
            if tmp.exists():
                try:
                    tmp.unlink()
                except OSError:
                    pass


def atomic_write_json(path: Path, obj: BaseModel | dict[str, Any] | list[Any]) -> None:
    if isinstance(obj, BaseModel):
        text = obj.model_dump_json(indent=2)
    else:
        text = json.dumps(obj, indent=2, ensure_ascii=False)
    atomic_write_text(path, text + "\n")


def atomic_copy(src: Path, dst: Path) -> None:
    import shutil

    dst.parent.mkdir(parents=True, exist_ok=True)
    with _write_lock(dst):
        tmp = _temporary_path(dst)
        try:
            shutil.copy2(src, tmp)
            _replace_with_retry(tmp, dst)
        finally:
            if tmp.exists():
                try:
                    tmp.unlink()
                except OSError:
                    pass


def append_jsonl(path: Path, entry: BaseModel | dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if isinstance(entry, BaseModel):
        line = entry.model_dump_json()
    else:
        line = json.dumps(entry, ensure_ascii=False)
    with open(path, "a", encoding="utf-8", newline="\n") as f:
        f.write(line + "\n")
        f.flush()
        os.fsync(f.fileno())


def read_json(path: Path) -> Any:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def file_sha256(path: Path) -> str:
    import hashlib

    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()
