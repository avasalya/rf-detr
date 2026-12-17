# ------------------------------------------------------------------------
# COMET3D: built train annotations cached in memory and on disk
# Copyright (c) 2026 Ashesh Vasalya (avasalya, asheshvasalya@gmail.com). All Rights Reserved.
# Licensed under the Apache License, Version 2.0
# ------------------------------------------------------------------------
"""Built train annotations, cached so a dataset is parsed once, not once per build.

Building the serialized train split of a large manifest dataset (json parse, COCO index, per-image records) takes
minutes, and a launch builds it several times: every process of every node, the one-batch smoke run, and again at each
resolution switch of :class:`~rfdetr.training.callbacks.resolution_schedule.ResolutionScheduleCallback`. The built
state does not depend on the resolution or the transforms, so it is kept:

- in memory (the last state): a rebuild in the same process (resolution switch) reuses it;
- on disk, next to the annotation file: every later process, run and clone loads it instead of parsing the json.

The key covers everything the state is made from: the bytes of each annotation file (a manifest and all its source
files), the build options, the code that builds it (the bytes of the given source files) and the Python, numpy,
pycocotools and torchvision versions, so a changed dataset, option, builder or library never reads an old state.
A cache file ends with a checksum of the pickled state and is synced to disk under a temporary name before it is
renamed, so a reader never uses a partial or damaged file; a file that cannot be read or written is logged and
rebuilt, never fatal.
"""

from __future__ import annotations

import hashlib
import importlib.metadata
import json
import os
import pickle
import socket
import sys
import time
from collections.abc import Iterable, Sequence
from pathlib import Path
from typing import Any, BinaryIO

from rfdetr.utilities.logger import get_logger

logger = get_logger()

#: Bump when the cached tuple changes shape.
CACHE_FORMAT = 2
CACHE_DIR_NAME = ".rfdetr_annotation_cache"
#: Environment variable that moves the disk cache; ``off`` disables it (the in-memory one stays).
CACHE_DIR_ENV = "RFDETR_ANNOTATION_CACHE_DIR"
#: Cache files kept per directory (newest first); older ones are deleted when a new one is written.
KEEP_FILES = 4
#: A temporary file older than this was left by a killed writer and is deleted.
STALE_TMP_S = 3600
#: Name of a per-source manifest; equal to ``rfdetr.datasets.coco_manifest.MANIFEST_NAME`` (a test checks it), not
#: imported so this module stays free of pycocotools.
MANIFEST_NAME = "manifest.json"
DIGEST_CHUNK = 1 << 24
#: Length of the checksum written after the pickled state (hex characters).
CHECKSUM_HEX = 64

_memory: dict[str, Any] = {}
_digests: dict[tuple[str, int, int, int, int], str] = {}


def annotation_files(ann_file: str | Path) -> list[Path]:
    """The files a split's annotations are read from: a manifest and its source files, or the one json.

    Args:
        ann_file: Annotation json or ``manifest.json``.

    Returns:
        The files, the given one first.

    Examples:
        >>> import tempfile
        >>> root = Path(tempfile.mkdtemp())
        >>> _ = (root / "a.json").write_text("{}")
        >>> _ = (root / "manifest.json").write_text(json.dumps({"sources": [{"file": "a.json"}]}))
        >>> [path.name for path in annotation_files(root / "manifest.json")]
        ['manifest.json', 'a.json']
        >>> [path.name for path in annotation_files(root / "a.json")]
        ['a.json']
    """
    ann_file = Path(ann_file)
    if ann_file.name != MANIFEST_NAME:
        return [ann_file]
    sources = json.loads(ann_file.read_text())["sources"]
    return [ann_file] + [ann_file.parent / entry["file"] for entry in sources]


def file_digest(path: Path) -> str:
    """blake2b of a file's bytes, computed once per process for each (path, size, mtime, ctime, inode).

    Examples:
        >>> import tempfile
        >>> path = Path(tempfile.mkdtemp()) / "a.json"
        >>> _ = path.write_text("{}")
        >>> file_digest(path) == hashlib.blake2b(b"{}").hexdigest()
        True
    """
    stat = path.stat()
    identity = (str(path.resolve()), stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns, stat.st_ino)
    if identity not in _digests:
        digest = hashlib.blake2b()
        with path.open("rb") as file:
            for chunk in iter(lambda: file.read(DIGEST_CHUNK), b""):
                digest.update(chunk)
        _digests[identity] = digest.hexdigest()
    return _digests[identity]


def library_versions() -> list[tuple[str, str]]:
    """Python and the versions of the libraries whose objects or code are in the built state.

    Examples:
        >>> [name for name, _ in library_versions()]
        ['python', 'numpy', 'pycocotools', 'torchvision']
    """
    versions = [("python", ".".join(map(str, sys.version_info[:3])))]
    for name in ("numpy", "pycocotools", "torchvision"):
        try:
            versions.append((name, importlib.metadata.version(name)))
        except importlib.metadata.PackageNotFoundError:
            versions.append((name, "missing"))
    return versions


def cache_key(ann_file: str | Path, options: dict[str, Any], code_files: Iterable[str | Path]) -> str:
    """Key of a built state: annotation file contents, build options, builder code and library versions.

    Args:
        ann_file: Annotation json or ``manifest.json``.
        options: Build options that change the state; values must have a stable ``repr``.
        code_files: Source files of the code that builds the state; their bytes are part of the key.

    Returns:
        Hex sha256.

    Examples:
        >>> import tempfile
        >>> root = Path(tempfile.mkdtemp())
        >>> _ = (root / "a.json").write_text("{}")
        >>> key = cache_key(root / "a.json", {"masks": False}, [])
        >>> key == cache_key(root / "a.json", {"masks": False}, [])
        True
        >>> key == cache_key(root / "a.json", {"masks": True}, [])
        False
    """
    digest = hashlib.sha256(f"format={CACHE_FORMAT}".encode())
    for path in annotation_files(ann_file):
        digest.update(f"|{path.resolve()}|{file_digest(path)}".encode())
    digest.update(("|" + repr(sorted(options.items()))).encode())
    digest.update(("|" + repr(library_versions())).encode())
    for path in [Path(__file__), *map(Path, code_files)]:
        digest.update(b"|" + Path(path).read_bytes())
    return digest.hexdigest()


def cache_dir(ann_file: str | Path, configured: str | None = None) -> Path | None:
    """Disk cache directory of a split: ``$RFDETR_ANNOTATION_CACHE_DIR`` or one next to the annotation file.

    Args:
        ann_file: Annotation json or ``manifest.json``.
        configured: Value of ``$RFDETR_ANNOTATION_CACHE_DIR``; ``None`` reads the environment.

    Returns:
        The directory, or ``None`` when the setting is ``off``.

    Examples:
        >>> cache_dir("/data/annotations/train/manifest.json", configured="")
        PosixPath('/data/annotations/train/.rfdetr_annotation_cache')
        >>> cache_dir("/data/annotations/train/manifest.json", configured="/scratch/cache")
        PosixPath('/scratch/cache')
        >>> cache_dir("/data/annotations/train/manifest.json", configured="off") is None
        True
    """
    if configured is None:
        configured = os.environ.get(CACHE_DIR_ENV, "")
    if configured.lower() == "off":
        return None
    return Path(configured) if configured else Path(ann_file).parent / CACHE_DIR_NAME


def load_state(key: str, directory: Path | None) -> Any | None:
    """The cached state of ``key``: from memory, else from disk; ``None`` when neither has it.

    Examples:
        >>> import tempfile
        >>> logger.disabled = True  # the log lines are not part of the example
        >>> directory = Path(tempfile.mkdtemp())
        >>> load_state("k", directory) is None
        True
        >>> store_state("k", ("state",), directory, write=True)
        >>> _memory.clear()
        >>> load_state("k", directory)
        ('state',)
        >>> logger.disabled = False
    """
    if key in _memory:
        logger.info("Train annotations: built state reused from memory (%s)", key[:12])
        return _memory[key]
    if directory is None:
        return None
    path = directory / f"{key}.pkl"
    if not path.is_file():
        return None
    try:
        data = path.read_bytes()
        payload, stored = memoryview(data)[:-CHECKSUM_HEX], bytes(data[-CHECKSUM_HEX:])
        if len(data) <= CHECKSUM_HEX or _checksum(payload).hexdigest().encode() != stored:
            raise ValueError("checksum mismatch (partial or damaged file)")
        state = pickle.loads(payload)
    except Exception as error:  # noqa: BLE001 - any unreadable cache file is rebuilt, never fatal
        logger.warning("Train annotations: cache %s unreadable (%s); building from the json", path, error)
        return None
    logger.info("Train annotations: built state loaded from %s", path)
    _memory.clear()
    _memory[key] = state
    return state


def store_state(key: str, state: Any, directory: Path | None, write: bool) -> None:
    """Keep ``state`` in memory (only the last one) and, with ``write``, on disk.

    The file is written under a temporary name and renamed, so readers never see a partial file; older files beyond
    :data:`KEEP_FILES` are deleted. A failed write is logged, not raised.

    Args:
        key: :func:`cache_key` of the state.
        state: Picklable built state.
        directory: Disk cache directory, or ``None`` for memory only.
        write: Write the disk file (one process per run should, e.g. global rank 0).

    Examples:
        >>> import tempfile
        >>> logger.disabled = True  # the log line is not part of the example
        >>> directory = Path(tempfile.mkdtemp())
        >>> store_state("k", [1], directory, write=True)
        >>> sorted(path.name for path in directory.iterdir())
        ['k.pkl']
        >>> logger.disabled = False
    """
    _memory.clear()
    _memory[key] = state
    if directory is None or not write:
        return
    path = directory / f"{key}.pkl"
    temporary = directory / f".{key}.{socket.gethostname()}.{os.getpid()}.tmp"
    try:
        directory.mkdir(parents=True, exist_ok=True)
        with temporary.open("wb") as file:
            writer = _ChecksumWriter(file)
            pickle.dump(state, writer, protocol=pickle.HIGHEST_PROTOCOL)
            file.write(writer.checksum.hexdigest().encode())
            file.flush()
            os.fsync(file.fileno())
        os.replace(temporary, path)
        logger.info("Train annotations: built state cached at %s (%.1f MB)", path, path.stat().st_size / 1e6)
        _prune(directory, keep=path)
    except Exception as error:  # noqa: BLE001 - a failed write never stops training
        logger.warning("Train annotations: cache write to %s failed (%s); training goes on", path, error)
        try:
            temporary.unlink(missing_ok=True)
        except OSError:
            pass


def _prune(directory: Path, keep: Path) -> None:
    """Delete cache files beyond the newest :data:`KEEP_FILES` (``keep`` always stays).

    Examples:
        >>> import tempfile, time
        >>> directory = Path(tempfile.mkdtemp())
        >>> for index in range(KEEP_FILES + 2):
        ...     path = directory / f"{index}.pkl"
        ...     _ = path.write_bytes(b"x")
        ...     os.utime(path, (index, index))
        >>> _prune(directory, keep=directory / "0.pkl")
        >>> sorted(path.name for path in directory.iterdir())
        ['0.pkl', '3.pkl', '4.pkl', '5.pkl']
    """
    for temporary in directory.glob(".*.tmp"):  # left by a process killed while writing
        if time.time() - _mtime(temporary) > STALE_TMP_S:
            temporary.unlink(missing_ok=True)
    files = sorted(directory.glob("*.pkl"), key=_mtime, reverse=True)
    newest: Sequence[Path] = [path for path in files if path != keep][: KEEP_FILES - 1]
    for path in files:
        if path != keep and path not in newest:
            path.unlink(missing_ok=True)


def _mtime(path: Path) -> float:
    """Modification time, or 0 for a file another process removed meanwhile.

    Examples:
        >>> _mtime(Path("/nonexistent/file"))
        0.0
    """
    try:
        return path.stat().st_mtime
    except OSError:
        return 0.0


def _checksum(data: bytes | memoryview = b"") -> Any:
    """The checksum stored after the pickled state (blake2b, 32 bytes, written as 64 hex characters).

    Examples:
        >>> len(_checksum(b"x").hexdigest()) == CHECKSUM_HEX
        True
    """
    return hashlib.blake2b(data, digest_size=CHECKSUM_HEX // 2)


class _ChecksumWriter:
    """File wrapper for :func:`pickle.dump` that checksums every byte it writes.

    Examples:
        >>> import io
        >>> buffer = io.BytesIO()
        >>> writer = _ChecksumWriter(buffer)
        >>> _ = writer.write(b"abc")
        >>> buffer.getvalue(), writer.checksum.hexdigest() == _checksum(b"abc").hexdigest()
        (b'abc', True)
    """

    def __init__(self, file: BinaryIO) -> None:
        self.file = file
        self.checksum = _checksum()

    def write(self, data: Any) -> int:
        self.checksum.update(data)
        return self.file.write(data)
