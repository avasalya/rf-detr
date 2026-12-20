# ------------------------------------------------------------------------
# COMET3D: tests for the cached train annotations
# Copyright (c) 2026 Ashesh Vasalya (avasalya, asheshvasalya@gmail.com). All Rights Reserved.
# Licensed under the Apache License, Version 2.0
# ------------------------------------------------------------------------
"""``CocoDetection(serialize_annotations=True)`` built once: later builds load the same state from memory or disk."""

from __future__ import annotations

import json
import os
from collections.abc import Iterator
from pathlib import Path
from typing import Any
from unittest.mock import patch

import pytest

from rfdetr.datasets import coco_cache, coco_manifest
from rfdetr.datasets.coco import CocoDetection, SerializedRecords
from tests.datasets.test_coco_serialized import assert_same_sample, write_keypoint_coco

KWARGS: dict[str, Any] = dict(transforms=None, include_keypoints=True, num_keypoints_per_class=[133],
                              remap_category_ids=True, serialize_annotations=True)


@pytest.fixture(autouse=True)
def fresh_cache(monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    """Each test starts with an empty in-memory cache and the disk cache next to its annotation file."""
    monkeypatch.delenv(coco_cache.CACHE_DIR_ENV, raising=False)
    coco_cache._memory.clear()
    coco_cache._digests.clear()
    with patch("rfdetr.datasets.coco._is_launcher_main_process", return_value=True):  # this process writes
        yield
    coco_cache._memory.clear()


def build(directory: Path, ann_file: Path, **kwargs: Any) -> tuple[CocoDetection, int]:
    """Build the serialized split; return it and how many times the records were built (0 = cache hit).

    Examples:
        >>> import tempfile
        >>> directory = Path(tempfile.mkdtemp())
        >>> dataset, built = build(directory, write_keypoint_coco(directory))  # doctest: +ELLIPSIS
        loading annotations into memory...
        >>> len(dataset), built
        (3, 1)
    """
    calls = []
    original = SerializedRecords.__init__

    def counting(self: SerializedRecords, items: Any) -> None:
        calls.append(len(items))
        original(self, items)

    # patch the method, not the class: pickling the cached state needs the module's class to be the real one
    with patch.object(SerializedRecords, "__init__", counting):
        dataset = CocoDetection(directory, ann_file, **{**KWARGS, **kwargs})
    return dataset, len(calls)


def cache_files(ann_file: Path) -> list[str]:
    """Names of the disk cache files next to ``ann_file``.

    Examples:
        >>> cache_files(Path("/nonexistent/annotations.json"))
        []
    """
    directory = ann_file.parent / coco_cache.CACHE_DIR_NAME
    return sorted(path.name for path in directory.glob("*.pkl")) if directory.is_dir() else []


def assert_same_dataset(expected: CocoDetection, actual: CocoDetection) -> None:
    """Same ids, label maps, image metadata and samples.

    Examples:
        >>> import tempfile
        >>> directory = Path(tempfile.mkdtemp())
        >>> dataset, _ = build(directory, write_keypoint_coco(directory))  # doctest: +ELLIPSIS
        loading annotations into memory...
        >>> assert_same_dataset(dataset, dataset)
    """
    assert (actual.ids, actual.cat2label, actual.label2cat) == (expected.ids, expected.cat2label, expected.label2cat)
    assert (actual.coco.imgs, actual.coco.cats) == (expected.coco.imgs, expected.coco.cats)
    for index in range(len(expected)):
        assert_same_sample(expected[index], actual[index])


class TestBuildOnce:
    def test_first_build_writes_one_cache_file(self, tmp_path: Path) -> None:
        ann_file = write_keypoint_coco(tmp_path)
        _, built = build(tmp_path, ann_file)
        assert (built, len(cache_files(ann_file))) == (1, 1)

    def test_rebuild_in_the_same_process_reuses_memory(self, tmp_path: Path) -> None:
        ann_file = write_keypoint_coco(tmp_path)
        first, _ = build(tmp_path, ann_file)
        second, built = build(tmp_path, ann_file, draft_size=64)
        assert built == 0
        assert_same_dataset(first, second)

    def test_new_process_loads_from_disk(self, tmp_path: Path) -> None:
        ann_file = write_keypoint_coco(tmp_path)
        first, _ = build(tmp_path, ann_file)
        coco_cache._memory.clear()
        with patch("rfdetr.datasets.coco.load_manifest_coco") as manifest, patch(
            "torchvision.datasets.CocoDetection.__init__"
        ) as parse:
            second, built = build(tmp_path, ann_file)
        assert (built, manifest.call_count, parse.call_count) == (0, 0, 0)
        assert_same_dataset(first, second)

    def test_cached_dataset_keeps_its_own_transforms(self, tmp_path: Path) -> None:
        ann_file = write_keypoint_coco(tmp_path)
        build(tmp_path, ann_file)
        second, _ = build(tmp_path, ann_file, transforms="new", draft_size=48)
        assert (second._transforms, second._draft_size) == ("new", 48)

    def test_unserialized_split_is_not_cached(self, tmp_path: Path) -> None:
        ann_file = write_keypoint_coco(tmp_path)
        build(tmp_path, ann_file, serialize_annotations=False)
        assert (coco_cache._memory, cache_files(ann_file)) == ({}, [])


class TestNeverStale:
    def test_same_size_same_time_edit_rebuilds(self, tmp_path: Path) -> None:
        ann_file = write_keypoint_coco(tmp_path)
        build(tmp_path, ann_file)
        before = ann_file.stat()
        data = json.loads(ann_file.read_text())
        data["annotations"][0]["bbox"] = [2.0, 2.0, 9.5, 7.25]
        ann_file.write_text(json.dumps(data))
        os.utime(ann_file, ns=(before.st_atime_ns, before.st_mtime_ns))
        assert (ann_file.stat().st_size, ann_file.stat().st_mtime_ns) == (before.st_size, before.st_mtime_ns)
        changed, built = build(tmp_path, ann_file)
        assert built == 1
        assert changed[0][1]["boxes"][0, 0].item() == 2.0

    def test_touched_but_unchanged_file_still_hits(self, tmp_path: Path) -> None:
        ann_file = write_keypoint_coco(tmp_path)
        build(tmp_path, ann_file)
        coco_cache._memory.clear()
        stat = ann_file.stat()
        os.utime(ann_file, ns=(stat.st_atime_ns, stat.st_mtime_ns + 1_000_000_000))
        _, built = build(tmp_path, ann_file)
        assert built == 0

    def test_library_versions_are_in_the_key(self, tmp_path: Path) -> None:
        ann_file = write_keypoint_coco(tmp_path)
        key = coco_cache.cache_key(ann_file, {}, [])
        with patch.object(coco_cache, "library_versions", return_value=[("numpy", "0")]):
            assert coco_cache.cache_key(ann_file, {}, []) != key

    def test_changed_option_rebuilds(self, tmp_path: Path) -> None:
        ann_file = write_keypoint_coco(tmp_path)
        build(tmp_path, ann_file)
        (first_file,) = cache_files(ann_file)
        _, built = build(tmp_path, ann_file, include_masks=True)
        (second_file,) = cache_files(ann_file)  # the other key's file is deleted: one cache file per directory
        assert (built, second_file != first_file) == (1, True)

    def test_changed_builder_code_rebuilds(self, tmp_path: Path) -> None:
        ann_file = write_keypoint_coco(tmp_path)
        build(tmp_path, ann_file)
        coco_cache._memory.clear()
        with patch.object(coco_cache, "CACHE_FORMAT", coco_cache.CACHE_FORMAT + 1):
            _, built = build(tmp_path, ann_file)
        assert built == 1

    def test_unreadable_cache_file_rebuilds(self, tmp_path: Path) -> None:
        ann_file = write_keypoint_coco(tmp_path)
        first, _ = build(tmp_path, ann_file)
        coco_cache._memory.clear()
        (name,) = cache_files(ann_file)
        (ann_file.parent / coco_cache.CACHE_DIR_NAME / name).write_bytes(b"truncated")
        second, built = build(tmp_path, ann_file)
        assert built == 1
        assert_same_dataset(first, second)


    def test_damaged_cache_file_rebuilds(self, tmp_path: Path) -> None:
        ann_file = write_keypoint_coco(tmp_path)
        first, _ = build(tmp_path, ann_file)
        coco_cache._memory.clear()
        (name,) = cache_files(ann_file)
        path = ann_file.parent / coco_cache.CACHE_DIR_NAME / name
        data = bytearray(path.read_bytes())
        data[len(data) // 2] ^= 0xFF
        path.write_bytes(bytes(data))
        second, built = build(tmp_path, ann_file)
        assert built == 1
        assert_same_dataset(first, second)


    def test_load_streams_the_file(self, tmp_path: Path) -> None:
        ann_file = write_keypoint_coco(tmp_path)
        first, _ = build(tmp_path, ann_file)
        key = next(iter(coco_cache._memory))
        coco_cache._memory.clear()
        directory = ann_file.parent / coco_cache.CACHE_DIR_NAME
        with patch.object(Path, "read_bytes", side_effect=AssertionError("whole-file read")):
            state = coco_cache.load_state(key, directory)
        assert state is not None and state[1] == first.ids

    def test_trailing_bytes_are_rejected(self, tmp_path: Path) -> None:
        ann_file = write_keypoint_coco(tmp_path)
        build(tmp_path, ann_file)
        coco_cache._memory.clear()
        (name,) = cache_files(ann_file)
        with (ann_file.parent / coco_cache.CACHE_DIR_NAME / name).open("ab") as file:
            file.write(b"x")
        _, built = build(tmp_path, ann_file)
        assert built == 1


class TestCacheLocation:
    def test_off_writes_nothing(self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setenv(coco_cache.CACHE_DIR_ENV, "off")
        ann_file = write_keypoint_coco(tmp_path)
        build(tmp_path, ann_file)
        assert cache_files(ann_file) == []

    def test_configured_directory(self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setenv(coco_cache.CACHE_DIR_ENV, str(tmp_path / "shared"))
        ann_file = write_keypoint_coco(tmp_path)
        build(tmp_path, ann_file)
        assert len(list((tmp_path / "shared").glob("*.pkl"))) == 1

    def test_only_the_writer_writes(self, tmp_path: Path) -> None:
        ann_file = write_keypoint_coco(tmp_path)
        with patch("rfdetr.datasets.coco._is_launcher_main_process", return_value=False):
            _, built = build(tmp_path, ann_file)
        assert (built, cache_files(ann_file)) == (1, [])

    def test_unwritable_directory_does_not_stop_the_build(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        blocker = tmp_path / "file"
        blocker.write_text("")
        monkeypatch.setenv(coco_cache.CACHE_DIR_ENV, str(blocker / "cache"))
        ann_file = write_keypoint_coco(tmp_path)
        dataset, built = build(tmp_path, ann_file)
        assert (built, len(dataset)) == (1, 3)

    def test_manifest_key_covers_its_source_files(self, tmp_path: Path) -> None:
        source = write_keypoint_coco(tmp_path)
        manifest = tmp_path / coco_manifest.MANIFEST_NAME
        manifest.write_text(json.dumps({"sources": [{"file": source.name}]}))
        key = coco_cache.cache_key(manifest, {}, [])
        source.write_text(source.read_text().replace('"area": 53.1', '"area": 53.2'))
        assert coco_cache.cache_key(manifest, {}, []) != key

    def test_manifest_name_matches_the_loader(self) -> None:
        assert coco_cache.MANIFEST_NAME == coco_manifest.MANIFEST_NAME
