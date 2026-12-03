# This file is part of lsst-images.
#
# Developed for the LSST Data Management System.
# This product includes software developed by the LSST Project
# (https://www.lsst.org).
# See the COPYRIGHT file at the top-level directory of this distribution
# for details of code ownership.
#
# Use of this source code is governed by a 3-clause BSD-style
# license that can be found in the LICENSE file.
"""Tests for reading arrays from a FITS archive in several threads."""

from __future__ import annotations

import dataclasses
import io
import os
import threading
import time
from concurrent.futures import Future, ThreadPoolExecutor
from pathlib import Path
from types import EllipsisType
from typing import Any, ClassVar

import astropy
import astropy.io.fits
import numpy as np
import pytest
from packaging.version import Version

from lsst.images.fits import FitsInputArchive, FitsOutputArchive
from lsst.images.fits._input_archive import _RangeStreamProxy
from lsst.images.serialization import ArchiveTree, ArrayReferenceModel, InputArchive


class _TinyTree(ArchiveTree):
    """Minimal concrete ArchiveTree for low-level archive writes."""

    SCHEMA_NAME: ClassVar[str] = "test_fits_input_archive"
    SCHEMA_VERSION: ClassVar[str] = "1.0.0"
    MIN_READ_VERSION: ClassVar[int] = 1
    PUBLIC_TYPE: ClassVar[type] = object

    def deserialize(
        self, archive: InputArchive[Any], **kwargs: Any
    ) -> _TinyTree:  # pragma: no cover - never invoked
        raise NotImplementedError()


class _YieldingStream(io.BytesIO):
    """An in-memory stream that lets other threads run after every seek.

    A read from a real file or a remote object releases the GIL, so another
    thread can move a shared stream between one thread's seek and the read
    that follows it.  Sleeping here makes that interleaving happen every
    time instead of occasionally.
    """

    def seek(self, offset: int, whence: int = os.SEEK_SET, /) -> int:
        position = super().seek(offset, whence)
        time.sleep(0.001)
        return position


def _write_arrays(
    arrays: list[np.ndarray],
    tmp_path: Path,
    *,
    compressed: bool = True,
    tile_shape: tuple[int, ...] | None = None,
    tile_shapes: list[tuple[int, ...] | None] | None = None,
) -> tuple[Path, list[ArrayReferenceModel]]:
    """Write each array to its own HDU of a new archive, compressed in tiles
    of ``tile_shape``, or of the matching entry of ``tile_shapes``.
    """
    filename = tmp_path / "arrays.fits"
    names = [f"array{n}" for n in range(len(arrays))]
    if tile_shapes is None:
        tile_shapes = [tile_shape] * len(arrays)
    compression_options = None if compressed else dict.fromkeys(names)
    with FitsOutputArchive.open(filename, compression_options=compression_options) as archive:
        models = [
            archive.add_array(array, name=name, tile_shape=shape)
            for name, array, shape in zip(names, arrays, tile_shapes, strict=True)
        ]
        archive.add_tree(_TinyTree())
    return filename, models


@pytest.mark.parametrize("compressed", [False, True])
@pytest.mark.parametrize("dtype", [np.uint16, np.uint32, np.uint64])
def test_full_read_of_unsigned_array(
    tmp_path: Path, dtype: type[np.unsignedinteger], compressed: bool
) -> None:
    """Verify that reading all of an unsigned integer array, which FITS
    stores as signed integers with an offset, returns the written values.
    """
    if dtype is np.uint64 and compressed and Version(astropy.__version__) < Version("7.2.1"):
        # https://github.com/astropy/astropy/pull/19670
        pytest.skip("astropy < 7.2.1 shifts uint64 values by 2**63 when writing compressed images.")
    largest = np.iinfo(dtype).max
    array = np.array([[0, 1], [largest - 1, largest]], dtype=dtype)
    filename, (model,) = _write_arrays([array], tmp_path, compressed=compressed)
    with FitsInputArchive.open(filename) as archive:
        result = archive.get_array(model)
    assert result.dtype == array.dtype
    np.testing.assert_array_equal(result, array)


@pytest.mark.parametrize("slices", [..., (slice(4, 12), slice(8, 24))])
def test_arrays_read_concurrently_from_shared_stream(
    tmp_path: Path, slices: tuple[slice, ...] | EllipsisType
) -> None:
    """Verify that threads reading different HDUs get the right pixels even
    though every HDU is read through the same underlying stream.
    """
    rng = np.random.default_rng(57102)
    arrays = [rng.integers(0, 1000, size=(32, 32), dtype=np.int32) + 1000 * n for n in range(4)]
    filename, models = _write_arrays(arrays, tmp_path)
    start = threading.Barrier(len(models), timeout=10)

    with FitsInputArchive.open(_YieldingStream(filename.read_bytes())) as archive:

        def read(model: ArrayReferenceModel) -> np.ndarray:
            start.wait()
            return archive.get_array(model, slices=slices)

        with ThreadPoolExecutor(max_workers=len(models)) as executor:
            results = list(executor.map(read, models))

    for result, array in zip(results, arrays, strict=True):
        np.testing.assert_array_equal(result, array[slices])


def test_compressed_arrays_decompress_concurrently(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify that reading all of one compressed HDU does not have to wait
    for another thread to finish reading all of a different one.
    """
    arrays = [np.arange(64, dtype=np.float32).reshape(8, 8) + n for n in range(2)]
    filename, models = _write_arrays(arrays, tmp_path)
    # Passed only when both threads are decompressing at the same time.
    both_decompressing = threading.Barrier(len(models), timeout=10)
    decompress = astropy.io.fits.CompImageSection.__getitem__

    def decompress_together(section: astropy.io.fits.CompImageSection, index: Any) -> np.ndarray:
        both_decompressing.wait()
        return decompress(section, index)

    monkeypatch.setattr(astropy.io.fits.CompImageSection, "__getitem__", decompress_together)

    with FitsInputArchive.open(filename) as archive:
        with ThreadPoolExecutor(max_workers=len(models)) as executor:
            results = list(executor.map(archive.get_array, models))

    for result, array in zip(results, arrays, strict=True):
        np.testing.assert_array_equal(result, array)


def _write_three_arrays(tmp_path: Path, **kwargs: Any) -> tuple[Path, list[ArrayReferenceModel]]:
    """Write three 128x128 arrays, each to its own HDU of a new archive."""
    arrays = [np.full((128, 128), n, dtype=np.float32) for n in range(3)]
    return _write_arrays(arrays, tmp_path, **kwargs)


@dataclasses.dataclass
class _TaskRuns:
    """What was seen of the tasks given to an executor."""

    most_at_once: int = 0
    """The largest number of tasks running at the same time."""

    threads: set[int] = dataclasses.field(default_factory=set)
    """Identifiers of the threads the tasks ran in."""


def _run_tasks(
    filename: Path,
    models: list[ArrayReferenceModel],
    *,
    multithreaded: bool = True,
    subset: bool = False,
    hold_until: int = 1,
    tasks: int = 3,
) -> _TaskRuns:
    """Give ``tasks`` tasks, reading each of ``models`` in turn, to the
    executor for ``models``, and return how they ran.

    No task finishes until every task has been submitted and ``hold_until``
    tasks are running together, or a time limit passes.  Tasks the executor
    runs in different threads are then certain to overlap, however slowly
    the threads start, and no thread is free to be reused for a later task,
    so the tasks run in as many threads as the executor will use.
    """
    runs = _TaskRuns()
    lock = threading.Lock()
    submitted = threading.Event()
    reached = threading.Event()
    running = 0

    def task() -> None:
        nonlocal running
        with lock:
            runs.threads.add(threading.get_ident())
            running += 1
            runs.most_at_once = max(runs.most_at_once, running)
            if running >= hold_until:
                reached.set()
        submitted.wait(timeout=5)
        reached.wait(timeout=5)
        with lock:
            running -= 1

    with (
        FitsInputArchive.open(filename, multithreaded=multithreaded) as archive,
        archive.make_executor(models, subset=subset) as executor,
    ):
        for n in range(tasks):
            executor.submit([models[n % len(models)]], task)
        submitted.set()
    return runs


def test_executor_runs_tasks_in_calling_thread_by_default(tmp_path: Path) -> None:
    """Verify that an archive that was not opened for multithreaded reading
    runs the tasks given to its executor in the calling thread.
    """
    filename, models = _write_three_arrays(tmp_path, tile_shape=(128, 128))
    with FitsInputArchive.open(filename) as archive, archive.make_executor(models) as executor:
        future = executor.submit(models[:1], threading.get_ident)
    assert future.result() == threading.get_ident()
    assert _run_tasks(filename, models, multithreaded=False).most_at_once == 1


def test_default_executor_reports_task_failure_from_result(tmp_path: Path) -> None:
    """Verify that a task that fails in the calling thread raises when its
    result is requested, as it would had it run in another thread.
    """
    filename, models = _write_three_arrays(tmp_path)
    with FitsInputArchive.open(filename) as archive, archive.make_executor(models) as executor:
        future = executor.submit(models[:1], int, "not a number")
    with pytest.raises(ValueError, match="not a number"):
        future.result()


def test_executor_threads_large_tiles_beside_an_array_in_small_tiles(tmp_path: Path) -> None:
    """Verify that an array compressed in small tiles does not stop arrays in
    large tiles being read at the same time, and that the task reading it runs
    in the calling thread after the others have finished, even when it is
    submitted first.
    """
    arrays = [np.full((128, 128), n, dtype=np.float32) for n in range(3)]
    filename, models = _write_arrays(arrays, tmp_path, tile_shapes=[(1, 128), (128, 128), (128, 128)])
    lock = threading.Lock()
    events: list[tuple[str, int]] = []
    both_large_running = threading.Barrier(2, timeout=10)

    def task(n: int) -> int:
        with lock:
            events.append(("start", n))
        if n > 0:
            both_large_running.wait()
        with lock:
            events.append(("end", n))
        return threading.get_ident()

    with (
        FitsInputArchive.open(filename, multithreaded=True) as archive,
        archive.make_executor(models) as executor,
    ):
        futures = [executor.submit([model], task, n) for n, model in enumerate(models)]
    assert futures[0].result() == threading.get_ident()
    assert {futures[1].result(), futures[2].result()}.isdisjoint({threading.get_ident()})
    assert events.index(("start", 0)) > max(events.index(("end", 1)), events.index(("end", 2)))


def test_deferred_task_runs_when_its_result_is_requested(tmp_path: Path) -> None:
    """Verify that asking for the result of a task meant to run when the
    executor's block exits runs it at once, instead of waiting forever.
    """
    filename, models = _write_three_arrays(tmp_path, tile_shape=(1, 128))
    with (
        FitsInputArchive.open(filename, multithreaded=True) as archive,
        archive.make_executor(models) as executor,
    ):
        future = executor.submit(models[:1], threading.get_ident)
        assert future.result(timeout=5) == threading.get_ident()


def test_deferred_tasks_are_cancelled_when_the_block_raises(tmp_path: Path) -> None:
    """Verify that tasks still waiting to run in the calling thread are
    cancelled, not run, when the executor's block raises.
    """
    filename, models = _write_three_arrays(tmp_path)
    ran: list[int] = []
    futures: list[Future[None]] = []

    def submit_then_fail(archive: FitsInputArchive) -> None:
        with archive.make_executor(models) as executor:
            futures.append(executor.submit(models[:1], ran.append, 1))
            raise RuntimeError("stop")

    with FitsInputArchive.open(filename) as archive, pytest.raises(RuntimeError, match="stop"):
        submit_then_fail(archive)
    assert not ran
    assert futures[0].cancelled()


def test_deferred_task_cancelled_as_it_starts_does_not_run(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify that a task meant to run in the calling thread neither runs nor
    raises when it is cancelled just after it was found not to have run yet,
    as can happen when the block exits while another thread asks for its
    result.
    """
    filename, models = _write_three_arrays(tmp_path)
    ran: list[int] = []
    with FitsInputArchive.open(filename) as archive, archive.make_executor(models) as executor:
        future = executor.submit(models[:1], ran.append, 1)
        done = future.done

        def done_then_cancel() -> bool:
            was_done = done()
            future.cancel()
            return was_done

        monkeypatch.setattr(future, "done", done_then_cancel)
    assert not ran
    assert future.cancelled()


@pytest.mark.parametrize("subset", [False, True])
def test_executor_gives_each_array_in_large_tiles_a_thread(tmp_path: Path, subset: bool) -> None:
    """Verify that every task runs at the same time when the arrays they
    read are compressed in large tiles, for whole and subset reads.
    """
    filename, models = _write_three_arrays(tmp_path, tile_shape=(128, 128))
    assert _run_tasks(filename, models, subset=subset, hold_until=3).most_at_once == 3


def test_executor_reads_at_most_five_arrays_in_large_tiles_at_once(tmp_path: Path) -> None:
    """Verify that no more than five tasks run at the same time, however many
    arrays in large tiles they read.
    """
    arrays = [np.full((128, 128), n, dtype=np.float32) for n in range(7)]
    filename, models = _write_arrays(arrays, tmp_path, tile_shape=(128, 128))
    runs = _run_tasks(filename, models, hold_until=5, tasks=len(models))
    assert runs.most_at_once == 5
    assert len(runs.threads) == 5


def test_executor_reads_whole_arrays_in_medium_tiles_in_two_threads(tmp_path: Path) -> None:
    """Verify that two tasks, but not three, run at the same time when they
    read all of arrays that are compressed in medium-sized tiles.
    """
    filename, models = _write_three_arrays(tmp_path, tile_shape=(64, 64))
    assert _run_tasks(filename, models, hold_until=2).most_at_once == 2


def test_executor_reads_subsets_of_arrays_in_medium_tiles_in_turn(tmp_path: Path) -> None:
    """Verify that tasks run one after another when they read parts of
    arrays that are compressed in medium-sized tiles.
    """
    filename, models = _write_three_arrays(tmp_path, tile_shape=(64, 64))
    assert _run_tasks(filename, models, subset=True).most_at_once == 1


def test_executor_runs_tasks_in_turn_for_arrays_in_small_tiles(tmp_path: Path) -> None:
    """Verify that tasks run one after another when the arrays they read
    are compressed in small tiles.
    """
    filename, models = _write_three_arrays(tmp_path, tile_shape=(1, 128))
    assert _run_tasks(filename, models).most_at_once == 1


def test_executor_runs_tasks_in_turn_for_uncompressed_arrays(tmp_path: Path) -> None:
    """Verify that tasks run one after another when the arrays they read
    are not compressed.
    """
    filename, models = _write_three_arrays(tmp_path, compressed=False)
    assert _run_tasks(filename, models).most_at_once == 1


def test_executor_runs_tasks_in_turn_for_a_single_array(tmp_path: Path) -> None:
    """Verify that tasks run one after another when there is only one
    compressed array for them to read.
    """
    filename, models = _write_three_arrays(tmp_path, tile_shape=(128, 128))
    assert _run_tasks(filename, models[:1]).most_at_once == 1


class _DroppedStream(io.BytesIO):
    """An in-memory stream whose connection has been lost, so that reading it
    fails and it no longer knows its position.
    """

    def read(self, size: int | None = -1, /) -> bytes:
        raise OSError("connection lost")

    def tell(self) -> int:
        raise ValueError("I/O operation on closed file")


def test_stream_proxy_rejects_a_negative_position() -> None:
    """Verify that seeking a stream proxy to before its start raises, as it
    does for the streams of `io`, instead of letting the next read return
    bytes from before the start.
    """
    proxy = _RangeStreamProxy(io.BytesIO(bytes(range(100))), start=40, lock=threading.Lock())
    with pytest.raises(ValueError, match="negative"):
        proxy.seek(-1)
    with pytest.raises(ValueError, match="negative"):
        proxy.seek(-1, os.SEEK_CUR)
    assert proxy.tell() == 0
    assert proxy.read(2) == bytes([40, 41])


def test_stream_proxy_read_failure_raises_the_stream_error() -> None:
    """Verify that a read that fails raises the error from the underlying
    stream, even when the stream can then no longer report its position.
    """
    proxy = _RangeStreamProxy(_DroppedStream(bytes(100)), start=40, lock=threading.Lock())
    with pytest.raises(OSError, match="connection lost"):
        proxy.read(10)
