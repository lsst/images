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

from __future__ import annotations

__all__ = ("ArchiveInfo", "ArrayReadExecutor", "DetachedArchive", "InputArchive")

import functools
import threading
from abc import ABC, abstractmethod
from collections.abc import Callable, Collection, Iterable
from concurrent.futures import Future, ThreadPoolExecutor
from contextlib import AbstractContextManager
from types import EllipsisType, TracebackType
from typing import IO, TYPE_CHECKING, Any, Self, TypeVar

import astropy.io.fits
import astropy.table
import astropy.units
import numpy as np
import pydantic

from lsst.resources import ResourcePath, ResourcePathExpression

from ._asdf_utils import ArrayReferenceModel, InlineArrayModel
from ._common import (
    ArchiveAccessRequiredError,
    ArchiveTree,
    OpaqueArchiveMetadata,
    no_header_updates,
)
from ._tables import TableModel

if TYPE_CHECKING:
    from .._transforms import FrameSet


# This pre-python-3.12 declaration is needed by Sphinx (probably the
# autodoc-typehints plugin.
P = TypeVar("P", bound=pydantic.BaseModel)


class ArchiveInfo(pydantic.BaseModel, frozen=True):
    """Basic identifying information about an on-disk archive.

    Read from a file's headers/metadata without deserializing pixel data.
    """

    schema_url: str
    """Canonical schema URL of the top-level tree."""

    schema_name: str
    """Schema name parsed from ``schema_url``."""

    schema_version: str
    """Schema version parsed from ``schema_url``."""

    format_version: int | None
    """Container layout version (FITS ``FMTVER`` / NDF ``FORMAT_VERSION``);
    `None` for formats with no separate container version (JSON)."""

    @classmethod
    def from_schema_url(cls, schema_url: str, *, format_version: int | None) -> ArchiveInfo:
        """Build an `ArchiveInfo` by parsing a schema URL of the form
        ``https://{host}/.../schemas/{name}-{version}``.

        The URL is parsed with `~lsst.resources.ResourcePath` and must be an
        ``http(s)`` URL whose final directory is ``schemas``, so a
        ``DATAMODL`` header written by an unrelated tool cannot steer reads
        toward an arbitrary schema.  The host is not restricted: external
        packages mint schema URLs under their own documentation sites via
        `ArchiveTree.SCHEMA_URL_BASE`.

        Parameters
        ----------
        schema_url
            Schema URL to parse for the schema name and version.
        format_version
            Container layout version, or `None` for formats with no
            separate container version.
        """
        parsed = ResourcePath(schema_url)
        segments = parsed.path.rstrip("/").split("/")
        if (
            parsed.scheme not in ("http", "https")
            or not parsed.netloc
            or len(segments) < 2
            or segments[-2] != "schemas"
        ):
            raise ValueError(
                f"Schema URL {schema_url!r} does not have the required "
                "https://{host}/.../schemas/{name}-{version} form; "
                "this file was not written by lsst.images."
            )
        tail = parsed.basename()
        # Split on the last hyphen: schema names may contain hyphens; the
        # version (after the final hyphen) is assumed not to.
        name, _, version = tail.rpartition("-")
        if not name or not version:
            raise ValueError(f"Cannot parse schema name/version from URL {schema_url!r}.")
        return cls(
            schema_url=schema_url,
            schema_name=name,
            schema_version=version,
            format_version=format_version,
        )


class _DeferredFuture[R](Future[R]):
    """A future for a task that runs in the calling thread when its
    executor's block exits, or earlier in whichever thread first asks for its
    outcome.

    Parameters
    ----------
    call
        Callable that runs the task.
    """

    def __init__(self, call: Callable[[], R]) -> None:
        super().__init__()
        self._call = call
        self._run_lock = threading.Lock()

    def run(self) -> None:
        """Run the task in this thread, unless it has already run or been
        cancelled.
        """
        with self._run_lock:
            if self.done() or not self.set_running_or_notify_cancel():
                return
            try:
                result = self._call()
            except BaseException as exc:
                self.set_exception(exc)
                if not isinstance(exc, Exception):
                    raise
            else:
                self.set_result(result)

    def result(self, timeout: float | None = None) -> R:
        self.run()
        return super().result(timeout)

    def exception(self, timeout: float | None = None) -> BaseException | None:
        self.run()
        return super().exception(timeout)


class ArrayReadExecutor:
    """Runs tasks that read arrays from an input archive, in threads where
    the archive expects that to be faster.

    Instances are returned by `InputArchive.make_executor`, and are used as
    context managers so that every task has finished when the block exits.

    Parameters
    ----------
    threaded_sources
        The ``source`` of each array whose reads may run in a thread.
    max_workers
        The most threads to run tasks in.  Every task runs in the calling
        thread if this is less than two.

    Notes
    -----
    A task runs in a thread only if every array it reads is one of
    ``threaded_sources``.  Every other task runs in the calling thread when
    the block exits, after the threaded tasks have finished, so that it does
    not compete with them for the GIL.  Asking for the result of such a task
    before then runs it at once, in the thread that asks.  If the block
    raises, tasks that have not started are cancelled.
    """

    def __init__(self, threaded_sources: Collection[str | int] = (), max_workers: int = 1) -> None:
        self._threaded_sources = frozenset(threaded_sources)
        self._pool = (
            ThreadPoolExecutor(max_workers=max_workers)
            if self._threaded_sources and max_workers > 1
            else None
        )
        self._deferred: list[_DeferredFuture[Any]] = []

    def __enter__(self) -> Self:
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc_value: BaseException | None,
        traceback: TracebackType | None,
    ) -> None:
        if self._pool is not None:
            self._pool.shutdown(wait=True, cancel_futures=exc_type is not None)
        for future in self._deferred:
            if exc_type is None:
                future.run()
            else:
                future.cancel()

    def submit[**A, R](
        self,
        arrays: Iterable[ArrayReferenceModel | InlineArrayModel],
        fn: Callable[A, R],
        /,
        *args: A.args,
        **kwargs: A.kwargs,
    ) -> Future[R]:
        """Submit a task that reads arrays.

        Parameters
        ----------
        arrays
            Models of every array that the task reads.
        fn
            Callable that runs the task.
        *args
            Positional arguments for ``fn``.
        **kwargs
            Keyword arguments for ``fn``.

        Returns
        -------
        `concurrent.futures.Future`
            The task's eventual result.  The future of a task that runs in
            the calling thread is not done until its result or exception is
            asked for, or the block exits, so inside the block it must not be
            waited for with `concurrent.futures.wait`,
            `~concurrent.futures.as_completed` or a done callback, and a
            timeout passed to its ``result`` or ``exception`` does not limit
            how long the task takes.
        """
        sources = [model.source if isinstance(model, ArrayReferenceModel) else None for model in arrays]
        if self._pool is not None and sources and all(s in self._threaded_sources for s in sources):
            return self._pool.submit(fn, *args, **kwargs)
        future: _DeferredFuture[R] = _DeferredFuture(functools.partial(fn, *args, **kwargs))
        self._deferred.append(future)
        return future


class InputArchive[P: pydantic.BaseModel](ABC):
    """Abstract interface for reading from a file format.

    Notes
    -----
    An input archive instance is assumed to be paired with a Pydantic model
    that represents a JSON tree, with the archive used to deserialize data that
    is not native JSON from data that is (which may just be a reference to
    binary data stored elsewhere in the file).  The archive doesn't actually
    hold that model instance because we'd prefer to avoid making the input
    archive generic over the model type.  It is expected that most concrete
    archive implementations will provide a method to load the paired model from
    a file, but this is not part of the base class interface.
    """

    @classmethod
    def get_basic_info(cls, path: ResourcePathExpression) -> ArchiveInfo:
        """Return basic identifying information for the archive at ``path``
        without deserializing pixel data.

        Each concrete backend reads only the headers/metadata it needs.

        Parameters
        ----------
        path
            Path to the archive to read.
        """
        raise NotImplementedError(f"{cls.__name__} does not implement get_basic_info.")

    @classmethod
    def open_tree(
        cls,
        path: ResourcePathExpression | IO[bytes],
        *,
        partial: bool = True,
        multithreaded: bool = False,
        **backend_kwargs: Any,
    ) -> AbstractContextManager[tuple[InputArchive[P], ArchiveTree, ArchiveInfo]]:
        """Open ``path``, load and validate its top-level tree, and yield
        ``(archive, tree, info)`` as a context manager.

        Parameters
        ----------
        path
            File to be opened (local or remote), or a seekable binary
            stream containing the file's content.
        partial
            Whether the file should be opened for incremental reads or not.
            Can be ignored by a backend where not relevant.
        multithreaded
            Whether deserializers may read different parts of the file in
            separate threads.  Can be ignored by a backend that is not read in
            threads.
        **backend_kwargs
            Any keyword parameters that should be forwarded to the backend
            open.

        Raises
        ------
        ArchiveReadError
            If the file's schema is not registered.

        Notes
        -----
        Each concrete backend implements this.
        """
        raise NotImplementedError(f"{cls.__name__} does not implement open_tree.")

    @abstractmethod
    def deserialize_pointer[U: ArchiveTree, V](
        self, pointer: P, model_type: type[U], deserializer: Callable[[U, InputArchive[P]], V]
    ) -> V:
        """Deserialize an object that was saved by
        `~lsst.serialization.OutputArchive.serialize_pointer`.

        Parameters
        ----------
        pointer
            JSON Pointer model to dereference.
        model_type
            Pydantic model type that the pointer should dereference to.
        deserializer
            Callable that takes an instance of ``model_type`` and an input
            archive, and returns the deserialized object.

        Returns
        -------
        V
            The deserialized object.

        Notes
        -----
        Implementations are required to remember previously-deserialized
        objects and return them when the same pointer is passed in multiple
        times.

        There is no ``deserialize_direct`` (to pair with
        `~lsst.serialization.OutputArchive.serialize_direct`) because the
        caller can just call a deserializer function directly on a sub-model
        of its Pydantic tree.
        """
        raise NotImplementedError()

    @abstractmethod
    def get_frame_set(self, ref: P) -> FrameSet:
        """Return an already-deserialized frame set from the archive.

        Parameters
        ----------
        ref
            Implementation-specific reference to the frame set.

        Returns
        -------
        FrameSet
            Loaded frame set.
        """
        raise NotImplementedError()

    @abstractmethod
    def get_array(
        self,
        model: ArrayReferenceModel | InlineArrayModel,
        *,
        slices: tuple[slice, ...] | EllipsisType = ...,
        strip_header: Callable[[astropy.io.fits.Header], None] = no_header_updates,
    ) -> np.ndarray:
        """Load an array from the archive.

        Parameters
        ----------
        model
            A Pydantic model that references or holds the array.
        slices
            Slices that specify a subset of the original array to read.
        strip_header
            A callable that strips out any FITS header cards added by the
            ``update_header`` argument in the corresponding call to
            `~lsst.images.serialization.OutputArchive.add_array`.
        """
        raise NotImplementedError()

    @abstractmethod
    def get_table(
        self,
        model: TableModel,
        strip_header: Callable[[astropy.io.fits.Header], None] = no_header_updates,
    ) -> astropy.table.Table:
        """Load a table from the archive.

        Parameters
        ----------
        model
            A Pydantic model that references or holds the table.
        strip_header
            A callable that strips out any FITS header cards added by the
            ``update_header`` argument in the corresponding call to
            `~lsst.serialization.OutputArchive.add_table`.

        Returns
        -------
        astropy.table.Table
            The loaded table.
        """
        raise NotImplementedError()

    @abstractmethod
    def get_structured_array(
        self,
        model: TableModel,
        strip_header: Callable[[astropy.io.fits.Header], None] = no_header_updates,
    ) -> np.ndarray:
        """Load a table from the archive as a structured array.

        Parameters
        ----------
        model
            A Pydantic model that references or holds the table.
        strip_header
            A callable that strips out any FITS header cards added by the
            ``update_header`` argument in the corresponding call to
            `~lsst.serialization.OutputArchive.add_structured_array`.

        Returns
        -------
        numpy.ndarray
            The loaded table as a structured array.
        """
        raise NotImplementedError()

    def get_opaque_metadata(self) -> OpaqueArchiveMetadata | None:
        """Return opaque metadata loaded from the file that should be saved if
        another version of the object is saved to the same file format.

        Returns
        -------
        OpaqueArchiveMetadata
            Opaque metadata specific to this archive type that should be
            round-tripped if it is saved in the same format.
        """
        return None

    def make_executor(
        self, arrays: Iterable[ArrayReferenceModel | InlineArrayModel], *, subset: bool = False
    ) -> ArrayReadExecutor:
        """Return a new executor for tasks that read arrays from this archive.

        Parameters
        ----------
        arrays
            Models of all of the arrays that the tasks will read.
        subset
            Whether the tasks will read only part of each array.

        Returns
        -------
        `.serialization.ArrayReadExecutor`
            An executor to use as a context manager, so that every task has
            finished when the block exits.

        Notes
        -----
        A task runs in another thread only if the archive was opened for
        multithreaded reading, its backend can be read from several threads,
        and it expects that reading each of the task's arrays at the same
        time as the others is faster than reading it in turn.  The archive
        decides this for each array, so an array that is best read in turn
        does not stop the others being read in threads.

        Tasks that may run at the same time must read different arrays and
        tables, and must not deserialize pointers.
        """
        return ArrayReadExecutor()


class DetachedArchive(InputArchive[Any]):
    """An input archive that is not attached to any file.

    Every method that would read data from a file raises
    `ArchiveAccessRequiredError`.

    Notes
    -----
    Passing an instance to `ArchiveTree.deserialize_component` probes
    whether a component can be deserialized from the tree alone: success
    means no file access was needed, while `ArchiveAccessRequiredError`
    means the caller must use a live archive instead.  Instances hold no
    state, so a single instance can be shared by any number of probes.
    """

    def deserialize_pointer[U: ArchiveTree, V](
        self, pointer: Any, model_type: type[U], deserializer: Callable[[U, InputArchive[Any]], V]
    ) -> V:
        # Docstring inherited.
        raise ArchiveAccessRequiredError("Dereferencing an archive pointer requires file access.")

    def get_frame_set(self, ref: Any) -> FrameSet:
        # Docstring inherited.
        raise ArchiveAccessRequiredError("Reading a frame set requires file access.")

    def get_array(
        self,
        model: ArrayReferenceModel | InlineArrayModel,
        *,
        slices: tuple[slice, ...] | EllipsisType = ...,
        strip_header: Callable[[astropy.io.fits.Header], None] = no_header_updates,
    ) -> np.ndarray:
        # Docstring inherited.
        raise ArchiveAccessRequiredError("Reading an array requires file access.")

    def get_table(
        self,
        model: TableModel,
        strip_header: Callable[[astropy.io.fits.Header], None] = no_header_updates,
    ) -> astropy.table.Table:
        # Docstring inherited.
        raise ArchiveAccessRequiredError("Reading a table requires file access.")

    def get_structured_array(
        self,
        model: TableModel,
        strip_header: Callable[[astropy.io.fits.Header], None] = no_header_updates,
    ) -> np.ndarray:
        # Docstring inherited.
        raise ArchiveAccessRequiredError("Reading a structured array requires file access.")
