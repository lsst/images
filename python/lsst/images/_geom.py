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

__all__ = (
    "XY",
    "YX",
    "Bounds",
    "BoundsError",
    "Box",
    "BoxSliceFactory",
    "Interval",
    "IntervalSliceFactory",
    "NoOverlapError",
    "NotContainedError",
    "SerializableXY",
    "SerializableYX",
)

import math
from collections.abc import Callable, Iterable, Iterator, Sequence
from typing import (
    TYPE_CHECKING,
    Annotated,
    Any,
    ClassVar,
    Generic,
    NamedTuple,
    Protocol,
    TypedDict,
    TypeVar,
    assert_type,
    final,
    get_args,
    overload,
    runtime_checkable,
)

import astropy.units as u
import numpy as np
import numpy.typing as npt
import pydantic
import pydantic_core.core_schema as pcs
from pydantic.json_schema import JsonSchemaValue

import starlink.Ast as Ast

from .utils import round_half_down, round_half_up

if TYPE_CHECKING:
    import astropy.coordinates

    from ._concrete_bounds import BoundsSerializationModel
    from ._polygon import Polygon, Region
    from ._transforms import SkyProjection, Transform

    try:
        from lsst.geom import Extent2D as LegacyExtent2D
        from lsst.geom import Extent2I as LegacyExtent2I
        from lsst.geom import Point2D as LegacyPoint2D
        from lsst.geom import Point2I as LegacyPoint2I
    except ImportError:
        type LegacyExtent2I = Any  # type: ignore[no-redef]
        type LegacyPoint2I = Any  # type: ignore[no-redef]
        type LegacyExtent2D = Any  # type: ignore[no-redef]
        type LegacyPoint2D = Any  # type: ignore[no-redef]

    try:
        from galsim import BoundsI as GalSimBoundsI
        from galsim import PositionD as GalSimPositionD
        from galsim import PositionI as GalSimPositionI
    except ImportError:
        type GalSimBoundsI = Any  # type: ignore[no-redef]
        type GalSimPositionD = Any  # type: ignore[no-redef]
        type GalSimPositionI = Any  # type: ignore[no-redef]

# This pre-python-3.12 declaration is needed by Sphinx (probably the
# autodoc-typehints plugin.
T = TypeVar("T")

# PEP 695 syntax has no way to declare type variance - type checkers are
# supposed to be able to infer it - but MyPY (at least) doesn't do that
# correctly for generic named tuples, which should be covariant. So we have to
# declare this the type parameter the old way.
T_co = TypeVar("T_co", covariant=True)

# Interval and Box are defined as regular Python classes rather than
# dataclasses or Pydantic models because we might want to implement them as
# compiled-extension types in the future, and we want that to be transparent.

# In a similar vein, we avoid declaring specific types for multidimensional
# points or extents (other than ``tuple[int, ...]`` for numpy-compatible
# shapes) in order to leave room for more fully-featured types to be added
# upstream of this package in the future.


class _SerializedYX[T](TypedDict):
    y: T
    x: T


class _SerializedXY[T](TypedDict):
    x: T
    y: T


class YX(Generic[T_co], NamedTuple):  # noqa: UP046  (PEP 695 cannot express variance)
    """A pair of per-dimension objects, ordered ``(y, x)``.

    Notes
    -----
    `YX` is used for slices, shapes, and other 2-d pairs when the most
    natural ordering is ``(y, x)``.  Because it is a `tuple`, however,
    arithmetic operations behave as they would on a
    `collections.abc.Sequence`, not a mathematical vector (e.g. adding
    concatenates).

    In Pydantic models `YX` is serialized as a JSON object with ``y`` and
    ``x`` keys rather than an array, so the dimension order is explicit in
    the serialized form.  Validation also accepts a two-element ``[y, x]``
    array, the form emitted before the object form was introduced and still
    present in files that cannot be rewritten.  Pydantic only invokes the
    schema hooks that
    provide this for bare ``YX`` annotations, however, because it handles
    parameterized named tuples specially; model fields that need a member
    type (e.g. ``YX[int]``) must be annotated with `SerializableYX` instead.

    See Also
    --------
    XY
    """

    y: T_co
    """The y / row object."""

    x: T_co
    """The x / column object."""

    @property
    def xy(self) -> XY:
        """A tuple of the same objects in the opposite order."""
        return XY(x=self.x, y=self.y)

    def map[U](self, func: Callable[[T_co], U]) -> YX[U]:
        """Apply a function to both objects.

        Parameters
        ----------
        func
            Callable applied to each of the two objects in turn.
        """
        return YX(y=func(self.y), x=func(self.x))

    def to_legacy_int_extent(self) -> LegacyExtent2I:
        """Convert to a legacy `lsst.geom.Extent2I` object."""
        from lsst.geom import Extent2I as LegacyExtent2I

        return LegacyExtent2I(self.x, self.y)

    def to_legacy_int_point(self) -> LegacyPoint2I:
        """Convert to a legacy `lsst.geom.Point2I` object."""
        from lsst.geom import Point2I as LegacyPoint2I

        return LegacyPoint2I(self.x, self.y)

    def to_legacy_float_extent(self) -> LegacyExtent2D:
        """Convert to a legacy `lsst.geom.Extent2D` object."""
        from lsst.geom import Extent2D as LegacyExtent2D

        return LegacyExtent2D(self.x, self.y)

    def to_legacy_float_point(self) -> LegacyPoint2D:
        """Convert to a legacy `lsst.geom.Point2D` object."""
        from lsst.geom import Point2D as LegacyPoint2D

        return LegacyPoint2D(self.x, self.y)

    def to_galsim_int_position(self) -> GalSimPositionI:
        """Convert to a `galsim.PositionI` object."""
        from galsim import PositionI

        return PositionI(self.x, self.y)

    def to_galsim_float_position(self) -> GalSimPositionD:
        """Convert to a `galsim.PositionD` object."""
        from galsim import PositionD

        return PositionD(self.x, self.y)

    @classmethod
    def __get_pydantic_core_schema__(
        cls, source_type: Any, handler: pydantic.GetCoreSchemaHandler
    ) -> pcs.CoreSchema:
        item_type = args[0] if (args := get_args(source_type)) else Any
        typed_dict = handler(_SerializedYX[item_type])  # type: ignore[valid-type]
        from_typed_dict = pcs.no_info_after_validator_function(cls._validate, typed_dict)
        # Files written before the object form was introduced (including the
        # DP2 cell coadds, which cannot be rewritten) store pairs as ``[y, x]``
        # arrays, so validation must accept that form for as long as those
        # files remain readable, even if a future schema version stops
        # documenting it.  This is a strict list schema so that a stray `XY`
        # (a tuple) assigned to a `YX` field fails to validate instead of
        # being silently transposed.
        from_list = pcs.no_info_after_validator_function(
            cls._from_list,
            pcs.list_schema(handler(item_type), min_length=2, max_length=2, strict=True),
        )
        validation = pcs.union_schema([from_typed_dict, from_list])
        return pcs.json_or_python_schema(
            json_schema=validation,
            python_schema=pcs.union_schema([pcs.is_instance_schema(cls), validation]),
            serialization=pcs.plain_serializer_function_ser_schema(
                cls._serialize, info_arg=False, return_schema=typed_dict
            ),
        )

    @classmethod
    def _validate(cls, data: _SerializedYX[Any]) -> YX[Any]:
        return cls(**data)

    @classmethod
    def _from_list(cls, data: list[Any]) -> YX[Any]:
        return cls(*data)

    def _serialize(self) -> _SerializedYX[Any]:
        return {"y": self.y, "x": self.x}


class XY(Generic[T_co], NamedTuple):  # noqa: UP046  (PEP 695 cannot express variance)
    """A pair of per-dimension objects, ordered ``(x, y)``.

    Notes
    -----
    `XY` is used for points and other 2-d pairs when the most natural ordering
    is ``(x, y)``.  Because it is a `tuple`, however, arithmetic operations
    behave as they would on a `collections.abc.Sequence`, not a mathematical
    vector (e.g. adding concatenates).

    In Pydantic models `XY` is serialized as a JSON object with ``x`` and
    ``y`` keys rather than an array, so the dimension order is explicit in
    the serialized form.  Validation also accepts a two-element ``[x, y]``
    array, the form emitted before the object form was introduced and still
    present in files that cannot be rewritten.  Pydantic only invokes the
    schema hooks that
    provide this for bare ``XY`` annotations, however, because it handles
    parameterized named tuples specially; model fields that need a member
    type (e.g. ``XY[float]``) must be annotated with `SerializableXY` instead.

    See Also
    --------
    YX
    """

    x: T_co
    """The x / column object."""

    y: T_co
    """The y / row object."""

    @property
    def yx(self) -> YX:
        """A tuple of the same objects in the opposite order."""
        return YX(y=self.y, x=self.x)

    def map[U](self, func: Callable[[T_co], U]) -> XY[U]:
        """Apply a function to both objects.

        Parameters
        ----------
        func
            Callable applied to each of the two objects in turn.
        """
        return XY(x=func(self.x), y=func(self.y))

    def to_legacy_int_extent(self) -> LegacyExtent2I:
        """Convert to a legacy `lsst.geom.Extent2I` object."""
        from lsst.geom import Extent2I as LegacyExtent2I

        return LegacyExtent2I(self.x, self.y)

    def to_legacy_int_point(self) -> LegacyPoint2I:
        """Convert to a legacy `lsst.geom.Point2I` object."""
        from lsst.geom import Point2I as LegacyPoint2I

        return LegacyPoint2I(self.x, self.y)

    def to_legacy_float_extent(self) -> LegacyExtent2D:
        """Convert to a legacy `lsst.geom.Extent2D` object."""
        from lsst.geom import Extent2D as LegacyExtent2D

        return LegacyExtent2D(self.x, self.y)

    def to_legacy_float_point(self) -> LegacyPoint2D:
        """Convert to a legacy `lsst.geom.Point2D` object."""
        from lsst.geom import Point2D as LegacyPoint2D

        return LegacyPoint2D(self.x, self.y)

    def to_galsim_int_position(self) -> GalSimPositionI:
        """Convert to a `galsim.PositionI` object."""
        from galsim import PositionI

        return PositionI(self.x, self.y)

    def to_galsim_float_position(self) -> GalSimPositionD:
        """Convert to a `galsim.PositionD` object."""
        from galsim import PositionD

        return PositionD(self.x, self.y)

    @classmethod
    def __get_pydantic_core_schema__(
        cls, source_type: Any, handler: pydantic.GetCoreSchemaHandler
    ) -> pcs.CoreSchema:
        item_type = args[0] if (args := get_args(source_type)) else Any
        typed_dict = handler(_SerializedXY[item_type])  # type: ignore[valid-type]
        from_typed_dict = pcs.no_info_after_validator_function(cls._validate, typed_dict)
        # Files written before the object form was introduced store pairs as
        # ``[x, y]`` arrays, so validation must accept that form for as long
        # as those files remain readable, even if a future schema version
        # stops documenting it.  This is a strict list schema so that a stray
        # `YX` (a tuple) assigned to an `XY` field fails to validate instead
        # of being silently transposed.
        from_list = pcs.no_info_after_validator_function(
            cls._from_list,
            pcs.list_schema(handler(item_type), min_length=2, max_length=2, strict=True),
        )
        validation = pcs.union_schema([from_typed_dict, from_list])
        return pcs.json_or_python_schema(
            json_schema=validation,
            python_schema=pcs.union_schema([pcs.is_instance_schema(cls), validation]),
            serialization=pcs.plain_serializer_function_ser_schema(
                cls._serialize, info_arg=False, return_schema=typed_dict
            ),
        )

    @classmethod
    def _validate(cls, data: _SerializedXY[Any]) -> XY[Any]:
        return cls(**data)

    @classmethod
    def _from_list(cls, data: list[Any]) -> XY[Any]:
        return cls(*data)

    def _serialize(self) -> _SerializedXY[Any]:
        return {"x": self.x, "y": self.y}


SerializableXY = Annotated[XY[T], pydantic.GetPydanticSchema(XY.__get_pydantic_core_schema__)]
"""An `XY` annotation for Pydantic model fields that serializes as a JSON
object with ``x`` and ``y`` keys (`XY` alone serializes as an array when
parameterized, because Pydantic handles named tuples specially).
"""

SerializableYX = Annotated[YX[T], pydantic.GetPydanticSchema(YX.__get_pydantic_core_schema__)]
"""A `YX` annotation for Pydantic model fields that serializes as a JSON
object with ``y`` and ``x`` keys (`YX` alone serializes as an array when
parameterized, because Pydantic handles named tuples specially).
"""


class _SerializedInterval(TypedDict):
    start: int
    stop: int


@final
class Interval:
    """A 1-d integer interval with positive size.

    Intervals should generally be constructed by a classmethod factory (e.g.
    `hull` or `from_size`) or the `factory` slicing proxy::

        interval = Interval.factory[a:b]

    This can be more verbose than invoking __init__ directly, but since it
    uses Python's syntax for half-inclusive ranges it's easier for readers to
    immediately see how the endpoints are interpreted.

    Parameters
    ----------
    start
        Inclusive minimum point in the interval.
    stop
        One past the maximum point in the interval.

    Notes
    -----
    Adding or subtracting an `int` from an interval returns a shifted interval.

    `Interval` implements the necessary hooks to be included directly in a
    `pydantic.BaseModel`, even though it is neither a built-in type nor a
    Pydantic model itself.
    """

    def __init__(self, start: int, stop: int) -> None:
        # Coerce to be defensive against numpy int scalars.
        self._start = int(start)
        self._stop = int(stop)
        if not (self._stop > self._start):
            raise IndexError(f"Interval must have positive size; got [{self._start}, {self._stop})")

    __slots__ = ("_start", "_stop")

    factory: ClassVar[IntervalSliceFactory]
    """A factory for creating intervals using slice syntax.

    For example::

        interval = Interval.factory[2:5]
    """

    @classmethod
    def hull(cls, first: int | Interval, *args: int | Interval) -> Interval:
        """Construct an interval that includes all of the given points and/or
        intervals.

        Parameters
        ----------
        first
            First point or interval to include in the hull.
        *args
            Additional points and/or intervals to include in the hull.
        """
        if type(first) is Interval:
            rmin = first.min
            rmax = first.max
        else:
            rmin = rmax = first
        for arg in args:
            if type(arg) is Interval:
                rmin = min(rmin, arg.min)
                rmax = max(rmax, arg.max)
            else:
                rmin = min(rmin, arg)
                rmax = max(rmax, arg)
        return Interval(start=rmin, stop=rmax + 1)

    @classmethod
    def from_size(cls, size: int, start: int = 0) -> Interval:
        """Construct an interval from its size and optional start.

        Parameters
        ----------
        size
            Number of points in the interval.
        start
            Inclusive minimum point in the interval.
        """
        return cls(start=start, stop=start + size)

    @property
    def min(self) -> int:
        """Inclusive minimum point in the interval (`int`)."""
        return self.start

    @property
    def max(self) -> int:
        """Inclusive maximum point in the interval (`int`)."""
        return self.stop - 1

    @property
    def start(self) -> int:
        """Inclusive minimum point in the interval (`int`)."""
        return self._start

    @property
    def stop(self) -> int:
        """One past the maximum point in the interval (`int`)."""
        return self._stop

    @property
    def size(self) -> int:
        """Size of the interval (`int`)."""
        return self.stop - self.start

    @property
    def range(self) -> __builtins__.range:
        """An iterable over all values in the interval
        (`__builtins__.range`).
        """
        return range(self.start, self.stop)

    @property
    def arange(self) -> np.ndarray:
        """An array of all the values in the interval (`numpy.ndarray`).

        Array values are integers.
        """
        return np.arange(self.start, self.stop)

    @property
    def absolute(self) -> IntervalSliceFactory:
        """A factory for constructing a contained `Interval` using slice
        syntax and absolute coordinates.

        Notes
        -----
        Slice bounds that are absent are replaced with the bounds of ``self``.
        """
        return IntervalSliceFactory(self, is_local=False)

    @property
    def local(self) -> IntervalSliceFactory:
        """A factory for constructing a contained `Interval` using a slice
        relative to the start of this one (`IntervalSliceFactory`).

        Notes
        -----
        This factory interprets slices as "local" coordinates, in which ``0``
        corresponds to ``self.start``.  Negative bounds are relative to
        ``self.stop``, as is usually the case for Python sequences.
        """
        return IntervalSliceFactory(self, is_local=True)

    def linspace(self, n: int | None = None, *, step: float | None = None) -> np.ndarray:
        """Return an array of values that spans the interval.

        Parameters
        ----------
        n
            How many values to return.  The default (if ``step`` is also not
            provided) is the size of the interval, i.e. equivalent to the
            `arange` property (but converted to `float`).
        step
            Set ``n`` such that the distance between points is equal to or
            just less than this.  Mutually exclusive with ``n``.

        Returns
        -------
        numpy.ndarray
            Array of `float` values.

        See Also
        --------
        numpy.linspace
        """
        if n is None:
            if step is None:
                return self.arange.astype(np.float64)
            n = math.ceil(self.size / step)
        elif step is not None:
            raise TypeError("'n' and 'step' cannot both be provided.")
        return np.linspace(self.min, self.max, n, dtype=np.float64)

    @property
    def center(self) -> float:
        """The center of the interval (`float`)."""
        return 0.5 * (self.min + self.max)

    def padded(self, padding: int) -> Interval:
        """Return a new interval expanded by the given padding on
        either side.

        Parameters
        ----------
        padding
            Number of points to add to each side of the interval.
        """
        return Interval(self.start - padding, self.stop + padding)

    def __repr__(self) -> str:
        return f"Interval(start={self.start}, stop={self.stop})"

    def __str__(self) -> str:
        return f"{self.start}:{self.stop}"

    def __eq__(self, other: object) -> bool:
        if type(other) is Interval:
            return self._start == other._start and self._stop == other._stop
        return False

    def __add__(self, other: int) -> Interval:
        return Interval(start=self.start + other, stop=self.stop + other)

    def __sub__(self, other: int) -> Interval:
        return Interval(start=self.start - other, stop=self.stop - other)

    def __contains__(self, x: int) -> bool:
        return x >= self.start and x < self.stop

    @overload
    def contains(self, other: Interval | int | float) -> bool: ...

    @overload
    def contains(self, other: npt.ArrayLike) -> np.ndarray: ...

    def contains(self, other: Interval | int | float | npt.ArrayLike) -> bool | np.ndarray:
        """Test whether this interval fully contains another or one or more
        points.

        Parameters
        ----------
        other
            Another interval to compare to, or one or more position values as
            a scalar or any array-like.

        Returns
        -------
        `bool` | `numpy.ndarray`
            If a single interval or value was passed, a single `bool`.  If an
            array-like was passed, an array with the broadcasted shape.

        Notes
        -----
        In order to yield the desired behavior for floating-point arguments,
        points are actually tested against an interval that is 0.5 larger on
        both sides: this makes positions within the outer boundary of pixels
        (but beyond the centers of those pixels, which have integer positions)
        appear "on the image".
        """
        if isinstance(other, Interval):
            return self.start <= other.start and self.stop >= other.stop
        else:
            other = np.asarray(other)
            result = np.logical_and(self.min - 0.5 <= other, other < self.max + 0.5)
            if not result.shape:
                return bool(result)
            return result

    def intersection(self, other: Interval) -> Interval:
        """Return an interval that is contained by both ``self`` and ``other``.

        When there is no overlap between the intervals, `NoOverlapError` is
        raised.

        Parameters
        ----------
        other
            Interval to intersect with this one.
        """
        new_start = max(self.start, other.start)
        new_stop = min(self.stop, other.stop)
        if new_start < new_stop:
            return Interval(start=new_start, stop=new_stop)
        raise NoOverlapError(f"No overlap between {self} and {other}.")

    def dilated_by(self, padding: int) -> Interval:
        """Return a new interval padded by the given amount on both sides.

        Parameters
        ----------
        padding
            Number of points to add to each side of the interval.
        """
        return Interval(start=self._start - padding, stop=self._stop + padding)

    def slice_within(self, other: Interval) -> slice:
        """Return the `slice` that corresponds to the values in this interval
        when the items of the container being sliced correspond to ``other``.

        This assumes ``other.contains(self)``.

        Parameters
        ----------
        other
            Interval whose values correspond to the container being sliced.
        """
        if not other.contains(self):
            raise IndexError(
                f"Can not calculate a slice of {other} within {self} "
                "since the given interval does not contain this one."
            )
        return slice(self.start - other.start, self.stop - other.start)

    @classmethod
    def from_legacy(cls, legacy: Any) -> Interval:
        """Convert from an `lsst.geom.IntervalI` instance.

        Parameters
        ----------
        legacy
            Legacy `lsst.geom.IntervalI` instance to convert.
        """
        return cls(legacy.begin, legacy.end)

    def to_legacy(self) -> Any:
        """Convert to an `lsst.geom.IntervalI` instance."""
        from lsst.geom import IntervalI

        return IntervalI(min=self.min, max=self.max)

    def __reduce__(self) -> tuple[type[Interval], tuple[int, int]]:
        return (
            Interval,
            (
                self._start,
                self._stop,
            ),
        )

    @classmethod
    def __get_pydantic_core_schema__(
        cls, source_type: Any, handler: pydantic.GetCoreSchemaHandler
    ) -> pcs.CoreSchema:
        from_typed_dict = pcs.chain_schema(
            [
                handler(_SerializedInterval),
                pcs.no_info_plain_validator_function(cls._validate),
            ]
        )
        return pcs.json_or_python_schema(
            json_schema=from_typed_dict,
            python_schema=pcs.union_schema([pcs.is_instance_schema(Interval), from_typed_dict]),
            serialization=pcs.plain_serializer_function_ser_schema(cls._serialize, info_arg=False),
        )

    @classmethod
    def __get_pydantic_json_schema__(
        cls, schema: pcs.CoreSchema, handler: pydantic.GetJsonSchemaHandler
    ) -> JsonSchemaValue:
        return handler(pydantic.TypeAdapter(_SerializedInterval).core_schema)

    @classmethod
    def _validate(cls, data: _SerializedInterval) -> Interval:
        return cls(**data)

    def _serialize(self) -> _SerializedInterval:
        return {"start": self._start, "stop": self._stop}


class IntervalSliceFactory:
    """A factory for `Interval` objects using array-slice syntax.

    Parameters
    ----------
    parent
        Interval that constructed intervals must be contained by, or `None`
        to allow any bounds.
    is_local
        Whether slice bounds are interpreted relative to the start of
        ``parent`` rather than as absolute coordinates.

    Notes
    -----
    When indexed with a single slice on the `Interval.factory` attribute, this
    returns an `Interval` with exactly the given bounds::

        assert Interval.factory[3:6] == Interval(start=3, stop=6)

    A missing start bound is replaced by ``0``, but a missing stop bound is
    not allowed.

    When obtained from the `Interval.absolute` property, indices are absolute
    coordinate values, but any omitted bounds are replaced with the parent
    interval's bounds::

        parent = Interval.factory[3:6]
        assert Interval.factory[4:5] == parent.absolute[:5]

    The final interval is also checked to be contained by the parent interval.

    When obtained from the `Interval.local` property, indices are interpreted
    as relative to the parent interval, and negative indices are relative to
    the end (like `~collections.abc.Sequence` indexing)::

        parent = Interval.factory[3:6]
        assert Interval.factory[4:5] == parent.local[1:-1]

    When the stop bound is greater than the size of the parent interval, the
    returned interval is clipped to be contained by the parent (as in
    `~collections.abc.Sequence` indexing).
    """

    def __init__(self, parent: Interval | None = None, is_local: bool = False) -> None:
        self._parent = parent
        self._is_local = is_local

    def __getitem__(self, s: slice) -> Interval:
        if s.step is not None and s.step != 1:
            raise ValueError(f"Slice {s} has non-unit step.")
        if self._is_local:
            assert self._parent is not None, "is_local=True requires a parent interval"
            start, stop, _ = s.indices(self._parent.size)
            start += self._parent.start
            stop += self._parent.start
        else:
            start = s.start
            stop = s.stop
            if start is None:
                if self._parent is None:
                    start = 0
                else:
                    start = self._parent.start
            if stop is None:
                if self._parent is None:
                    raise IndexError("An Interval cannot have an empty upper bound.")
                stop = self._parent.stop
        if self._parent is not None:
            if start < self._parent.start:
                raise IndexError(f"Absolute start {start} (passed as {s.start}) is < {self._parent.start}.")
            if stop > self._parent.stop:
                raise IndexError(f"Absolute stop {stop} (passed as {s.stop}) is > {self._parent.stop}.")
        return Interval(start=start, stop=stop)


Interval.factory = IntervalSliceFactory()


class _SerializedBox(TypedDict):
    y: _SerializedInterval
    x: _SerializedInterval


class Box:
    """An axis-aligned 2-d rectangular region.

    Boxes should generally be constructed by a classmethod factory (e.g.
    `from_shape`, `from_float_bounds`, `from_sky_circle`) or the `factory`
    slicing proxy::

        box = Box.factory[y_a:y_b, x_a:x_b]

    unless the ``y`` and ``x`` intervals are already available.

    Parameters
    ----------
    y
        Interval for the y dimension.
    x
        Interval for the x dimension.

    Raises
    ------
    TypeError
        Raised if ``y`` or ``x`` is not an `Interval`.

    Notes
    -----
    `Box` implements the necessary hooks to be included directly in a
    `pydantic.BaseModel`, even though it is neither a built-in type nor a
    Pydantic model itself.
    """

    def __init__(self, y: Interval, x: Interval) -> None:
        match (y, x):
            case (Interval(), Interval()):
                self._intervals = YX(y, x)
            case _:
                raise TypeError(
                    f"Box arguments must be Interval instances, ordered (y, x); got ({y!r}, {x!r}). "
                    "See the Box.factory slice syntax and the from_* class methods for other ways "
                    "to construct a Box."
                )

    __slots__ = ("_intervals",)

    factory: ClassVar[BoxSliceFactory]
    """A factory for creating boxes using slice syntax.

    For example::

        box = Box.factory[2:5, 3:9]
    """

    @classmethod
    def from_shape(cls, shape: Sequence[int], start: Sequence[int] | None = None) -> Box:
        """Construct a box from its shape and optional start.

        Parameters
        ----------
        shape
            Sequence of sizes, ordered ``(y, x)`` (except for `XY` instances).
        start
            Sequence of starts, ordered ``(y, x)`` (except for `XY` instances).
        """
        if start is None:
            start = (0,) * len(shape)
        match shape:
            case XY(x=x_size, y=y_size):
                pass
            case [y_size, x_size]:
                pass
            case _:
                raise ValueError(f"Invalid sequence for shape: {shape!r}.")
        match start:
            case XY(x=x_start, y=y_start):
                pass
            case [y_start, x_start]:
                pass
            case _:
                raise ValueError(f"Invalid sequence for start: {start!r}.")
        return Box(y=Interval.from_size(y_size, start=y_start), x=Interval.from_size(x_size, start=x_start))

    @classmethod
    def from_float_bounds(cls, *, x_min: float, x_max: float, y_min: float, y_max: float) -> Box:
        """Construct a box from floating-point bounds ensuring that all the
        are contained in the new box.

        Parameters
        ----------
        x_min
            Minimum X value.
        x_max
            Maximum X value.
        y_min
            Minimum Y value.
        y_max
            Maximum Y value.

        Notes
        -----
        Uses the same rounding convention as `lsst.images.Region.bbox`, so that
        pixels whose centers lie within the bounds are included.
        """
        return Box.factory[
            round_half_up(y_min) : round_half_down(y_max) + 1,
            round_half_up(x_min) : round_half_down(x_max) + 1,
        ]

    @classmethod
    def from_sky_circle(
        cls,
        sky_projection: SkyProjection,
        center: astropy.coordinates.SkyCoord,
        radius: astropy.coordinates.Angle,
    ) -> Box:
        """Calculate a bounding box from a sky projection and a circular
        sky region.

        Parameters
        ----------
        sky_projection
            The sky projection mapping pixels to sky.
        center
            The center of the circle, as a scalar
            `astropy.coordinates.SkyCoord` in any frame.
        radius
            Radius of the circle, as a scalar `astropy.coordinates.Angle`.

        Returns
        -------
        Box
            Bounding box enclosing the circle based on the sky projection.

        Raises
        ------
        ValueError
            Raised if ``center`` or ``radius`` is not scalar, or if this
            image has no sky projection.
        """
        if not center.isscalar:
            raise ValueError("The center of the sky circle must be a scalar SkyCoord.")
        if not radius.isscalar:
            raise ValueError("The radius of the sky circle must be a scalar Angle.")
        center = center.transform_to("icrs")

        # Use pyast directly for the region handling.
        sky_region = Ast.Circle(
            Ast.SkyFrame("System=ICRS"),
            1,
            [center.ra.rad, center.dec.rad],
            [radius.to_value(u.rad)],
        )

        # If it is not already a pyast mapping
        # (e.g., it is implemented with astshim), convert it by round-tripping
        # the AST textual serialization through a pyast Channel.
        sky_to_pixel: Any = sky_projection.sky_to_pixel_transform._ast_mapping
        if not isinstance(sky_to_pixel, Ast.Mapping):
            # Comments must be disabled for pyast to be able to parse the
            # astshim serialization.
            sky_to_pixel = Ast.Channel(sky_to_pixel.show(False).splitlines()).read()

        # Calculate the Box around the region.
        pixel_region = sky_region.mapregion(sky_to_pixel, Ast.Frame(2))
        lbnd, ubnd = pixel_region.getregionbounds()
        return Box.from_float_bounds(
            x_min=float(lbnd[0]),
            x_max=float(ubnd[0]),
            y_min=float(lbnd[1]),
            y_max=float(ubnd[1]),
        )

    @classmethod
    def hull(
        cls,
        first: Box | XY[int] | YX[int],
        *args: Box | XY[int] | YX[int],
        x: Iterable[int] = (),
        y: Iterable[int] = (),
    ) -> Box:
        """Construct a box that includes all of the given boxes or points.

        Parameters
        ----------
        first
            First point or box to include in the hull.
        *args
            Additional points and/or boxes to include in the hull.
        x
            An iterable of x points to include.
        y
            An iterable of y points to include.
        """
        x_hull = Interval.hull(first.x, *[arg.x for arg in args], *x)
        y_hull = Interval.hull(first.y, *[arg.y for arg in args], *y)
        return Box(x=x_hull, y=y_hull)

    @property
    def min(self) -> YX[int]:
        """The inclusive minimum bounds of the box, ordered ``(y, x)``
        (`YX` [`int`]).
        """
        return YX(y=self._intervals.y.min, x=self._intervals.x.min)

    @property
    def max(self) -> YX[int]:
        """The inclusive maximum bounds of the box, ordered ``(y, x)``
        (`YX` [`int`]).
        """
        return YX(y=self._intervals.y.max, x=self._intervals.x.max)

    @property
    def start(self) -> YX[int]:
        """Tuple holding the inclusive `Interval.start` bvound, ordered
        ``(y, x)`` (`YX` [`int`]).

        This is an alias for `min`, typically paired with `stop` for
        half-exclusive ranges.
        """
        return YX(self.y.start, self.x.start)

    @property
    def stop(self) -> YX[int]:
        """Tuple holding the exclusive `Interval.stop` bound, ordered
        ``(y, x)`` (`YX` [`int`]).

        The values in this tuple are one greater than those in `max`.  It is
        typically paired with `start` for half-exclusive ranges.
        """
        return YX(self.y.stop, self.x.stop)

    @property
    def shape(self) -> YX[int]:
        """Tuple holding the sizes of the intervals, ordered ``(y, x)``
        (`YX` [`int`]).
        """
        return YX(self.y.size, self.x.size)

    @property
    def x(self) -> Interval:
        """The x-dimension interval (`int`)."""
        return self._intervals[-1]

    @property
    def y(self) -> Interval:
        """The y-dimension interval (`int`)."""
        return self._intervals[-2]

    @property
    def center(self) -> XY[float]:
        """The center of the box (`XY` [`float`])."""
        return XY(x=self.x.center, y=self.y.center)

    @property
    def area(self) -> int:
        """The number of pixels in the box (`int`)."""
        return self.x.size * self.y.size

    @property
    def absolute(self) -> BoxSliceFactory:
        """A factory for constructing a contained `Box` using slice
        syntax and absolute coordinates.

        Notes
        -----
        Slice bounds that are absent are replaced with the bounds of ``self``.
        """
        return BoxSliceFactory(y=self.y.absolute, x=self.x.absolute)

    @property
    def local(self) -> BoxSliceFactory:
        """A factory for constructing a contained `Interval` using a slice
        relative to the start of this one (`BoxSliceFactory`).

        Notes
        -----
        This factory interprets slices as "local" coordinates, in which ``0``
        corresponds to ``self.start``.  Negative bounds are relative to
        ``self.stop``, as is usually the case for Python sequences.
        """
        return BoxSliceFactory(y=self.y.local, x=self.x.local)

    def meshgrid(self, n: int | Sequence[int] | None = None, *, step: float | None = None) -> XY[np.ndarray]:
        """Return a pair of 2-d arrays of the coordinate values of the box.

        Parameters
        ----------
        n
            Number of points in each dimension.  If a sequence, points are
            assumed to be ordered ``(x, y)`` unless a `YX` instance is
            provided.
        step
            Set ``n`` such that the distance between points is equal to or
            just less than this in each dimension.  Mutually exclusive with
            ``n``.

        Returns
        -------
        `XY` [`numpy.ndarray`]
            A pair of arrays, each of which is 2-d with floating-point values.

        See Also
        --------
        numpy.meshgrid
        """
        if n is not None and step is not None:
            raise TypeError("'n' and 'step' cannot both be provided.")
        match n:
            case int():
                ax = self.x.linspace(n)
                ay = self.y.linspace(n)
            case YX(y=ny, x=nx):
                ax = self.x.linspace(nx)
                ay = self.y.linspace(ny)
            case [nx, ny]:
                ax = self.x.linspace(nx)
                ay = self.y.linspace(ny)
            case None:
                ax = self.x.linspace(step=step)
                ay = self.y.linspace(step=step)
            case _:
                raise ValueError(f"Unexpected values for n ({n})")
        return XY(*np.meshgrid(ax, ay))

    def padded(self, padding: int | YX[int] | XY[int]) -> Box:
        """Return a new box expanded by the given padding on
        all sides.

        Parameters
        ----------
        padding
            Number of pixels to expand the box by on every side.
        """
        if isinstance(padding, int):
            padding = XY(x=padding, y=padding)
        return Box(y=self.y.padded(padding.y), x=self.x.padded(padding.x))

    def __eq__(self, other: object) -> bool:
        if type(other) is Box:
            return self._intervals == other._intervals
        return False

    def __repr__(self) -> str:
        return f"Box(y={self.y!r}, x={self.x!r})"

    def __str__(self) -> str:
        return f"[y={self.y}, x={self.x}]"

    @overload
    def contains(self, other: Box, /) -> bool: ...

    @overload
    def contains(self, point: XY[int | float] | YX[int | float], /) -> bool: ...

    @overload
    def contains(self, point: XY[npt.ArrayLike] | YX[npt.ArrayLike], /) -> np.ndarray: ...

    @overload
    def contains(self, /, *, y: int | float, x: int | float) -> bool: ...

    @overload
    def contains(self, /, *, y: npt.ArrayLike, x: npt.ArrayLike) -> np.ndarray: ...

    def contains(
        self,
        other: Box | XY[Any] | YX[Any] | None = None,
        /,
        *,
        y: Any = None,
        x: Any = None,
    ) -> bool | np.ndarray:
        """Test whether this box fully contains another or one or more points.

        Parameters
        ----------
        other
            Another box, or an `XY` or `YX` coordinate pair, to compare to.
            Mutually exclusive with ``x`` and ``y``.
        y
            One or more Y coordinates to test for containment, as a scalar or
            any array-like.  Results are broadcast against ``x``.
            Mutually exclusive with ``other``.
        x
            One or more X coordinates to test for containment, as a scalar or
            any array-like.  Results are broadcast against ``y``.
            Mutually exclusive with ``other``.

        Returns
        -------
        `bool` | `numpy.ndarray`
            If ``other`` was passed or ``x`` and ``y`` are both scalars, a
            single `bool` value.  If ``x`` and ``y`` are array-like, a boolean
            array with their broadcasted shape.

        Notes
        -----
        In order to yield the desired behavior for floating-point arguments,
        points are actually tested against an interval that is 0.5 larger on
        both sides: this makes positions within the outer boundary of pixels
        (but beyond the centers of those pixels, which have integer positions)
        appear "on the image".
        """
        match other:
            case None:
                if x is None or y is None:
                    raise TypeError("Pass a box, a point, or both x= and y= to 'Box.contains'.")
            case Box():
                if x is not None or y is not None:
                    raise TypeError("'Box.contains' other argument is mutually exclusive with x= and y=.")
                return all(a.contains(b) for a, b in zip(self._intervals, other._intervals, strict=True))
            case XY() | YX():
                if x is not None or y is not None:
                    raise TypeError("'Box.contains' other argument is mutually exclusive with x= and y=.")
                x, y = other.x, other.y
            case _:
                raise TypeError(f"Unexpected positional argument type: {type(other)!r}.")
        result = np.logical_and(self.x.contains(x), self.y.contains(y))
        if not result.shape:
            return bool(result)
        return result

    @overload
    def intersection(self, other: Box) -> Box: ...

    @overload
    def intersection(self, other: Region) -> Region | Box: ...

    @overload
    def intersection(self, other: Bounds) -> Bounds: ...

    def intersection(self, other: Bounds) -> Bounds:
        """Return a bounds object that is contained by both ``self`` and
        ``other``.

        When there is no overlap, `NoOverlapError` is raised.

        Parameters
        ----------
        other
            Bounds to intersect with this one.
        """
        from ._concrete_bounds import _intersect_box

        return _intersect_box(self, other)

    def dilated_by(self, padding: int) -> Box:
        """Return a new box padded by the given amount on all sides.

        Parameters
        ----------
        padding
            Number of pixels to pad the box by on every side.
        """
        return Box(*[i.dilated_by(padding) for i in self._intervals])

    def slice_within(self, other: Box) -> YX[slice]:
        """Return a `tuple` of `slice` objects that correspond to the
        positions in this box when the items of the container being sliced
        correspond to ``other``.

        This assumes ``other.contains(self)``.

        Parameters
        ----------
        other
            Box that the sliced container's items correspond to.
        """
        return YX(self.y.slice_within(other.y), self.x.slice_within(other.x))

    @property
    def bbox(self) -> Box:
        """The box itself (`Box`).

        This is provided for compatibility with the `Bounds` interface.
        """
        return self

    def boundary(self) -> Iterator[YX[int]]:
        """Iterate over the corners of the box as ``(y, x)`` tuples.

        Yields
        ------
        corner
            Each corner in turn.
        """
        if len(self._intervals) != 2:
            raise TypeError("Box is not 2-d.")
        yield YX(self.y.min, self.x.min)
        yield YX(self.y.min, self.x.max)
        yield YX(self.y.max, self.x.max)
        yield YX(self.y.max, self.x.min)

    def to_polygon(self) -> Polygon:
        """Convert the box to a polygon with floating-point vertices.

        Notes
        -----
        Because the integer min and max coordinates of a box are
        interpreted as pixel centers, these are expanded by 0.5 on all sides
        before using them to form the polygon vertices.
        """
        from ._polygon import Polygon

        return Polygon.from_box(self)

    def segmentize(self, max_length: float | None = None) -> Polygon:
        """Return an equivalent polygon with any segments longer than the
        given size subdivided.

        Parameters
        ----------
        max_length
            Maximum length of any segment in the returned region.  If `None`,
            this call is equivalent to `to_polygon`.

        Notes
        -----
        Because the integer min and max coordinates of a box are
        interpreted as pixel centers, these are expanded by 0.5 on all sides
        before using them to form the polygon vertices.
        """
        result = self.to_polygon()
        if max_length is not None:
            result = result.segmentize(max_length)
        return result

    def transform(self, transform: Transform[Any, Any]) -> Polygon:
        """Apply a coordinate transform to the box, returning a polygon.

        Parameters
        ----------
        transform
            Coordinate transform to apply (in the forward direction).

        Notes
        -----
        This transforms the polygon representation of the box (see
        `to_polygon`), which expands its vertices by 0.5 on all sides to cover
        full pixels before transforming them.
        """
        return self.to_polygon().transform(transform)

    def __reduce__(self) -> tuple[type[Box], tuple[Interval, ...]]:
        return (Box, self._intervals)

    @classmethod
    def from_legacy(cls, legacy: Any) -> Box:
        """Convert from an `lsst.geom.Box2I` instance.

        Parameters
        ----------
        legacy
            Legacy `lsst.geom.Box2I` to convert.
        """
        return cls(y=Interval.from_legacy(legacy.y), x=Interval.from_legacy(legacy.x))

    def to_legacy(self) -> Any:
        """Convert to an `lsst.geom.BoxI` instance."""
        from lsst.geom import Box2I

        return Box2I(x=self.x.to_legacy(), y=self.y.to_legacy())

    def to_galsim_bounds(self) -> GalSimBoundsI:
        """Convert to a `galsim.BoundsI` instance."""
        from galsim import BoundsI

        return BoundsI(xmin=self.x.min, xmax=self.x.max, ymin=self.y.min, ymax=self.y.max)

    @classmethod
    def __get_pydantic_core_schema__(
        cls, source_type: Any, handler: pydantic.GetCoreSchemaHandler
    ) -> pcs.CoreSchema:
        from_typed_dict = pcs.chain_schema(
            [
                handler(_SerializedBox),
                pcs.no_info_plain_validator_function(cls._validate),
            ]
        )
        return pcs.json_or_python_schema(
            json_schema=from_typed_dict,
            python_schema=pcs.union_schema([pcs.is_instance_schema(Box), from_typed_dict]),
            serialization=pcs.plain_serializer_function_ser_schema(cls._serialize, info_arg=False),
        )

    @classmethod
    def __get_pydantic_json_schema__(
        cls, schema: pcs.CoreSchema, handler: pydantic.GetJsonSchemaHandler
    ) -> JsonSchemaValue:
        return handler(pydantic.TypeAdapter(_SerializedBox).core_schema)

    @classmethod
    def _validate(cls, data: _SerializedBox) -> Box:
        return cls(y=Interval._validate(data["y"]), x=Interval._validate(data["x"]))

    def _serialize(self) -> _SerializedBox:
        return {"y": self.y._serialize(), "x": self.x._serialize()}

    def serialize(self) -> Box:
        """Return a Pydantic-friendly representation of this object.

        This method just returns the `Box` itself, since that already provides
        Pydantic serialization hooks.  It exists for compatibility with the
        `Bounds` protocol.
        """
        return self

    def deserialize(self) -> Box:
        """Deserialize a bounds object on the assumption it is a `Box`.

        This method just returns the `Box` itself, since that already provides
        Pydantic serialization hooks.  It exists for compatibility with the
        `Bounds` protocol.
        """
        return self


class BoxSliceFactory:
    """A factory for `Box` objects using array-slice syntax.

    Parameters
    ----------
    y
        Slice factory used for the y axis.
    x
        Slice factory used for the x axis.

    Notes
    -----
    When `Box.factory` is indexed with a pair of slices, this returns a
    `Box` with exactly those bounds::

        assert (
            Box.factory[3:6, -1:2]
            == Box(x=Interval(start=-1, stop=2), y=Interval(start=3, stop=6)
        )

    A missing start bound is replaced by ``0``, but a missing stop bound is
    not allowed.

    When obtained from the `Box.absolute` property, indices are absolute
    coordinate values, but any omitted bounds are replaced with the parent
    box's bounds::

        parent = Box.factory[3:6, -1:2]
        assert Box.factory[4:5, 0:2] == parent.absolute[:5, 0:]

    The final box is also checked to be contained by the parent box.

    When obtained from the `Box.local` property, indices are interpreted
    as relative to the parent box, and negative indices are relative to
    the end (like `~collections.abc.Sequence` indexing)::

        parent = Box.factory[3:6, -1:2]
        assert Box.factory[4:5, 0:2] == parent.local[1:-1, 1:]
    """

    def __init__(
        self, y: IntervalSliceFactory = Interval.factory, x: IntervalSliceFactory = Interval.factory
    ) -> None:
        self._y = y
        self._x = x

    def __getitem__(self, key: tuple[slice, slice]) -> Box:
        match key:
            case XY(x=x, y=y):
                return Box(y=self._y[y], x=self._x[x])
            case (y, x):
                return Box(y=self._y[y], x=self._x[x])
            case _:
                raise TypeError("Expected exactly two slices.")


Box.factory = BoxSliceFactory()


# The @runtime_checkable decorator makes this work as a butler storage class
@runtime_checkable
class Bounds(Protocol):
    """A protocol for objects that represent the validity region for a function
    defined in 2-d pixel coordinates.

    Notes
    -----
    Most objects natively have a simple 2-d bounding box as their bounds
    (typically the boundary of a sensor), and the `Box` class is hence the
    most common bounds implementation.  But sometimes a large chunk of that
    box may be missing due to vignetting or bad amplifiers, and we may want to
    transform from one coordinate system to another.  The Bounds interface is
    intended to handle both of these cases as well.
    """

    @property
    def bbox(self) -> Box: ...

    @overload
    def contains(self, point: XY[int | float] | YX[int | float], /) -> bool: ...

    @overload
    def contains(self, point: XY[npt.ArrayLike] | YX[npt.ArrayLike], /) -> np.ndarray: ...

    @overload
    def contains(self, /, *, x: int | float, y: int | float) -> bool: ...

    @overload
    def contains(self, /, *, x: npt.ArrayLike, y: npt.ArrayLike) -> np.ndarray: ...

    def contains(
        self,
        point: XY[Any] | YX[Any] | None = None,
        /,
        *,
        x: int | float | npt.ArrayLike | None = None,
        y: int | float | npt.ArrayLike | None = None,
    ) -> bool | np.ndarray:
        """Test whether one or more points fall within these bounds.

        Parameters
        ----------
        point
            An `XY` or `YX` coordinate pair to test for containment.
            Mutually exclusive with ``x`` and ``y``.
        x
            One or more X coordinates to test for containment, as a scalar or
            any array-like.  Results are broadcast against ``y``.
            Mutually exclusive with ``point``.
        y
            One or more Y coordinates to test for containment, as a scalar or
            any array-like.  Results are broadcast against ``x``.
            Mutually exclusive with ``point``.

        Returns
        -------
        `bool` | `numpy.ndarray`
            If ``x`` and ``y`` are both scalars, a single `bool` value.  If
            ``x`` and ``y`` are array-like, a boolean array with their
            broadcasted shape.
        """
        ...

    def intersection(self, other: Bounds) -> Bounds:
        """Compute the intersection of this bounds object with another.

        Parameters
        ----------
        other
            Bounds to intersect with this one.
        """
        ...

    def serialize(self) -> BoundsSerializationModel:
        """Convert a bounds instance into a serializable object.

        Notes
        -----
        The returned object must support direct nesting with Pydantic models
        and have a ``deserialize`` method (taking no arguments) that converts
        back to this `Bounds` type.  It is common for `serialize` and
        ``deserialize`` to just return ``self``, when the bounds object is
        natively serializable.
        """
        ...


class BoundsError(ValueError):
    """Exception raised when an object is evaluated outside its bounds."""


class NoOverlapError(ValueError):
    """Exception raised when intervals or bounds do not overlap."""


class NotContainedError(RuntimeError):
    """Exception raised when intervals or bounds are not fully contained by
    another.
    """


if TYPE_CHECKING:

    def _test_types() -> None:
        interval = Interval(0, 10)
        box = Box(y=Interval(0, 10), x=Interval(0, 10))
        arr = np.zeros(3)

        # Interval.contains: scalar → bool, array-like → np.ndarray
        assert_type(interval.contains(5), bool)
        assert_type(interval.contains(arr), np.ndarray)

        # Box.contains: Box/XY/YX or scalar x/y → bool; array-like → np.ndarray
        assert_type(box.contains(box), bool)
        assert_type(box.contains(y=3, x=4), bool)
        assert_type(box.contains(y=3.0, x=4.0), bool)
        assert_type(box.contains(y=arr, x=arr), np.ndarray)
        assert_type(box.contains(XY(3, 4)), bool)
        assert_type(box.contains(YX(4, 3)), bool)
        assert_type(box.contains(XY(arr, arr)), np.ndarray)
        assert_type(box.contains(YX(arr, arr)), np.ndarray)

        # Bounds.contains (Protocol): XY/YX, scalar, array-like
        bounds: Bounds = box
        assert_type(bounds.contains(x=1, y=1), bool)
        assert_type(bounds.contains(x=1.0, y=1.0), bool)
        assert_type(bounds.contains(x=arr, y=arr), np.ndarray)
        assert_type(bounds.contains(XY(1, 1)), bool)
        assert_type(bounds.contains(YX(1, 1)), bool)
        assert_type(bounds.contains(XY(arr, arr)), np.ndarray)
        assert_type(bounds.contains(YX(arr, arr)), np.ndarray)
