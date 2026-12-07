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

from collections.abc import Callable, Iterator, Sequence

from typing import (
    TYPE_CHECKING,
    Annotated,
    Any,
    ClassVar,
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

class YX[T](NamedTuple):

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

class XY[T](NamedTuple):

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

@final
class Interval:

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

class Box:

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
