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
    "box_from_legacy",
    "box_from_legacy_as",
    "box_to_legacy",
    "coerce_legacy_bbox",
    "interval_from_legacy",
    "interval_from_legacy_as",
    "interval_to_legacy",
    "to_legacy_float_extent",
    "to_legacy_float_point",
    "to_legacy_int_extent",
    "to_legacy_int_point",
)

from typing import TYPE_CHECKING, Any

from tadpl import XY, YX, Box, Interval

if TYPE_CHECKING:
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


def to_legacy_int_extent(self: XY[Any] | YX[Any]) -> LegacyExtent2I:  # numpydoc ignore=PR01
    """Convert to a legacy `lsst.geom.Extent2I` object."""
    from lsst.geom import Extent2I as LegacyExtent2I

    return LegacyExtent2I(self.x, self.y)


def to_legacy_int_point(self: XY[Any] | YX[Any]) -> LegacyPoint2I:  # numpydoc ignore=PR01
    """Convert to a legacy `lsst.geom.Point2I` object."""
    from lsst.geom import Point2I as LegacyPoint2I

    return LegacyPoint2I(self.x, self.y)


def to_legacy_float_extent(self: XY[Any] | YX[Any]) -> LegacyExtent2D:  # numpydoc ignore=PR01
    """Convert to a legacy `lsst.geom.Extent2D` object."""
    from lsst.geom import Extent2D as LegacyExtent2D

    return LegacyExtent2D(self.x, self.y)


def to_legacy_float_point(self: XY[Any] | YX[Any]) -> LegacyPoint2D:  # numpydoc ignore=PR01
    """Convert to a legacy `lsst.geom.Point2D` object."""
    from lsst.geom import Point2D as LegacyPoint2D

    return LegacyPoint2D(self.x, self.y)


def interval_from_legacy_as(cls: type[Interval], legacy: Any) -> Interval:  # numpydoc ignore=PR01
    """Convert from an `lsst.geom.IntervalI` instance.

    Parameters
    ----------
    legacy
        Legacy `lsst.geom.IntervalI` instance to convert.
    """
    return cls(legacy.begin, legacy.end)


def interval_from_legacy(legacy: Any) -> Interval:
    """Convert from an `lsst.geom.IntervalI` instance.

    Parameters
    ----------
    legacy
        Legacy `lsst.geom.IntervalI` instance to convert.
    """
    return interval_from_legacy_as(Interval, legacy)


def interval_to_legacy(self: Interval) -> Any:  # numpydoc ignore=PR01
    """Convert to an `lsst.geom.IntervalI` instance."""
    from lsst.geom import IntervalI

    return IntervalI(min=self.min, max=self.max)


def box_from_legacy_as(cls: type[Box], legacy: Any) -> Box:  # numpydoc ignore=PR01
    """Convert from an `lsst.geom.Box2I` instance.

    Parameters
    ----------
    legacy
        Legacy `lsst.geom.Box2I` to convert.
    """
    return cls(y=interval_from_legacy(legacy.y), x=interval_from_legacy(legacy.x))


def box_from_legacy(legacy: Any) -> Box:
    """Convert from an `lsst.geom.Box2I` instance.

    Parameters
    ----------
    legacy
        Legacy `lsst.geom.Box2I` to convert.
    """
    return box_from_legacy_as(Box, legacy)


def box_to_legacy(self: Box) -> Any:  # numpydoc ignore=PR01
    """Convert to an `lsst.geom.BoxI` instance."""
    from lsst.geom import Box2I

    return Box2I(x=interval_to_legacy(self.x), y=interval_to_legacy(self.y))


def coerce_legacy_bbox(value: Any) -> Any:
    """Convert an `lsst.geom.Box2I` passed as a ``bbox`` read parameter.

    Parameters
    ----------
    value
        Value given for the parameter.

    Returns
    -------
    `tadpl.Box` or `NotImplemented`
        The converted box, or `NotImplemented` if ``value`` is not an
        `lsst.geom.Box2I`.
    """
    try:
        from lsst.geom import Box2I
    except ImportError:
        return NotImplemented
    if isinstance(value, Box2I):
        return box_from_legacy(value)
    return NotImplemented
