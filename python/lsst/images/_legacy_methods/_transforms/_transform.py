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

__all__ = ("transform_from_legacy", "transform_to_legacy")

from typing import TYPE_CHECKING, Any

from tadpl import Bounds, Frame, Transform

if TYPE_CHECKING:
    try:
        from lsst.afw.geom import TransformPoint2ToPoint2 as LegacyTransform
    except ImportError:
        type LegacyTransform = Any  # type: ignore[no-redef]


def transform_from_legacy[I: Frame, O: Frame](
    legacy: LegacyTransform,
    in_frame: I,
    out_frame: O,
    in_bounds: Bounds | None = None,
    out_bounds: Bounds | None = None,
) -> Transform[I, O]:
    """Construct a transform from a legacy `lsst.afw.geom.Transform`.

    Parameters
    ----------
    legacy : `lsst.afw.geom.Transform`
        Legacy transform object.
    in_frame
        Coordinate frame for input points to the forward transform.
    out_frame
        Coordinate frame for output points from the forward transform.
    in_bounds
        The region that bounds valid input points.
    out_bounds
        The region that bounds valid output points.
    """
    return Transform(
        in_frame,
        out_frame,
        legacy.getMapping(),
        in_bounds=in_bounds,
        out_bounds=out_bounds,
    )


def transform_to_legacy(self: Transform[Any, Any]) -> LegacyTransform:  # numpydoc ignore=PR01
    """Convert to a legacy `lsst.afw.geom.TransformPoint2ToPoint2`
    instance.
    """
    from lsst.afw.geom import TransformPoint2ToPoint2 as LegacyTransform

    return LegacyTransform(self._ast_mapping, False)
