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

__all__ = ("Polygon", "Region", "RegionDomainError", "RegionSerializationModel")

from typing import TYPE_CHECKING, Any, Literal, assert_type, overload

import numpy as np

import numpy.typing as npt

import pydantic

import pydantic_core.core_schema as pcs

import shapely

from pydantic.json_schema import JsonSchemaValue

from ._geom import XY, YX, Bounds, Box

from .describe import DescribableMixin, DescribeOptions, Report, ReportField

from .utils import round_half_down, round_half_up

if TYPE_CHECKING:
    from ._geom import Bounds
    from ._transforms import Transform

    try:
        from lsst.afw.geom import Polygon as LegacyPolygon
    except ImportError:
        type LegacyPolygon = Any  # type: ignore[no-redef]

class Polygon(Region):

    @staticmethod
    def from_legacy(legacy: LegacyPolygon) -> Polygon:
        """Convert from a legacy `lsst.afw.geom.Polygon` instance.

        Parameters
        ----------
        legacy
            Legacy `lsst.afw.geom.Polygon` to convert.
        """
        vertices = legacy.getVertices()
        x_vertices = np.zeros(len(vertices), dtype=np.float64)
        y_vertices = np.zeros(len(vertices), dtype=np.float64)
        for n, point in enumerate(vertices):
            x_vertices[n] = point.x
            y_vertices[n] = point.y
        return Polygon(x_vertices=x_vertices, y_vertices=y_vertices)

    def to_legacy(self) -> LegacyPolygon:
        """Convert to a legacy `lsst.afw.geom.Polygon` instance."""
        from lsst.afw.geom import Polygon as LegacyPolygon
        from lsst.geom import Point2D

        return LegacyPolygon([Point2D(x, y) for x, y in zip(self.x_vertices, self.y_vertices)])

if TYPE_CHECKING:

    def _test_types() -> None:
        region = Region(shapely.Point(0, 0).buffer(1.0))
        arr = np.zeros(3)

        # Region satisfies the Bounds Protocol.
        bounds: Bounds = region

        # Region.contains: XY/YX, scalar, array-like
        assert_type(region.contains(x=1.0, y=2.0), bool)
        assert_type(region.contains(x=arr, y=arr), np.ndarray)
        assert_type(region.contains(XY(1.0, 2.0)), bool)
        assert_type(region.contains(YX(2.0, 1.0)), bool)
        assert_type(region.contains(XY(arr, arr)), np.ndarray)
        assert_type(region.contains(YX(arr, arr)), np.ndarray)

        # Via the Bounds Protocol view, same signatures hold.
        assert_type(bounds.contains(x=1, y=1), bool)
        assert_type(bounds.contains(x=arr, y=arr), np.ndarray)
        assert_type(bounds.contains(XY(1, 1)), bool)
        assert_type(bounds.contains(YX(1, 1)), bool)
        assert_type(bounds.contains(XY(arr, arr)), np.ndarray)
        assert_type(bounds.contains(YX(arr, arr)), np.ndarray)
