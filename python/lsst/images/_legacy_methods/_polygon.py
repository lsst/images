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

__all__ = ("polygon_from_legacy", "polygon_to_legacy")

from typing import TYPE_CHECKING, Any

import numpy as np
from tadpl import Polygon

if TYPE_CHECKING:
    try:
        from lsst.afw.geom import Polygon as LegacyPolygon
    except ImportError:
        type LegacyPolygon = Any  # type: ignore[no-redef]


def polygon_from_legacy(legacy: LegacyPolygon) -> Polygon:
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


def polygon_to_legacy(self: Polygon) -> LegacyPolygon:  # numpydoc ignore=PR01
    """Convert to a legacy `lsst.afw.geom.Polygon` instance."""
    from lsst.afw.geom import Polygon as LegacyPolygon
    from lsst.geom import Point2D

    return LegacyPolygon([Point2D(x, y) for x, y in zip(self.x_vertices, self.y_vertices)])
