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

import pytest

from lsst.images import (
    Polygon,
)

try:
    import lsst.afw.geom  # noqa: F401

    have_legacy = True
except ImportError:
    have_legacy = False

skip_no_legacy = pytest.mark.skipif(not have_legacy, reason="lsst legacy packages could not be imported.")


def _make_polygon() -> Polygon:
    """Return a near-box quadrilateral that is easy to reason about."""
    x_vertices = [32.0, 31.0, 50.0, 53.0]
    y_vertices = [-5.0, 7.0, 7.2, -4.8]
    return Polygon(x_vertices=x_vertices, y_vertices=y_vertices)


@skip_no_legacy
def test_polygon_legacy() -> None:
    """Test conversion to/from lsst.afw.geom.Polygon."""
    polygon = _make_polygon()
    legacy_polygon = polygon.to_legacy()
    assert legacy_polygon.calculateArea() == polygon.area
    assert Polygon.from_legacy(legacy_polygon) == polygon
