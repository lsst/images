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
    "cell_grid_from_legacy",
    "cell_grid_to_legacy",
    "cell_ij_from_legacy",
    "cell_ij_to_legacy",
)

from typing import TYPE_CHECKING, Any

from tadpl import YX
from tadpl.cells import CellGrid, CellIJ

from ._geom import box_from_legacy, to_legacy_int_extent, to_legacy_int_point

if TYPE_CHECKING:
    try:
        from lsst.cell_coadds import UniformGrid as LegacyUniformGrid
        from lsst.skymap import Index2D as LegacyIndex2D
    except ImportError:
        type LegacyUniformGrid = Any  # type: ignore[no-redef]
        type LegacyIndex2D = Any  # type: ignore[no-redef]


def cell_ij_from_legacy(legacy_index: LegacyIndex2D) -> CellIJ:
    """Convert from a legacy `lsst.skymap.Index2D` instance.

    Parameters
    ----------
    legacy_index
        Legacy `lsst.skymap.Index2D` to convert.

    Notes
    -----
    `lsst.skymap.Index2D` is ordered ``(x, y)``, i.e. ``(j, i)``.
    """
    return CellIJ(i=legacy_index.y, j=legacy_index.x)


def cell_ij_to_legacy(self: CellIJ) -> LegacyIndex2D:  # numpydoc ignore=PR01
    """Convert to a legacy `lsst.skymap.Index2D` instance.

    Notes
    -----
    `lsst.skymap.Index2D` is ordered ``(x, y)``, i.e. ``(j, i)``.
    """
    from lsst.skymap import Index2D as LegacyIndex2D

    return LegacyIndex2D(x=self.j, y=self.i)


def cell_grid_from_legacy(legacy: LegacyUniformGrid) -> CellGrid:
    """Construct from a legacy `lsst.cell_coadds.UniformGrid` object.

    Parameters
    ----------
    legacy
        Legacy grid to convert.
    """
    if legacy.padding:
        raise ValueError("Only cell grids with no padding are supported.")
    bbox = box_from_legacy(legacy.bbox)
    cell_shape = YX(y=legacy.cell_size.y, x=legacy.cell_size.x)
    return CellGrid(bbox=bbox, cell_shape=cell_shape)


def cell_grid_to_legacy(self: CellGrid) -> LegacyUniformGrid:  # numpydoc ignore=PR01
    """Convert to a legacy `lsst.cell_coadds.UniformGrid` object."""
    from lsst.cell_coadds import UniformGrid as LegacyUniformGrid

    return LegacyUniformGrid(
        to_legacy_int_extent(self.cell_shape),
        cell_ij_to_legacy(self.grid_size),
        min=to_legacy_int_point(self.bbox.min),
    )
