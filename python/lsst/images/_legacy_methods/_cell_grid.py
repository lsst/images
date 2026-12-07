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
    "CellGrid",
    "CellGridBounds",
    "CellIJ",
    "PatchDefinition",
)

import dataclasses

import math

from collections.abc import Iterator

from functools import cached_property

from typing import TYPE_CHECKING, Any, assert_type, overload

import numpy as np

import numpy.typing as npt

import pydantic

from ._geom import XY, YX, Bounds, Box, SerializableYX

if TYPE_CHECKING:
    try:
        from lsst.cell_coadds import UniformGrid as LegacyUniformGrid
        from lsst.skymap import Index2D as LegacyIndex2D
        from lsst.skymap import PatchInfo as LegacyPatchInfo
    except ImportError:
        type LegacyUniformGrid = Any  # type: ignore[no-redef]
        type LegacyIndex2D = Any  # type: ignore[no-redef]
        type LegacyPatchInfo = Any  # type: ignore[no-redef]

@dataclasses.dataclass(frozen=True, order=True)
class CellIJ:

    @staticmethod
    def from_legacy(legacy_index: LegacyIndex2D) -> CellIJ:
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

    def to_legacy(self) -> LegacyIndex2D:
        """Convert to a legacy `lsst.skymap.Index2D` instance.

        Notes
        -----
        `lsst.skymap.Index2D` is ordered ``(x, y)``, i.e. ``(j, i)``.
        """
        from lsst.skymap import Index2D as LegacyIndex2D

        return LegacyIndex2D(x=self.j, y=self.i)

class CellGrid(pydantic.BaseModel, frozen=True):

    @staticmethod
    def from_legacy(legacy: LegacyUniformGrid) -> CellGrid:
        """Construct from a legacy `lsst.cell_coadds.UniformGrid` object.

        Parameters
        ----------
        legacy
            Legacy grid to convert.
        """
        if legacy.padding:
            raise ValueError("Only cell grids with no padding are supported.")
        bbox = Box.from_legacy(legacy.bbox)
        cell_shape = YX(y=legacy.cell_size.y, x=legacy.cell_size.x)
        return CellGrid(bbox=bbox, cell_shape=cell_shape)

    def to_legacy(self) -> LegacyUniformGrid:
        """Convert to a legacy `lsst.cell_coadds.UniformGrid` object."""
        from lsst.cell_coadds import UniformGrid as LegacyUniformGrid

        return LegacyUniformGrid(
            self.cell_shape.to_legacy_int_extent(),
            self.grid_size.to_legacy(),
            min=self.bbox.min.to_legacy_int_point(),
        )

class PatchDefinition(pydantic.BaseModel, frozen=True):
    """Identifiers and geometry for a full patch."""

    id: int = pydantic.Field(description="ID for the patch.")
    index: SerializableYX[int] = pydantic.Field(description="2-d index of this patch within the tract.")
    inner_bbox: Box = pydantic.Field(description="Inner bounding box of this patch.")
    cells: CellGrid = pydantic.Field(description="Cell grid for the full patch.")

    def __str__(self) -> str:
        return (
            f"id={self.id}, index=(y={self.index.y}, x={self.index.x}), "
            f"inner_bbox={self.inner_bbox}, cells=({self.cells})"
        )

    @property
    def outer_bbox(self) -> Box:
        """The outer bounding box of this patch (`.Box`)."""
        return self.cells.bbox

    @staticmethod
    def from_legacy_patch_info(patch_info: LegacyPatchInfo) -> PatchDefinition:
        """Convert from a legacy `lsst.skymap.PatchInfo` object.

        Parameters
        ----------
        patch_info
            Legacy patch definition to convert.
        """
        index = patch_info.getIndex()
        cell_extent = patch_info.getCellInnerDimensions()
        cell_grid = CellGrid(
            bbox=Box.from_legacy(patch_info.getOuterBBox()),
            cell_shape=YX(y=cell_extent.y, x=cell_extent.x),
        )
        return PatchDefinition(
            id=patch_info.getSequentialIndex(),
            index=YX(y=index.y, x=index.x),
            inner_bbox=Box.from_legacy(patch_info.getInnerBBox()),
            cells=cell_grid,
        )

if TYPE_CHECKING:

    def _test_types() -> None:
        arr = np.zeros(3)
        bbox = Box.from_shape((100, 200))
        grid = CellGrid(bbox=bbox, cell_shape=YX(10, 20))
        cgb = CellGridBounds(grid=grid, bbox=bbox)

        # CellGridBounds satisfies the Bounds Protocol.
        bounds: Bounds = cgb

        # CellGridBounds.contains: XY/YX, scalar, array-like
        assert_type(cgb.contains(x=1, y=2), bool)
        assert_type(cgb.contains(x=1.0, y=2.0), bool)
        assert_type(cgb.contains(x=arr, y=arr), np.ndarray)
        assert_type(cgb.contains(XY(1, 2)), bool)
        assert_type(cgb.contains(YX(2, 1)), bool)
        assert_type(cgb.contains(XY(arr, arr)), np.ndarray)
        assert_type(cgb.contains(YX(arr, arr)), np.ndarray)

        # Via the Bounds Protocol view, same signatures hold.
        assert_type(bounds.contains(x=1, y=1), bool)
        assert_type(bounds.contains(x=1.0, y=1.0), bool)
        assert_type(bounds.contains(x=arr, y=arr), np.ndarray)
        assert_type(bounds.contains(XY(1, 1)), bool)
        assert_type(bounds.contains(YX(1, 1)), bool)
        assert_type(bounds.contains(XY(arr, arr)), np.ndarray)
        assert_type(bounds.contains(YX(arr, arr)), np.ndarray)
