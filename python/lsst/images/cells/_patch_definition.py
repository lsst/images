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

__all__ = ("PatchDefinition",)

from typing import TYPE_CHECKING, Any

import pydantic
from tadpl import YX, Box, SerializableYX
from tadpl.cells import CellGrid

from .._legacy_methods._geom import box_from_legacy

if TYPE_CHECKING:
    try:
        from lsst.skymap import PatchInfo as LegacyPatchInfo
    except ImportError:
        type LegacyPatchInfo = Any  # type: ignore[no-redef]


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
        """The outer bounding box of this patch (`~tadpl.Box`)."""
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
            bbox=box_from_legacy(patch_info.getOuterBBox()),
            cell_shape=YX(y=cell_extent.y, x=cell_extent.x),
        )
        return PatchDefinition(
            id=patch_info.getSequentialIndex(),
            index=YX(y=index.y, x=index.x),
            inner_bbox=box_from_legacy(patch_info.getInnerBBox()),
            cells=cell_grid,
        )
