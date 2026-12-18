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

__all__ = ("CellPointSpreadFunction", "CellPointSpreadFunctionSerializationModel")

from functools import cached_property
from typing import TYPE_CHECKING, Any, ClassVar, Literal, overload

import numpy as np
import pydantic
from tadpl import XY, YX, Bounds, BoundsError, Box, Image, Interval
from tadpl.cells import CellGrid, CellGridBounds, CellIJ
from tadpl.psfs import BadKernelError, PointSpreadFunction
from tadpl.serialization import (
    ArchiveTree,
    ArrayReferenceModel,
    InlineArrayModel,
    InputArchive,
    InvalidParameterError,
    OutputArchive,
)
from tadpl.utils import check_odd_size, round_half_up

if TYPE_CHECKING:
    try:
        from lsst.afw.detection import Psf as LegacyPsf
        from lsst.cell_coadds import StitchedPsf as LegacyStitchedPsf
    except ImportError:
        type LegacyPsf = Any  # type: ignore[no-redef]
        type LegacyStitchedPsf = Any  # type: ignore[no-redef]


class CellPointSpreadFunction(PointSpreadFunction):
    """A PSF model that is at least approximately constant over cells.

    Parameters
    ----------
    array
        A 4-d array of PSF kernel images with with shape
        ``(n_cells_y, n_cells_x, psf_shape_y, psf_shape_x)``.
    bounds
        Description of the cell grid and any missing cells.  Array entries for
        missing cells should be NaN.
    resampling_kernel
        Name of the resampling kernel to use when shifting the kernel image
        into the stellar image.

    Notes
    -----
    Evaluations at cells that are not missing but whose kernel image total
    flux is not a positive finite number raise `~tadpl.psfs.BadKernelError`.
    Evaluations at missing cells raise `~tadpl.BoundsError`.

    Unlike most PSF model types, `CellPointSpreadFunction` can be subset via
    slicing:

    - a bounding `~tadpl.Box` for a subimage, which returns a new PSF with only
      the cells that cover that subimage;
    - a `~tadpl.cells.CellIJ` index, which returns the kernel image for that
      cell.
    """

    def __init__(
        self,
        array: np.ndarray,
        bounds: CellGridBounds,
        resampling_kernel: Literal["lanczos3", "lanczos5"] = "lanczos5",
    ) -> None:
        if array.ndim != 4:
            raise ValueError(
                f"array must be 4-dimensional (n_cells_y, n_cells_x, psf_y, psf_x); got {array.ndim}."
            )
        check_odd_size("psf_shape_y", array.shape[2])
        check_odd_size("psf_shape_x", array.shape[3])
        self._array = array
        self._bounds: CellGridBounds = bounds
        self._resampling_kernel = resampling_kernel

    @property
    def grid(self) -> CellGrid:
        """The grid that defines the PSF's cells (`~tadpl.cells.CellGrid`).

        Notes
        -----
        This is usually (but is not guaranteed to be) the grid for a full
        patch, even when the PSF only covers a subimage.
        """
        return self._bounds.grid

    @property
    def bounds(self) -> CellGridBounds:
        """The bounds where the PSF can be evaluated
        (`~tadpl.cells.CellGridBounds`).
        """
        return self._bounds

    @cached_property
    def kernel_bbox(self) -> Box:
        return Box.centered_at(x=0, y=0, shape=self._array.shape[2:])

    @overload
    def __getitem__(self, bbox: Box) -> CellPointSpreadFunction: ...
    @overload
    def __getitem__(self, index: CellIJ) -> Image: ...

    def __getitem__(self, key: Box | CellIJ) -> CellPointSpreadFunction | Image:
        match key:
            case CellIJ():
                if key in self._bounds.missing:
                    raise BoundsError(f"Cell {key} is missing for this PSF.")
                if not self._bounds.contains_cell(key):
                    raise BoundsError(f"Cell {key} is out of bounds for this PSF.")
                index = key - self._bounds.subgrid_start
                try:
                    return Image(self._array[index.i, index.j], bbox=self.kernel_bbox)
                except IndexError:
                    raise BoundsError(f"Cell {key} is out of bounds for this PSF.")
            case Box():
                bounds, slices = self._subset_impl(self._bounds, key)
                return CellPointSpreadFunction(self._array[slices.y, slices.x, ...].copy(), bounds=bounds)
            case _:
                raise TypeError("Invalid argument for CellPointSpreadFunction.__getitem__.")

    def compute_kernel_image(self, *, x: float, y: float) -> Image:
        index = self.grid.index_of(x=round_half_up(x), y=round_half_up(y))
        try:
            result = self[index]
        except Exception as err:
            err.add_note(f"Evaluating cell PSF at x={x}, y={y}.")
            raise
        flux = result.array.sum()
        if not np.isfinite(flux) or flux <= 0.0:
            raise BadKernelError(f"PSF kernel image at cell {index} sums to {flux}.")
        return result

    def compute_stellar_image(self, *, x: float, y: float) -> Image:
        try:
            from lsst.afw.math import offsetImage
            from lsst.geom import Point2I
        except ImportError as err:
            err.add_note("CellPointSpreadFunction.compute_stellar_image cannot be used without lsst.afw.")
            raise
        ix = round_half_up(x)
        dx = x - ix
        iy = round_half_up(y)
        dy = y - iy
        kernel_image = self.compute_kernel_image(x=x, y=y)
        if dx != 0 or dy != 0:
            legacy_result = offsetImage(kernel_image.to_legacy(), dx, dy, self._resampling_kernel, 5)
        else:
            # This branch is equal to the other up to round-off error, but it's
            # convenient nonetheless because it maintains exact compatibility
            # with the legacy implementation, where the caching mechanism
            # causes the offsetImage call to be skipped.
            legacy_result = kernel_image.to_legacy()
        legacy_result.setXY0(Point2I(legacy_result.getX0() + ix, legacy_result.getY0() + iy))
        return Image.from_legacy(legacy_result)

    def serialize(self, archive: OutputArchive[Any]) -> CellPointSpreadFunctionSerializationModel:
        array_model = archive.add_array(self._array)
        return CellPointSpreadFunctionSerializationModel(array=array_model, bounds=self.bounds)

    @classmethod
    def from_legacy(
        cls, legacy_psf: LegacyStitchedPsf, bounds: Bounds | None = None
    ) -> CellPointSpreadFunction:
        # 'bounds' is accepted as an argument only for base-class
        # compatibility; we always generate our own bounds.
        from lsst.geom import Box2I

        grid = CellGrid.from_legacy(legacy_psf.grid)
        # Start with bounds that cover the entire grid.
        bounds = CellGridBounds(grid=grid, bbox=grid.bbox)
        # Shrink bounds to just the bbox where we have data.
        legacy_bbox = Box2I()
        for legacy_index in legacy_psf.images.keys():
            legacy_bbox.include(legacy_psf.grid.bbox_of(legacy_index))
        bounds = bounds[Box.from_legacy(legacy_bbox)]
        # Allocate and populate the array.
        psf_image_size_y, psf_image_size_x = legacy_psf.images.arbitrary.array.shape
        array = np.zeros(
            (bounds.subgrid_size.i, bounds.subgrid_size.j, psf_image_size_y, psf_image_size_x),
            dtype=np.float64,
        )
        missing: set[CellIJ] = set()
        for cell_index in bounds.cell_indices():
            legacy_index = cell_index.to_legacy()
            array_index = cell_index - bounds.subgrid_start
            if legacy_index in legacy_psf.images:
                array[array_index.i, array_index.j] = legacy_psf.images[legacy_index].array
            else:
                array[array_index.i, array_index.j] = np.nan
                missing.add(cell_index)
        # Modify the bounds one last time to account for missing cells.
        bounds = CellGridBounds(grid=grid, bbox=bounds.bbox, missing=frozenset(missing))
        return cls(array, bounds=bounds)

    def to_legacy(self) -> LegacyStitchedPsf:
        """Convert to a legacy `lsst.cell_coadds.StitchedPsf` object."""
        from lsst.afw.image import ImageD as LegacyImageD
        from lsst.cell_coadds import GridContainer as LegacyGridContainer
        from lsst.cell_coadds import StitchedPsf as LegacyStitchedPsf

        grid = self.grid.to_legacy()
        gc = LegacyGridContainer[LegacyImageD](grid.shape)
        for cell_index in self.bounds.cell_indices():
            gc[cell_index.to_legacy()] = self[cell_index].to_legacy()
        return LegacyStitchedPsf(gc, grid)

    @staticmethod
    def approximate_from_legacy(legacy: LegacyPsf, bounds: CellGridBounds) -> CellPointSpreadFunction:
        """Convert from a legacy PSF by evaluating it at cell centers and
        assuming variation within a cell is approximately constant.

        When the legacy PSF cannot be evaluated at a cell's center (e.g. the
        center falls outside every contributing exposure), it is instead
        sampled at the cell's four corners and the valid samples are averaged.

        Parameters
        ----------
        legacy
            Legacy point-spread function to approximate.
        bounds
            Cell grid and known-missing cells.
        """
        from lsst.afw.detection import InvalidPsfError

        stamps: dict[CellIJ, list[Image]] = {}
        missing: set[CellIJ] = set()
        x_intervals: list[Interval] = []
        y_intervals: list[Interval] = []

        def append_stamp_at(cell_index: CellIJ, point: XY[float] | YX[int]) -> bool:
            try:
                stamp = Image.from_legacy(legacy.computeKernelImage(point.to_legacy_float_point()))
                stamps.setdefault(cell_index, []).append(stamp)
                x_intervals.append(stamp.bbox.x)
                y_intervals.append(stamp.bbox.y)
            except InvalidPsfError:
                return False
            return True

        for cell_index in bounds.cell_indices():
            cell_bbox = bounds.grid.bbox_of(cell_index)
            if not append_stamp_at(cell_index, cell_bbox.center):
                # Average evaluations at corners instead (or at least the ones
                # where we can evaluate).  We use `sum` instead of `any` to
                # avoid short-circuiting.
                if not sum(append_stamp_at(cell_index, corner) for corner in cell_bbox.boundary()):
                    missing.add(cell_index)
                    continue
        if not stamps:
            raise ValueError("Given PSF could not be evaluated at any cell center or corner.")
        kernel_bbox = Box(y=Interval.hull(*y_intervals), x=Interval.hull(*x_intervals))
        array = np.full(bounds.subgrid_size.as_tuple() + kernel_bbox.shape, np.nan, dtype=np.float64)
        for cell_index, stamps_for_cell in stamps.items():
            assert stamps_for_cell, "Should be guaranteed by append_stamp_at."
            array_index = cell_index - bounds.subgrid_start
            array[array_index.i, array_index.j, :, :] = 0.0
            for stamp in stamps_for_cell:
                slices = stamp.bbox.slice_within(kernel_bbox)
                array[array_index.i, array_index.j, slices.y, slices.x] += stamp.array
            array[array_index.i, array_index.j, :, :] /= len(stamps_for_cell)
        if missing:
            bounds = CellGridBounds(
                grid=bounds.grid, bbox=bounds.bbox, missing=frozenset(bounds.missing | missing)
            )
        return CellPointSpreadFunction(array, bounds=bounds)

    @staticmethod
    def _subset_impl(bounds: CellGridBounds, bbox: Box) -> tuple[CellGridBounds, YX[slice]]:
        subset_bounds = bounds[bbox]
        start = subset_bounds.subgrid_start - bounds.subgrid_start
        stop = subset_bounds.subgrid_stop - bounds.subgrid_start
        return subset_bounds, YX(y=slice(start.i, stop.i), x=slice(start.j, stop.j))


class CellPointSpreadFunctionSerializationModel(ArchiveTree):
    """Model used to serialize CellPointSpreadFunction objects."""

    SCHEMA_NAME: ClassVar[str] = "cell_psf"
    SCHEMA_URL_BASE: ClassVar[str] = "https://images.lsst.io/schemas"
    SCHEMA_VERSION: ClassVar[str] = "1.0.0"
    MIN_READ_VERSION: ClassVar[int] = 1
    PUBLIC_TYPE: ClassVar[type] = CellPointSpreadFunction

    array: ArrayReferenceModel | InlineArrayModel = pydantic.Field(
        description=(
            "A 4-d array of PSF kernel images with with shape "
            "(n_cells_y, n_cells_x, psf_shape_y, psf_shape_x)."
        )
    )
    bounds: CellGridBounds = pydantic.Field(
        description=(
            "Description of the cell grid and any missing cells.  Array entries for "
            "missing cells should be NaN."
        )
    )

    def deserialize(
        self, archive: InputArchive[Any], *, bbox: Box | None = None, **kwargs: Any
    ) -> CellPointSpreadFunction:
        if kwargs:
            raise InvalidParameterError(
                f"Unrecognized parameters for CellPointSpreadFunction: {set(kwargs.keys())}."
            )
        bounds = self.bounds
        if bbox is not None:
            bounds, slices = CellPointSpreadFunction._subset_impl(bounds, bbox)
            array = archive.get_array(self.array, slices=slices)
        else:
            array = archive.get_array(self.array)
        return CellPointSpreadFunction(array, bounds)
