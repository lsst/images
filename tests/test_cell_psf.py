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

"""Tests for the evaluation guarantees of CellPointSpreadFunction."""

from __future__ import annotations

import numpy as np
import pytest
from tadpl import YX, BoundsError, Box
from tadpl.cells import CellGrid, CellGridBounds, CellIJ
from tadpl.psfs import BadKernelError

from lsst.images.cells import CellPointSpreadFunction
from lsst.images.tests import reset_afw_mask_planes  # noqa: F401

GRID = CellGrid(bbox=Box.from_shape((20, 20)), cell_shape=YX(10, 10))
BOUNDS = CellGridBounds(grid=GRID, bbox=GRID.bbox)
BAD_CELL = CellIJ(i=1, j=0)


def _stamps() -> np.ndarray:
    """Return normalized Gaussian kernel images for every cell of `GRID`."""
    profile = np.exp(-0.5 * np.square(np.arange(-2, 3, dtype=np.float64)) / 1.5**2)
    kernel = np.multiply.outer(profile, profile)
    kernel /= kernel.sum()
    return np.broadcast_to(kernel, GRID.grid_size.as_tuple() + (5, 5)).copy()


@pytest.mark.parametrize("compute", ["compute_kernel_image", "compute_stellar_image"])
@pytest.mark.parametrize("flux", [0.0, -1.0, np.nan, np.inf])
def test_rejects_unusable_total_flux(flux: float, compute: str, request: pytest.FixtureRequest) -> None:
    """Test that cells whose kernel image total flux is not a positive finite
    number raise BadKernelError.
    """
    if compute == "compute_stellar_image":
        # Stellar images are resampled and converted through lsst.afw.
        request.getfixturevalue("reset_afw_mask_planes")
    array = _stamps()
    array[BAD_CELL.i, BAD_CELL.j] = 0.0
    array[BAD_CELL.i, BAD_CELL.j, 2, 2] = flux
    psf = CellPointSpreadFunction(array, bounds=BOUNDS)
    center = BOUNDS.grid.bbox_of(BAD_CELL).center
    with pytest.raises(BadKernelError, match="sums to"):
        getattr(psf, compute)(x=center.x, y=center.y)


def test_missing_cell_raises_bounds_error() -> None:
    """Test that evaluations at missing cells raise BoundsError rather than
    BadKernelError, even though their array entries are NaN.
    """
    bounds = CellGridBounds(grid=GRID, bbox=GRID.bbox, missing=frozenset({BAD_CELL}))
    array = _stamps()
    array[BAD_CELL.i, BAD_CELL.j] = np.nan
    psf = CellPointSpreadFunction(array, bounds=bounds)
    center = bounds.grid.bbox_of(BAD_CELL).center
    with pytest.raises(BoundsError, match="missing"):
        psf.compute_kernel_image(x=center.x, y=center.y)
    with pytest.raises(BoundsError, match="missing"):
        psf.compute_stellar_image(x=center.x, y=center.y)
