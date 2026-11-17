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

from lsst.images import YX, Box
from lsst.images.cells import CellGrid, CellIJ

GRID = CellGrid(bbox=Box.from_shape((30, 30)), cell_shape=YX(10, 10))


def test_cell_grid_cell_indices() -> None:
    """Test iteration over cell indices in i-then-j order."""
    assert list(GRID.cell_indices()) == [CellIJ(i=i, j=j) for i in range(3) for j in range(3)]


def test_cell_grid_len() -> None:
    """Test that the length is the number of cells."""
    assert len(GRID) == 9


def test_cell_grid_contains_cell() -> None:
    """Test the membership test for cell indices."""
    assert GRID.contains_cell(CellIJ(i=0, j=0))
    assert GRID.contains_cell(CellIJ(i=2, j=2))
    assert not GRID.contains_cell(CellIJ(i=3, j=0))
    assert not GRID.contains_cell(CellIJ(i=0, j=3))
    assert not GRID.contains_cell(CellIJ(i=-1, j=0))


def test_cell_grid_model_protocol() -> None:
    """Test `CellGrid` still supports the `dict` conversion it inherits from
    `pydantic.BaseModel.__iter__`.
    """
    assert dict(GRID).keys() == {"bbox", "cell_shape"}
    assert GRID.model_dump().keys() == {"bbox", "cell_shape"}
