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

__all__ = ("compute_unit_conversion_scaling",)

import astropy.units
import numpy as np

from .._geom import Box
from ._concrete import Field


def _get_unit_conversion_factor(
    original: astropy.units.UnitBase, new: astropy.units.UnitBase
) -> float | None:
    try:
        return float(original.to(new))
    except astropy.units.UnitConversionError:
        return None


def compute_unit_conversion_scaling(
    old_unit: astropy.units.UnitBase,
    new_unit: astropy.units.UnitBase,
    photometric_scaling: Field | None,
    bbox: Box,
    dtype: np.typing.DTypeLike,
) -> np.ndarray | float | None:
    """Return the array or scalar that transforms an image's units given
    a photometric scaling field, or `None` if no transformation is necessary.

    Parameters
    ----------
    old_unit
        Current units of the image.
    new_unit
        Target units for the image.
    photometric_scaling
        A photometric scaling field that may provide a path from old to new
        units.
    bbox
        Bounding box of the image.
    dtype
        Numpy data type of the image.
    """
    if (factor := _get_unit_conversion_factor(old_unit, new_unit)) is not None:
        if factor == 1.0:
            return None
        else:
            return factor
    elif photometric_scaling is None:
        raise astropy.units.UnitConversionError(
            f"There is no constant conversion from {old_unit} to {new_unit} and "
            "no photometric scaling is available ."
        )
    else:
        assert photometric_scaling.unit is not None, "Checked at construction."
        if (
            constant_factor := _get_unit_conversion_factor(old_unit * photometric_scaling.unit, new_unit)
        ) is not None:
            if constant_factor != 1.0:
                photometric_scaling = photometric_scaling * constant_factor
            scaling_array = photometric_scaling.render(bbox, dtype=dtype).array
        elif (
            constant_factor := _get_unit_conversion_factor(old_unit / photometric_scaling.unit, new_unit)
        ) is not None:
            if constant_factor != 1.0:
                photometric_scaling = photometric_scaling / constant_factor
            scaling_array = photometric_scaling.render(bbox, dtype=dtype).array
            np.true_divide(1.0, scaling_array, out=scaling_array)
        else:
            raise astropy.units.UnitConversionError(
                f"photometric_scaling with units {photometric_scaling.unit} does not "
                f"provide a path from {old_unit} to {new_unit}."
            )
        return scaling_array
