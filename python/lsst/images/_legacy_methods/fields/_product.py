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

__all__ = ("product_field_from_legacy", "product_field_to_legacy")

from typing import TYPE_CHECKING, Any

import astropy.units
from tadpl import Bounds
from tadpl.fields import ProductField

from .._dispatch import to_legacy

if TYPE_CHECKING:
    try:
        from lsst.afw.math import ProductBoundedField as LegacyProductBoundedField
    except ImportError:
        type LegacyProductBoundedField = Any  # type: ignore[no-redef]


def product_field_from_legacy(
    legacy: LegacyProductBoundedField,
    unit: astropy.units.UnitBase | None = None,
    bounds: Bounds | None = None,
) -> ProductField:
    """Convert from a legacy `lsst.afw.math.ProductBoundedField`.

    Parameters
    ----------
    legacy
        Legacy field to convert.
    unit
        The units of the returned field (`lsst.afw.math.BoundedField`
        objects do not know their units).
    bounds
        The bounds of the returned field, if they should be different from
        the bounding box of ``legacy``.
    """
    from ._concrete import field_from_legacy

    legacy_factors = legacy.getFactors()
    operands = [field_from_legacy(f, bounds=bounds) for f in legacy_factors[:-1]]
    operands.append(field_from_legacy(legacy_factors[-1], unit=unit, bounds=bounds))
    return ProductField(operands)


def product_field_to_legacy(self: ProductField) -> LegacyProductBoundedField:  # numpydoc ignore=PR01
    """Convert to a legacy `lsst.afw.math.ProductBoundedField`."""
    from lsst.afw.math import ProductBoundedField

    # Not all Field types have an afw analog, but we just let the exception
    # raised for those propagate.
    return ProductBoundedField([to_legacy(operand) for operand in self._operands])
