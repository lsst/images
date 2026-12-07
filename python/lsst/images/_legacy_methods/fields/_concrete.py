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
    "field_from_legacy",
    "field_from_legacy_background",
    "field_from_legacy_photo_calib",
)

from typing import TYPE_CHECKING, Any

import astropy.units
import numpy as np
from tadpl import Bounds
from tadpl.fields import ChebyshevField, Field

from ._chebyshev import chebyshev_field_from_legacy, chebyshev_field_from_legacy_background
from ._product import product_field_from_legacy
from ._spline import spline_field_from_legacy_background
from ._sum import sum_field_from_legacy_background

if TYPE_CHECKING:
    try:
        from lsst.afw.image import PhotoCalib as LegacyPhotoCalib
        from lsst.afw.math import BackgroundList as LegacyBackgroundList
        from lsst.afw.math import BackgroundMI as LegacyBackground
        from lsst.afw.math import BoundedField as LegacyBoundedField
    except ImportError:
        type LegacyBoundedField = Any  # type: ignore[no-redef]
        type LegacyBackground = Any  # type: ignore[no-redef]
        type LegacyBackgroundList = Any  # type: ignore[no-redef]
        type LegacyPhotoCalib = Any  # type: ignore[no-redef]


def field_from_legacy(
    legacy_bounded_field: LegacyBoundedField,
    bounds: Bounds | None = None,
    unit: astropy.units.UnitBase | None = None,
) -> Field:
    """Convert a legacy `lsst.afw.math.BoundedField` subclass to a
    `~tadpl.fields.BaseField` object.

    Parameters
    ----------
    legacy_bounded_field
        Legacy field to convert.
    bounds
        The bounds of the returned field, if they should be different from
        the bounding box of ``legacy``.
    unit
        The units of the returned field (`lsst.afw.math.BoundedField`
        objects do not know their units).
    """
    from lsst.afw.math import ChebyshevBoundedField, ProductBoundedField

    match legacy_bounded_field:
        case ChebyshevBoundedField():
            return chebyshev_field_from_legacy(legacy_bounded_field, unit=unit, bounds=bounds)
        case ProductBoundedField():
            return product_field_from_legacy(legacy_bounded_field, unit=unit, bounds=bounds)
        case _:
            raise NotImplementedError(
                f"Conversion from {type(legacy_bounded_field).__name__} is not supported."
            )


def field_from_legacy_background(
    legacy_background: LegacyBackground | LegacyBackgroundList,
    bounds: Bounds | None = None,
    unit: astropy.units.UnitBase | None = None,
) -> Field:
    """Convert a legacy `lsst.afw.math.Background` or
    `lsst.afw.math.BackgroundList` instance to a `~tadpl.fields.BaseField`
    object.

    Parameters
    ----------
    legacy_background
        Legacy background object to convert.
    bounds
        The bounds of the returned field, if they should be different from
        the bounding box of ``legacy_background``.
    unit
        The units of the returned field (`lsst.afw.math.Background`
        objects do not know their units).
    """
    from lsst.afw.math import ApproximateControl, BackgroundList

    if isinstance(legacy_background, BackgroundList):
        return sum_field_from_legacy_background(legacy_background, bounds=bounds, unit=unit)

    approx_control = legacy_background.getBackgroundControl().getApproximateControl()
    if approx_control.getStyle() == ApproximateControl.UNKNOWN:
        return spline_field_from_legacy_background(legacy_background, bounds=bounds, unit=unit)
    else:
        return chebyshev_field_from_legacy_background(legacy_background, bounds=bounds, unit=unit)


def field_from_legacy_photo_calib(
    legacy_photo_calib: LegacyPhotoCalib,
    bounds: Bounds,
    instrumental_unit: astropy.units.UnitBase = astropy.units.electron,
) -> Field | None:
    """Convert a legacy `lsst.afw.image.PhotoCalib` into a
    `~tadpl.fields.BaseField` object.

    Parameters
    ----------
    legacy_photo_calib
        Calibration object to convert.
    bounds
        Bounds of the returned field.
    instrumental_unit
        The instrumental units the legacy calibration transforms from.  These
        will be used as the denominator of the units of the returned field,
        with ``astropy.units.nJy`` as the numerator.

    Returns
    -------
    `~tadpl.fields.BaseField` | `None`
        A field that transforms instrumental units to ``nJy``, or `None` if
        the given calibration object was an identity mapping for a legacy
        image that already had ``nJy`` pixels.
    """
    calibration_mean = legacy_photo_calib.getCalibrationMean()
    if legacy_photo_calib._isConstant:
        if calibration_mean == 1.0:
            # This image's pixels have been calibrated to nJy
            # already, which means the calibration *from* post-ISR
            # electrons that we want is stored elsewhere.
            return None
        else:
            return ChebyshevField(
                bounds,
                np.array([[calibration_mean]], dtype=np.float64),
                unit=astropy.units.nJy / instrumental_unit,
            )
    else:
        normalized_field = field_from_legacy(
            legacy_photo_calib.computeScaledCalibration(),
            unit=astropy.units.nJy / instrumental_unit,
            bounds=bounds,
        )
        return normalized_field * calibration_mean
