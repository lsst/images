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

__all__ = ("field_to_legacy", "field_to_legacy_photo_calib", "make_legacy_photo_calib")

from typing import TYPE_CHECKING, Any

import astropy.units
import numpy as np
from tadpl.fields import BaseField

from .._dispatch import to_legacy

if TYPE_CHECKING:
    try:
        from lsst.afw.image import PhotoCalib as LegacyPhotoCalib
        from lsst.afw.math import BoundedField as LegacyBoundedField
    except ImportError:
        type LegacyBoundedField = Any  # type: ignore[no-redef]
        type LegacyPhotoCalib = Any  # type: ignore[no-redef]


def field_to_legacy(self: BaseField) -> LegacyBoundedField:  # numpydoc ignore=PR01
    """Convert to a legacy `lsst.afw.math.BoundedField`."""
    raise NotImplementedError(f"{type(self).__name__} has no lsst.afw.math.BoundedField representation.")


def field_to_legacy_photo_calib(
    self: BaseField, image_unit: astropy.units.UnitBase
) -> LegacyPhotoCalib:  # numpydoc ignore=PR01
    """Convert to a legacy `lsst.afw.image.PhotoCalib`.

    Parameters
    ----------
    image_unit
        The units of the pixels the returned ``PhotoCalib`` will be
        associated with.
    """
    from lsst.afw.image import PhotoCalib

    if (result := make_legacy_photo_calib(image_unit)) is not None:
        return result
    field = self
    factor = image_unit.to(astropy.units.nJy / self.unit)
    if factor != 1.0:
        # TODO[DM-54556]: make sure this shouldn't be 1/factor.
        field = self._multiply_constant(factor)  # this lies about units, but we'll discard them anyway.
    (field_at_center,) = field(
        x=np.array([field.bounds.bbox.x.center]),
        y=np.array([field.bounds.bbox.y.center]),
    )
    if field.is_constant:
        return PhotoCalib(field_at_center)
    else:
        # Constructing a legacy PhotoCalib from a BoundedField alone
        # doesn't always work, because ProductBoundedField doesn't
        # implement computeMean(). Luckily PhotoCalib doesn't really care
        # about getting a true mean; it just wants some sort of central
        # tendency, so we can evaluate the field at the bbox center and use
        # that (this is what fgcmcal does when it makes a
        # ProductBoundedField PhotoCalib).
        return PhotoCalib(
            calibrationMean=field_at_center,
            calibrationErr=0.0,  # we don't round-trip this; it's not useful
            calibration=to_legacy(field),
            isConstant=False,
        )


def make_legacy_photo_calib(image_unit: astropy.units.UnitBase) -> LegacyPhotoCalib | None:
    """Make a legacy `lsst.afw.image.PhotoCalib` for an image with the
    given units, if that is possible without a photometric scaling field.

    Parameters
    ----------
    image_unit
        Units of the image the photometric calibration applies to.
    """
    from lsst.afw.image import PhotoCalib

    try:
        factor = image_unit.to(astropy.units.nJy)
    except astropy.units.UnitConversionError:
        pass
    else:
        return PhotoCalib(factor)
    return None
