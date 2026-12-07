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

__all__ = ("to_legacy",)

from typing import Any, Protocol, cast

from tadpl.fields import BaseField
from tadpl.psfs import PointSpreadFunction


class _ConvertsToLegacy(Protocol):
    def to_legacy(self) -> Any: ...


def to_legacy(obj: BaseField | PointSpreadFunction) -> Any:
    """Convert a field or a PSF to its `lsst.afw` equivalent, using the
    conversion that belongs to its own class.

    Parameters
    ----------
    obj
        Object to convert.

    Returns
    -------
    `lsst.afw.math.BoundedField` or `lsst.afw.detection.Psf`
        The converted object.

    Notes
    -----
    Fields and PSFs each have several classes with their own ``to_legacy``,
    so code that holds one without knowing its class cannot name the function
    to call.  This looks the conversion up on the object as an ordinary method
    call would, which is why it only works once the conversions have been
    attached to the tadpl classes.
    """
    return cast(_ConvertsToLegacy, obj).to_legacy()
