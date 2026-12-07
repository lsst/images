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

__all__ = ("PiffSerializationModel", "PiffWrapper")

import operator

from collections.abc import Iterator

from contextlib import contextmanager

from functools import cached_property

from logging import getLogger

from typing import TYPE_CHECKING, Annotated, Any, ClassVar, Literal

import astropy.io.fits

import numpy as np

import pydantic

from .. import serialization

from .._concrete_bounds import BoundsSerializationModel

from .._geom import XY, YX, Bounds, Box, SerializableXY

from .._image import Image

from ..utils import round_half_down

from ._base import PointSpreadFunction

if TYPE_CHECKING:
    import galsim.wcs
    import piff
    import piff.config

    try:
        from lsst.meas.extensions.piff.piffPsf import PiffPsf as LegacyPiffPsf
    except ImportError:
        type LegacyPiffPsf = Any  # type: ignore[no-redef]

class PiffWrapper(PointSpreadFunction):

    @classmethod
    def from_legacy(cls, legacy_psf: LegacyPiffPsf, bounds: Bounds) -> PiffWrapper:
        return cls(impl=legacy_psf._piffResult, bounds=bounds, stamp_size=int(legacy_psf.width))

    def to_legacy(self) -> LegacyPiffPsf:
        """Convert to a legacy `lsst.meas.extensions.piff.piffPsf`."""
        from lsst.meas.extensions.piff.piffPsf import PiffPsf as LegacyPiffPsf

        return LegacyPiffPsf(self._stamp_size, self._stamp_size, self._impl)
