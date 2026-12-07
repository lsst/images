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
    "GaussianPSFSerializationModel",
    "GaussianPointSpreadFunction",
)

from functools import cached_property

from typing import Any, ClassVar

import numpy as np

import pydantic

from lsst.images._image import Image

from .. import serialization

from .._concrete_bounds import BoundsSerializationModel

from .._geom import Bounds, Box

from ..describe import DescribeOptions, Report, ReportField

from ..utils import round_half_up

from ._base import PointSpreadFunction

class GaussianPointSpreadFunction(PointSpreadFunction):

    @classmethod
    def from_legacy(cls, legacy_psf: Any, bounds: Bounds) -> GaussianPointSpreadFunction:
        """Convert from a legacy `lsst.afw.detection.GaussianPsf`.

        Parameters
        ----------
        legacy_psf
            Legacy Gaussian PSF, with a square stamp.
        bounds
            The region where this PSF model is valid.

        Returns
        -------
        `GaussianPointSpreadFunction`
            The converted PSF.

        Raises
        ------
        ValueError
            Raised if the stamp of ``legacy_psf`` is not square.
        """
        dimensions = legacy_psf.getDimensions()
        if dimensions.x != dimensions.y:
            raise ValueError(f"Legacy GaussianPsf stamp must be square; got {dimensions}.")
        return cls(legacy_psf.getSigma(), bounds=bounds, stamp_size=dimensions.x)

    def to_legacy(self) -> Any:
        """Convert to a legacy `lsst.afw.detection.GaussianPsf`."""
        from lsst.afw.detection import GaussianPsf

        return GaussianPsf(self._stamp_size, self._stamp_size, self.sigma)
