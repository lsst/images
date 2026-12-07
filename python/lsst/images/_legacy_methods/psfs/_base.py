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

__all__ = ("PointSpreadFunction",)

from abc import ABC, abstractmethod

from typing import Any

from .._geom import Bounds, Box

from .._image import Image

from ..describe import DescribableMixin, DescribeOptions, FieldRole, Report, ReportField

class PointSpreadFunction(DescribableMixin, ABC):

    @classmethod
    def from_legacy(cls, legacy_psf: Any, bounds: Bounds) -> PointSpreadFunction:
        """Make a PSF object from a legacy `lsst.afw.detection.Psf` instance.

        Parameters
        ----------
        legacy_psf
            Legacy PSF object.
        bounds
            The region where this PSF model is valid.

        Returns
        -------
        `~lsst.images.psfs.PointSpreadFunction`
            The converted PSF object.

        Notes
        -----
        This base class method is a factory dispatch function that
        automatically selects the right
        `~lsst.images.psfs.PointSpreadFunction` subclass to use.  When that is
        already known, a subclass `from_legacy` method can be called instead.
        """
        from lsst.afw.detection import GaussianPsf, Psf
        from lsst.cell_coadds import StitchedPsf
        from lsst.meas.extensions.piff.piffPsf import PiffPsf

        match legacy_psf:
            case PiffPsf():
                from ._piff import PiffWrapper

                return PiffWrapper.from_legacy(legacy_psf, bounds)
            case StitchedPsf():
                from ..cells import CellPointSpreadFunction

                return CellPointSpreadFunction.from_legacy(legacy_psf, bounds)
            case GaussianPsf():
                from ._gaussian import GaussianPointSpreadFunction

                return GaussianPointSpreadFunction.from_legacy(legacy_psf, bounds)
            case Psf():
                from ._legacy import LegacyPointSpreadFunction

                return LegacyPointSpreadFunction.from_legacy(legacy_psf, bounds)
            case _:
                raise TypeError(f"{type(legacy_psf).__name__!r} is not a recognized legacy PSF type.")

    def to_legacy(self) -> Any:
        """Convert to a legacy `lsst.afw.detection.Psf`, if possible."""
        raise NotImplementedError("This PSF does not support conversion to lsst.afw.detection.Psf.")
