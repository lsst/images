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

__all__ = ("psf_from_legacy", "psf_to_legacy")

from typing import Any

from tadpl import Bounds
from tadpl.psfs import GaussianPointSpreadFunction, PiffWrapper, PointSpreadFunction

from ._gaussian import gaussian_psf_from_legacy
from ._piff import piff_psf_from_legacy


def psf_from_legacy(legacy_psf: Any, bounds: Bounds) -> PointSpreadFunction:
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
            return piff_psf_from_legacy(PiffWrapper, legacy_psf, bounds)
        case StitchedPsf():
            from ...cells import CellPointSpreadFunction

            return CellPointSpreadFunction.from_legacy(legacy_psf, bounds)
        case GaussianPsf():
            return gaussian_psf_from_legacy(GaussianPointSpreadFunction, legacy_psf, bounds)
        case Psf():
            from ...psfs._legacy import LegacyPointSpreadFunction

            return LegacyPointSpreadFunction.from_legacy(legacy_psf, bounds)
        case _:
            raise TypeError(f"{type(legacy_psf).__name__!r} is not a recognized legacy PSF type.")


def psf_to_legacy(self: PointSpreadFunction) -> Any:  # numpydoc ignore=PR01
    """Convert to a legacy `lsst.afw.detection.Psf`, if possible."""
    raise NotImplementedError("This PSF does not support conversion to lsst.afw.detection.Psf.")
