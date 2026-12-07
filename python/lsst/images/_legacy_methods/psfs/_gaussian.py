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

__all__ = ("gaussian_psf_from_legacy", "gaussian_psf_to_legacy")

from typing import Any

from tadpl import Bounds
from tadpl.psfs import GaussianPointSpreadFunction


def gaussian_psf_from_legacy(  # numpydoc ignore=PR01
    cls: type[GaussianPointSpreadFunction], legacy_psf: Any, bounds: Bounds
) -> GaussianPointSpreadFunction:
    """Convert from a legacy `lsst.afw.detection.GaussianPsf`.

    Parameters
    ----------
    legacy_psf
        Legacy Gaussian PSF, with a square stamp.
    bounds
        The region where this PSF model is valid.

    Returns
    -------
    `~tadpl.psfs.GaussianPointSpreadFunction`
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


def gaussian_psf_to_legacy(self: GaussianPointSpreadFunction) -> Any:  # numpydoc ignore=PR01
    """Convert to a legacy `lsst.afw.detection.GaussianPsf`."""
    from lsst.afw.detection import GaussianPsf

    return GaussianPsf(self._stamp_size, self._stamp_size, self.sigma)
