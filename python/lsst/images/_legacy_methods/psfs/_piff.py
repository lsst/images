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

__all__ = ("piff_psf_from_legacy", "piff_psf_to_legacy")

from typing import TYPE_CHECKING, Any

from tadpl import Bounds
from tadpl.psfs import PiffWrapper

if TYPE_CHECKING:
    try:
        from lsst.meas.extensions.piff.piffPsf import PiffPsf as LegacyPiffPsf
    except ImportError:
        type LegacyPiffPsf = Any  # type: ignore[no-redef]


def piff_psf_from_legacy(
    cls: type[PiffWrapper], legacy_psf: LegacyPiffPsf, bounds: Bounds
) -> PiffWrapper:  # numpydoc ignore=PR01
    """Convert from a legacy `lsst.meas.extensions.piff.piffPsf.PiffPsf`.

    Parameters
    ----------
    legacy_psf
        Legacy PSF object.
    bounds
        The region where this PSF model is valid.
    """
    return cls(impl=legacy_psf._piffResult, bounds=bounds, stamp_size=int(legacy_psf.width))


def piff_psf_to_legacy(self: PiffWrapper) -> LegacyPiffPsf:  # numpydoc ignore=PR01
    """Convert to a legacy `lsst.meas.extensions.piff.piffPsf`."""
    from lsst.meas.extensions.piff.piffPsf import PiffPsf as LegacyPiffPsf

    return LegacyPiffPsf(self._stamp_size, self._stamp_size, self._impl)
