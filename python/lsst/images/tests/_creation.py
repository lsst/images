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

__all__ = ("add_gradient_background", "make_random_sky_projection")


import astropy.units as u
import astropy.wcs.wcsapi
import numpy as np

from .._backgrounds import BackgroundMap
from .._geom import Box
from .._transforms import Frame, SkyProjection
from ..fields import ChebyshevField


def add_gradient_background(
    backgrounds: BackgroundMap,
    unit: u.UnitBase,
    bbox: Box,
    *,
    name: str = "gradient",
    description: str = "Gradient background for tests.",
    is_subtracted: bool = False,
    amplitude: float = 1.0,
) -> ChebyshevField:
    """Add a non-constant background model to a background map.

    Parameters
    ----------
    backgrounds
        Background map to add to.
    unit
        Units of the background field.
    bbox
        Bounding box the background field is defined over.
    name
        Name of this background model within the map.
    description
        Description of this background model.
    is_subtracted
        Whether this is the background already subtracted from the image these
        backgrounds belong to.
    amplitude
        Multiplier on the background level, for maps that need two models
        that render differently.

    Returns
    -------
    `.fields.ChebyshevField`
        The field added to the map.  Second order in both axes, with values
        of order ``10*amplitude*unit`` over the whole ``bbox``.
    """
    field = ChebyshevField(
        bbox,
        amplitude * np.array([[10.0, 2.0, 0.5], [1.0, 0.75, 0.0], [0.25, 0.0, 0.0]]),
        unit=unit,
    )
    backgrounds.add(name, field, description=description, is_subtracted=is_subtracted)
    return field


def make_random_sky_projection[F: Frame](
    rng: np.random.Generator, pixel_frame: F, bbox: Box
) -> SkyProjection[F]:
    """Create a test sky_projection with random parameters.

    Parameters
    ----------
    rng
        Random number generator.
    pixel_frame
        Coordinate frame for the pixel grid.
    bbox
        Bounding box for the pixel grid.

    Returns
    -------
    `.SkyProjection`
        A projection.  Guaranteed to be FITS-representable and have no FITS
        approximation attached.
    """
    header = {
        "CTYPE1": "RA---TAN",
        "CTYPE2": "DEC--TAN",
        "CRPIX1": rng.uniform(low=1, high=bbox.x.size),
        "CRPIX2": rng.uniform(low=1, high=bbox.y.size),
        "CRVAL1": rng.uniform(low=0.0, high=2 * np.pi),
        "CRVAL2": rng.uniform(low=-np.pi, high=np.pi),
        "CDELT1": (rng.uniform(low=0.18, high=0.22) * u.arcsec).to_value(u.deg),
        "CDELT2": (rng.uniform(low=0.18, high=0.22) * u.arcsec).to_value(u.deg),
        "CROTA1": rng.uniform(low=0.0, high=2 * np.pi),
    }
    fits_wcs = astropy.wcs.WCS(header)
    return SkyProjection.from_fits_wcs(
        fits_wcs, pixel_frame, pixel_bounds=bbox, x0=bbox.x.start, y0=bbox.y.start
    )
