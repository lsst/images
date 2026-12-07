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

__all__ = ("SplineField", "SplineFieldSerializationModel")

from typing import TYPE_CHECKING, Any, ClassVar, Literal, final

import astropy.units

import numpy as np

import pydantic

from scipy.interpolate import Akima1DInterpolator

from .._concrete_bounds import BoundsSerializationModel

from .._geom import Bounds, Box, Interval

from .._image import Image

from ..describe import DescribeOptions, FieldRole, Report, ReportField

from ..serialization import (
    ArchiveTree,
    ArrayReferenceModel,
    InlineArray,
    InlineArrayModel,
    InputArchive,
    InvalidParameterError,
    NumberType,
    OutputArchive,
    Unit,
)

from ._base import BaseField

if TYPE_CHECKING:
    try:
        from lsst.afw.math import BackgroundMI as LegacyBackground
    except ImportError:
        type LegacyBackground = Any  # type: ignore[no-redef]

@final
class SplineField(BaseField):

    @staticmethod
    def from_legacy_background(
        legacy_background: LegacyBackground,
        bounds: Bounds | None = None,
        unit: astropy.units.UnitBase | None = None,
    ) -> SplineField:
        """Convert from a legacy `lsst.afw.math.BackgroundMI` instance.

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

        Notes
        -----
        `SplineField.render` and the `lsst.afw` background interpolator both
        use Akima splines, but with slightly different boundary conditions.
        They should produce equivalent to single-precision round-off error
        when evaluated within the region enclosed by bin centers (i.e. where
        no extrapolation is necessary) and when there are five or more
        points to be interpolated in each row and column.
        """
        from lsst.afw.math import ApproximateControl, Interpolate

        bg_control = legacy_background.getBackgroundControl()
        approx_control = bg_control.getApproximateControl()
        stats_image = legacy_background.getStatsImage()
        # In the afw background system, "approximate" is the opposite of
        # "interpolate", but it also implied Chebyshev since that's the only
        # approximation algorithm we every implemented. All of the
        # interpolation options are similarly splines, and non-Akima splines
        # are *mostly* only used when there aren't enough control points for
        # Akima splines. Since SciPy automatically falls back to non-Akima
        # splines in those cases (or maybe they're formally a limit of Akima
        # splines, I don't know), we just always assume what we get can be
        # Akima-spline interpolated by SciPy to good enough approximation with
        # what afw would do.
        if approx_control.getStyle() != ApproximateControl.UNKNOWN:
            raise TypeError("Legacy background uses Chebyshev approximation, not splines.")
        if bg_control.getInterpStyle() == Interpolate.UNKNOWN:
            raise TypeError("Legacy background does not use spline interpolation.")
        x = legacy_background.getBinCentersX()
        y = legacy_background.getBinCentersY()
        return SplineField(
            Box.from_legacy(legacy_background.getImageBBox()) if bounds is None else bounds,
            stats_image.image.array,
            x=x,
            y=y,
            unit=unit,
        )
