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

__all__ = ("SkyProjection", "SkyProjectionAstropyView", "SkyProjectionSerializationModel")

import functools

import itertools

import statistics

from collections.abc import Collection

from typing import TYPE_CHECKING, Any, ClassVar, Self, TypeVar, assert_type, cast, final, overload

import astropy.units as u

import astropy.wcs

import numpy as np

import numpy.typing as npt

import pydantic

from astropy.coordinates import ICRS, Latitude, Longitude, SkyCoord

from astropy.wcs.wcsapi import BaseLowLevelWCS, HighLevelWCSMixin

from .._geom import XY, YX, Bounds, Box

from ..describe import DescribableMixin, DescribeOptions, FieldRole, Report, ReportField, ReportTable

from ..serialization import ArchiveTree, InputArchive, InvalidParameterError, OutputArchive

from ..utils import is_none

from . import _ast as astshim

from ._frames import Frame, SkyFrame

from ._transform import Transform, TransformSerializationModel, _ast_apply

if TYPE_CHECKING:
    try:
        from lsst.afw.geom import SkyWcs as LegacySkyWcs
    except ImportError:
        type LegacySkyWcs = Any  # type: ignore[no-redef]

@final
class SkyProjection[F: Frame](DescribableMixin):

    @staticmethod
    def from_legacy(
        sky_wcs: LegacySkyWcs, pixel_frame: F, pixel_bounds: Bounds | None = None
    ) -> SkyProjection[F]:
        """Construct a transform from a legacy `lsst.afw.geom.SkyWcs`.

        Parameters
        ----------
        sky_wcs : `lsst.afw.geom.SkyWcs`
            Legacy WCS object.
        pixel_frame
            Coordinate frame for the pixel grid.
        pixel_bounds
            The region that bounds valid pixels for this transform.
        """
        fits_approximation: Transform[F, SkyFrame] | None = None
        if (legacy_fits_approximation := sky_wcs.getFitsApproximation()) is not None:
            fits_approximation = Transform(
                pixel_frame,
                SkyFrame.ICRS,
                legacy_fits_approximation.getFrameDict(),
                pixel_bounds,
            )
        return SkyProjection(
            Transform(pixel_frame, SkyFrame.ICRS, sky_wcs.getFrameDict(), pixel_bounds),
            fits_approximation=fits_approximation,
        )

    def to_legacy(self) -> LegacySkyWcs:
        """Convert to a legacy `lsst.afw.geom.SkyWcs` instance."""
        from lsst.afw.geom import SkyWcs as LegacySkyWcs

        try:
            ast_mapping = astshim.FrameDict(self._pixel_to_sky._ast_mapping)
        except TypeError as err:
            err.add_note(
                "Only Projections created by from_legacy and from_fits_wcs "
                "are guaranteed to be convertible to SkyWcs."
            )
            raise
        # SkyWcs requires the pixel frame's domain to be PIXELS, while AST
        # (and hence NDF and from_fits_wcs) uses PIXEL, so rename it in the
        # FrameDict (a deep copy, so this projection itself is unchanged).
        if ast_mapping.hasDomain("PIXEL") and not ast_mapping.hasDomain("PIXELS"):
            saved_current = ast_mapping.current
            ast_mapping.setCurrent("PIXEL")
            ast_mapping.setDomain("PIXELS")
            ast_mapping.current = saved_current
        legacy_wcs = LegacySkyWcs(ast_mapping)
        if self.fits_approximation is not None:
            legacy_wcs = legacy_wcs.copyWithFitsApproximation(self.fits_approximation.to_legacy())
        return legacy_wcs

if TYPE_CHECKING:

    def _test_types() -> None:
        sp = cast(SkyProjection, None)
        sky = cast(SkyCoord, None)

        # sky_to_pixel returns XY[Any] so that callers need no cast regardless
        # of whether sky is scalar or array-shaped.
        assert_type(sp.sky_to_pixel(sky), XY[Any])
