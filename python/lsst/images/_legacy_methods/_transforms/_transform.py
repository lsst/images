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
    "Transform",
    "TransformCompositionError",
    "TransformSerializationModel",
)

import enum

import textwrap

from collections.abc import Iterable

from typing import TYPE_CHECKING, Any, ClassVar, TypeVar, assert_type, cast, final, overload

import astropy.io.fits.header

import astropy.units as u

import numpy as np

import numpy.typing as npt

import pydantic

from .._concrete_bounds import BoundsSerializationModel

from .._geom import XY, YX, Bounds, Box

from ..describe import DescribableMixin, DescribeOptions, FieldRole, Report, ReportField

from ..serialization import ArchiveReadError, ArchiveTree, InputArchive, InvalidParameterError, OutputArchive

from . import _ast as astshim

from ._frames import Frame, SerializableFrame, SkyFrame

if TYPE_CHECKING:
    try:
        from lsst.afw.geom import TransformPoint2ToPoint2 as LegacyTransform
    except ImportError:
        type LegacyTransform = Any  # type: ignore[no-redef]

@final
class Transform[I: Frame, O: Frame](DescribableMixin):

    @staticmethod
    def from_legacy(
        legacy: LegacyTransform,
        in_frame: I,
        out_frame: O,
        in_bounds: Bounds | None = None,
        out_bounds: Bounds | None = None,
    ) -> Transform[I, O]:
        """Construct a transform from a legacy `lsst.afw.geom.Transform`.

        Parameters
        ----------
        legacy : `lsst.afw.geom.Transform`
            Legacy transform object.
        in_frame
            Coordinate frame for input points to the forward transform.
        out_frame
            Coordinate frame for output points from the forward transform.
        in_bounds
            The region that bounds valid input points.
        out_bounds
            The region that bounds valid output points.
        """
        return Transform(
            in_frame,
            out_frame,
            legacy.getMapping(),
            in_bounds=in_bounds,
            out_bounds=out_bounds,
        )

    def to_legacy(self) -> LegacyTransform:
        """Convert to a legacy `lsst.afw.geom.TransformPoint2ToPoint2`
        instance.
        """
        from lsst.afw.geom import TransformPoint2ToPoint2 as LegacyTransform

        return LegacyTransform(self._ast_mapping, False)

if TYPE_CHECKING:

    def _test_types() -> None:
        t = cast(Transform, None)
        arr = np.zeros(3)

        # Scalar inputs → XY[float]
        assert_type(t.apply_forward(x=1.0, y=2.0), XY[float])
        assert_type(t.apply_inverse(x=1.0, y=2.0), XY[float])

        # Array inputs → XY[np.ndarray]
        assert_type(t.apply_forward(x=arr, y=arr), XY[np.ndarray])
        assert_type(t.apply_inverse(x=arr, y=arr), XY[np.ndarray])

        # Array-like (list) inputs → XY[np.ndarray]
        assert_type(t.apply_forward(x=[1.0, 2.0], y=[3.0, 4.0]), XY[np.ndarray])
        assert_type(t.apply_inverse(x=[1.0, 2.0], y=[3.0, 4.0]), XY[np.ndarray])
