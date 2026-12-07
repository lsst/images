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

__all__ = ("ChebyshevField", "ChebyshevFieldSerializationModel")

from collections.abc import Iterator

from typing import TYPE_CHECKING, Any, ClassVar, Literal, final

import astropy.units

import numpy as np

import pydantic

from .._concrete_bounds import BoundsSerializationModel

from .._geom import YX, Bounds, Box

from .._image import Image

from ..describe import DescribeOptions, FieldRole, Report, ReportField

from ..serialization import ArchiveTree, InlineArray, InputArchive, InvalidParameterError, OutputArchive, Unit

from ._base import BaseField

if TYPE_CHECKING:
    try:
        from lsst.afw.math import BackgroundMI as LegacyBackground
        from lsst.afw.math import Chebyshev1Function2D as LegacyChebyshev1Function2D
        from lsst.afw.math import ChebyshevBoundedField as LegacyChebyshevBoundedField
    except ImportError:
        type LegacyBackground = Any  # type: ignore[no-redef]
        type LegacyChebyshevBoundedField = Any  # type: ignore[no-redef]
        type LegacyChebyshev1Function2D = Any  # type: ignore[no-redef]

@final
class ChebyshevField(BaseField):

    @staticmethod
    def from_legacy(
        legacy: LegacyChebyshevBoundedField,
        unit: astropy.units.UnitBase | None = None,
        bounds: Bounds | None = None,
    ) -> ChebyshevField:
        """Convert from a legacy `lsst.afw.math.ChebyshevBoundedField`.

        Parameters
        ----------
        legacy
            Legacy field to convert.
        unit
            The units of the returned field (`lsst.afw.math.BoundedField`
            objects do not know their units).
        bounds
            The bounds of the returned field, if they should be different from
            the bounding box of ``legacy``.
        """
        bbox = Box.from_legacy(legacy.getBBox())
        if bounds is not None:
            if bounds.bbox != bbox:
                raise ValueError(
                    "Custom bounds when converting a ChebyshevBoundedField must not change the bbox."
                )
        else:
            bounds = bbox
        return ChebyshevField(bounds=bounds, coefficients=legacy.getCoefficients(), unit=unit)

    def to_legacy(self) -> LegacyChebyshevBoundedField:
        """Convert to a legacy `lsst.afw.math.ChebyshevBoundedField`."""
        from lsst.afw.math import ChebyshevBoundedField as LegacyChebyshevBoundedField

        return LegacyChebyshevBoundedField(self.bounds.bbox.to_legacy(), self.coefficients)

    @staticmethod
    def from_legacy_background(
        legacy_background: LegacyBackground,
        bounds: Bounds | None = None,
        unit: astropy.units.UnitBase | None = None,
    ) -> ChebyshevField:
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
        """
        from lsst.afw.math import ApproximateControl

        approx_control = legacy_background.getBackgroundControl().getApproximateControl()
        stats_image = legacy_background.getStatsImage()
        if approx_control.getStyle() != ApproximateControl.CHEBYSHEV:
            raise TypeError("Legacy background does not use Chebyshev approximation.")
        if approx_control.getWeighting():
            weight = stats_image.variance.array ** (-0.5)
        else:
            weight = None
        x = legacy_background.getBinCentersX()
        y = legacy_background.getBinCentersY()
        bbox = Box.from_legacy(legacy_background.getImageBBox())
        if bounds is not None:
            if bounds.bbox != bbox:
                raise ValueError(
                    "Custom bounds when converting a Chebyshev background must not change the bbox."
                )
        else:
            bounds = bbox
        return ChebyshevField.fit(
            bounds,
            stats_image.image.array,
            x=x,
            y=y,
            x_order=approx_control.getOrderX(),
            y_order=approx_control.getOrderY(),
            weight=weight,
            unit=unit,
        )

    @staticmethod
    def from_legacy_function2(
        legacy_function2: LegacyChebyshev1Function2D,
        bounds: Bounds | None = None,
        unit: astropy.units.Unit | None = None,
    ) -> ChebyshevField:
        """Convert from a legacy `lsst.afw.math.Chebyshev1Function2D`.

        Parameters
        ----------
        legacy_function2
            Legacy function object to convert.
        bounds
            The bounds of the returned field, if they should be different from
            the bounding box of ``legacy_background``.
        unit
            The units of the returned field.
        """
        xy_range = legacy_function2.getXYRange()
        bbox = Box.factory[
            _require_int(xy_range.y.min + 0.5) : _require_int(xy_range.y.max + 0.5),
            _require_int(xy_range.x.min + 0.5) : _require_int(xy_range.x.max + 0.5),
        ]
        if bounds is not None:
            if bounds.bbox != bbox:
                raise ValueError(
                    "Custom bounds when converting a Chebyshev background must not change the bbox."
                )
        else:
            bounds = bbox
        order = legacy_function2.getOrder()
        coefficients = np.zeros((order + 1, order + 1), dtype=np.float64)
        for i, pq in ChebyshevField._legacy_function2_indices(order):
            coefficients[pq.y, pq.x] = legacy_function2.getParameter(i)
        return ChebyshevField(bbox, coefficients, unit=unit)

    def to_legacy_function2(self) -> LegacyChebyshev1Function2D:
        """Convert to a legacy `lsst.afw.math.Chebyshev1Function2D`."""
        from lsst.afw.math import Chebyshev1Function2D as LegacyChebyshev1Function2D
        from lsst.geom import Box2D as LegacyBox2D

        order = max(self.y_order, self.x_order)
        result = LegacyChebyshev1Function2D(order, LegacyBox2D(self.bounds.bbox.to_legacy()))
        for i, pq in self._legacy_function2_indices(order):
            result.setParameter(
                i,
                (
                    self._coefficients[pq.y, pq.x]
                    if pq.y < self._coefficients.shape[0] and pq.x < self._coefficients.shape[1]
                    else 0.0
                ),
            )
        return result

    @staticmethod
    def _legacy_function2_indices(order: int) -> Iterator[tuple[int, YX[int]]]:
        i = 0
        for n in range(order + 1):
            for p in range(0, n + 1):
                q = n - p
                yield i, YX(y=p, x=q)
                i += 1

def _require_int(v: float) -> int:
    if (z := int(v)) == v:
        return z
    raise ValueError("Legacy Chebyshev1Function2 XY range must be at half-integer positions.")
