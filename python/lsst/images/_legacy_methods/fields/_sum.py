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

__all__ = ("SumField", "SumFieldSerializationModel")

from collections.abc import Iterable

from typing import TYPE_CHECKING, Any, ClassVar, Literal, final

import astropy.units

import numpy as np

import pydantic

from .._geom import Bounds, Box

from .._image import Image

from ..describe import DescribeOptions, FieldRole, Report, ReportField

from ..serialization import ArchiveTree, InputArchive, InvalidParameterError, OutputArchive

from ._base import BaseField

if TYPE_CHECKING:
    try:
        from lsst.afw.math import BackgroundList as LegacyBackgroundList
    except ImportError:
        type LegacyBackgroundList = Any  # type: ignore[no-redef]

    from ._concrete import Field, FieldSerializationModel

@final
class SumField(BaseField):

    @staticmethod
    def from_legacy_background(
        legacy_background: LegacyBackgroundList,
        bounds: Bounds | None = None,
        unit: astropy.units.UnitBase | None = None,
    ) -> SumField:
        """Convert from a legacy `lsst.afw.math.BackgroundList` instance.

        Parameters
        ----------
        legacy_background
            Legacy background object to convert.
        bounds
            The bounds of the returned field, if they should be different from
            the bounding box of ``legacy_background``.
        unit
            The units of the returned field (`lsst.afw.math.BackgroundList`
            objects do not know their units).
        """
        from ._concrete import field_from_legacy_background

        return SumField(
            [field_from_legacy_background(b, bounds=bounds, unit=unit) for b, *_ in legacy_background]
        )
