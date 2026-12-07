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
    "ConvolutionKernel",
    "ConvolutionKernelSerializationModel",
    "ImageBasisConvolutionKernel",
    "ImageBasisConvolutionKernelSerializationModel",
)

from abc import ABC, abstractmethod

from collections.abc import Iterable, Iterator, Sequence

from typing import TYPE_CHECKING, Any, ClassVar, Literal

import numpy as np

import pydantic

from ._geom import YX, Bounds, Box

from ._image import Image

from .describe import DescribableMixin, DescribeOptions, FieldRole, Report, ReportField

from .fields import ChebyshevField, Field, FieldSerializationModel

from .serialization import (
    ArchiveTree,
    ArrayReferenceModel,
    InlineArrayModel,
    InputArchive,
    InvalidParameterError,
    OutputArchive,
)

if TYPE_CHECKING:
    try:
        from lsst.afw.math import LinearCombinationKernel as LegacyLinearCombinationKernel
    except ImportError:
        type LegacyLinearCombinationKernel = Any  # type: ignore[no-redef]

class ImageBasisConvolutionKernel(ConvolutionKernel):

    @staticmethod
    def from_legacy(legacy_kernel: LegacyLinearCombinationKernel) -> ImageBasisConvolutionKernel:
        """Convert from a legacy `lsst.afw.math.LinearCombinationKernel`.

        Parameters
        ----------
        legacy_kernel
            The kernel to convert.  Must use Chebyshev polynomials for its
            spatial variation and `lsst.afw.math.FixedKernel` objects with a
            consistent shape and center for its basis functions.
        """
        from lsst.afw.math import FixedKernel as LegacyFixedKernel
        from lsst.afw.math import LinearCombinationKernel as LegacyLinearCombinationKernel

        if not isinstance(legacy_kernel, LegacyLinearCombinationKernel):
            raise TypeError(
                f"Cannot convert {type(legacy_kernel).__name__} instance to an ImageBasisConvolutionKernel."
            )
        dimensions = legacy_kernel.getDimensions()
        center = legacy_kernel.getCtr()
        basis = np.zeros((legacy_kernel.getNBasisKernels(), dimensions.y, dimensions.x), dtype=np.float64)
        for n, basis_kernel in enumerate(legacy_kernel.getKernelList()):
            if basis_kernel.getDimensions() != dimensions:
                raise ValueError("Cannot convert LinearCombinationKernel with different-size basis kernels.")
            if basis_kernel.getCtr() != center:
                raise ValueError(
                    "Cannot convert LinearCombinationKernel with differently-centered basis kernels."
                )
            if not isinstance(basis_kernel, LegacyFixedKernel):
                raise ValueError("Cannot convert LinearCombinationKernel with non-fixed basis kernels.")
            legacy_image_view = Image(basis[n, :, :], dtype=np.float64).to_legacy()
            basis_kernel.computeImage(legacy_image_view, doNormalize=False)
        spatial = [ChebyshevField.from_legacy_function2(f) for f in legacy_kernel.getSpatialFunctionList()]
        return ImageBasisConvolutionKernel(basis=basis, spatial=spatial, center_y=center.y, center_x=center.x)

    def to_legacy(self) -> LegacyLinearCombinationKernel:
        """Convert to a legacy `lsst.afw.math.LinearCombinationKernel`.

        This only works if all spatial variation is handled by
        `lsst.images.ChebyshevField`.
        """
        from lsst.afw.math import FixedKernel as LegacyFixedKernel
        from lsst.afw.math import LinearCombinationKernel as LegacyLinearCombinationKernel
        from lsst.geom import Point2I as LegacyPoint2I

        basis_kernels = []
        spatial_functions = []
        legacy_center = LegacyPoint2I(-self._kernel_bbox.x.min, -self._kernel_bbox.y.min)
        for image, field in self:
            legacy_image = image.to_legacy()
            legacy_image.setXY0(LegacyPoint2I())
            basis_kernel = LegacyFixedKernel(legacy_image)
            basis_kernel.setCtr(legacy_center)
            basis_kernels.append(basis_kernel)
            if not isinstance(field, ChebyshevField):
                raise ValueError("Only Chebyshev spatial variation can be converted.")
            spatial_functions.append(field.to_legacy_function2())
        result = LegacyLinearCombinationKernel(basis_kernels, spatial_functions)
        result.setCtr(legacy_center)
        return result
