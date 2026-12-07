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

__all__ = ("kernel_from_legacy", "kernel_to_legacy")

from typing import TYPE_CHECKING, Any

import numpy as np
from tadpl import Image
from tadpl.convolution_kernels import ImageBasisConvolutionKernel
from tadpl.fields import ChebyshevField

from ._image import image_to_legacy
from .fields._chebyshev import chebyshev_field_from_legacy_function2, chebyshev_field_to_legacy_function2

if TYPE_CHECKING:
    try:
        from lsst.afw.math import LinearCombinationKernel as LegacyLinearCombinationKernel
    except ImportError:
        type LegacyLinearCombinationKernel = Any  # type: ignore[no-redef]


def kernel_from_legacy(legacy_kernel: LegacyLinearCombinationKernel) -> ImageBasisConvolutionKernel:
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
        legacy_image_view = image_to_legacy(Image(basis[n, :, :], dtype=np.float64))
        basis_kernel.computeImage(legacy_image_view, doNormalize=False)
    spatial = [chebyshev_field_from_legacy_function2(f) for f in legacy_kernel.getSpatialFunctionList()]
    return ImageBasisConvolutionKernel(basis=basis, spatial=spatial, center_y=center.y, center_x=center.x)


def kernel_to_legacy(
    self: ImageBasisConvolutionKernel,
) -> LegacyLinearCombinationKernel:  # numpydoc ignore=PR01
    """Convert to a legacy `lsst.afw.math.LinearCombinationKernel`.

    This only works if all spatial variation is handled by
    `tadpl.fields.ChebyshevField`.
    """
    from lsst.afw.math import FixedKernel as LegacyFixedKernel
    from lsst.afw.math import LinearCombinationKernel as LegacyLinearCombinationKernel
    from lsst.geom import Point2I as LegacyPoint2I

    basis_kernels = []
    spatial_functions = []
    legacy_center = LegacyPoint2I(-self._kernel_bbox.x.min, -self._kernel_bbox.y.min)
    for image, field in self:
        legacy_image = image_to_legacy(image)
        legacy_image.setXY0(LegacyPoint2I())
        basis_kernel = LegacyFixedKernel(legacy_image)
        basis_kernel.setCtr(legacy_center)
        basis_kernels.append(basis_kernel)
        if not isinstance(field, ChebyshevField):
            raise ValueError("Only Chebyshev spatial variation can be converted.")
        spatial_functions.append(chebyshev_field_to_legacy_function2(field))
    result = LegacyLinearCombinationKernel(basis_kernels, spatial_functions)
    result.setCtr(legacy_center)
    return result
