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

"""The one place where the conversions to and from `lsst.afw` types are
added to the tadpl classes as methods.
"""

from __future__ import annotations

__all__ = ("attach",)

import functools
import inspect
import types
from collections.abc import Callable
from typing import Any

from tadpl import (
    XY,
    YX,
    Box,
    Image,
    Interval,
    Mask,
    MaskedImage,
    MaskPlane,
    Polygon,
    SkyProjection,
    Transform,
)
from tadpl.cells import CellGrid, CellIJ
from tadpl.convolution_kernels import ImageBasisConvolutionKernel
from tadpl.fields import BaseField, ChebyshevField, ProductField, SplineField, SumField
from tadpl.fits import FitsOpaqueMetadata
from tadpl.psfs import GaussianPointSpreadFunction, PiffWrapper, PointSpreadFunction

from ._cell_grid import cell_grid_from_legacy, cell_grid_to_legacy, cell_ij_from_legacy, cell_ij_to_legacy
from ._geom import (
    box_from_legacy_as,
    box_to_legacy,
    interval_from_legacy_as,
    interval_to_legacy,
    to_legacy_float_extent,
    to_legacy_float_point,
    to_legacy_int_extent,
    to_legacy_int_point,
)
from ._image import image_from_legacy, image_from_legacy_hdu_list, image_read_legacy, image_to_legacy
from ._mask import mask_from_legacy, mask_plane_read_legacy, mask_read_legacy, mask_to_legacy
from ._masked_image import (
    masked_image_from_legacy,
    masked_image_from_legacy_hdu_list,
    masked_image_read_legacy,
    masked_image_to_legacy,
)
from ._polygon import polygon_from_legacy, polygon_to_legacy
from ._transforms._sky_projection import sky_projection_from_legacy, sky_projection_to_legacy
from ._transforms._transform import transform_from_legacy, transform_to_legacy
from .convolution_kernels import kernel_from_legacy, kernel_to_legacy
from .fields._base import field_to_legacy, field_to_legacy_photo_calib, make_legacy_photo_calib
from .fields._chebyshev import (
    chebyshev_field_from_legacy,
    chebyshev_field_from_legacy_background,
    chebyshev_field_from_legacy_function2,
    chebyshev_field_to_legacy,
    chebyshev_field_to_legacy_function2,
)
from .fields._product import product_field_from_legacy, product_field_to_legacy
from .fields._spline import spline_field_from_legacy_background
from .fields._sum import sum_field_from_legacy_background
from .fits._common import extract_legacy_primary_header, get_instrumental_unit
from .psfs._base import psf_from_legacy, psf_to_legacy
from .psfs._gaussian import gaussian_psf_from_legacy, gaussian_psf_to_legacy
from .psfs._piff import piff_psf_from_legacy, piff_psf_to_legacy

_ATTACHED: set[tuple[type, str]] = set()
"""Every (class, method name) pair that `attach` has added since this module
was executed.
"""

_MARK = "_lsst_images_conversion"
"""Name of the attribute that `attach` sets on each function it adds."""


def _is_attached(attribute: object) -> bool:
    """Report whether a class attribute is one that `attach` put there.

    Parameters
    ----------
    attribute
        The attribute as it is stored on the class.

    Notes
    -----
    The mark is on the function rather than in this module because the
    tadpl classes outlive it: when this package is dropped from
    `sys.modules` and imported again, the classes still carry the methods
    that the first import attached.
    """
    return getattr(getattr(attribute, "__func__", attribute), _MARK, False)


def _as_method(function: types.FunctionType, cls: type, name: str) -> types.FunctionType:
    """Copy a function, giving the copy the name it has as a method.

    Parameters
    ----------
    function
        Function to copy.
    cls
        Class the copy is to be a method of.
    name
        Name of the method.

    Notes
    -----
    A bound method is pickled by the name of its function, which has to be
    the name of the attribute it is found under, and `help` shows that name
    too.  The function itself keeps its own name, which is the one it is
    called and pickled by as a function.
    """
    method = types.FunctionType(
        function.__code__,
        function.__globals__,
        name,
        function.__defaults__,
        function.__closure__,
    )
    method.__kwdefaults__ = function.__kwdefaults__
    functools.update_wrapper(method, function)
    # Introspection is to describe the copy, which has the same signature.
    del method.__wrapped__  # type: ignore[attr-defined]
    method.__name__ = name
    method.__qualname__ = f"{cls.__qualname__}.{name}"
    return method


def attach(cls: type, **methods: Any) -> None:
    """Add conversion methods to a class that is defined in tadpl.

    Parameters
    ----------
    cls
        Class to add the methods to.
    **methods
        The methods to add, keyed by the name each will have on the class.
        A plain function becomes an ordinary method.  Wrap the function in
        `staticmethod` or `classmethod` for the other kinds.  The class gets
        a copy of each function, named for the method.

    Raises
    ------
    TypeError
        Raised if the class, or one of its base classes, already has an
        attribute of that name which this function did not put there, or if
        the name is given for the same class twice.

    Notes
    -----
    Refusing to replace an attribute means that a method later added to tadpl
    under the same name is reported, instead of being silently hidden by the
    one from this package.  A method that this function attached to a base
    class does not count, so a subclass can be given its own version of a
    conversion that its base class also has.  Nor does a method that an
    earlier execution of this module attached to the class itself, which the
    new one replaces.
    """
    for name, method in methods.items():
        for base in cls.__mro__:
            if name not in vars(base):
                continue
            if not _is_attached(vars(base)[name]) or (base is cls and (cls, name) in _ATTACHED):
                raise TypeError(
                    f"{base.__module__}.{base.__qualname__} already has an attribute {name!r}; "
                    f"not replacing it on {cls.__qualname__} with the conversion from lsst.images."
                )
        kind = type(method) if isinstance(method, (classmethod, staticmethod)) else None
        function = _as_method(method.__func__ if kind is not None else method, cls, name)
        setattr(function, _MARK, True)
        setattr(cls, name, function if kind is None else kind(function))
        _ATTACHED.add((cls, name))


def _ignoring_class(function: Callable[..., Any]) -> classmethod[Any, Any, Any]:
    """Make a class method from a function that has no use for the class it
    is called on.

    Parameters
    ----------
    function
        Function that takes the arguments of the method, without the class.

    Notes
    -----
    The conversions made this way are class methods that return the same type
    whichever class they are called on, so the function itself is called with
    just the object to convert.
    """

    def call(cls: type, /, *args: Any, **kwargs: Any) -> Any:
        return function(*args, **kwargs)

    # The method takes the module and annotations of the function, so it has
    # to look names up where the function does for those annotations to mean
    # the same thing.
    method = types.FunctionType(
        call.__code__,
        function.__globals__,
        closure=call.__closure__,
    )
    functools.update_wrapper(method, function)
    # Introspection follows __wrapped__ to the function and then drops its
    # first parameter as if it were the class, so describe the method itself.
    del method.__wrapped__  # type: ignore[attr-defined]
    signature = inspect.signature(function)
    class_parameter = inspect.Parameter("cls", inspect.Parameter.POSITIONAL_ONLY)
    method.__signature__ = signature.replace(  # type: ignore[attr-defined]
        parameters=[class_parameter, *signature.parameters.values()]
    )
    return classmethod(method)


for _point in (XY, YX):
    attach(
        _point,
        to_legacy_int_extent=to_legacy_int_extent,
        to_legacy_int_point=to_legacy_int_point,
        to_legacy_float_extent=to_legacy_float_extent,
        to_legacy_float_point=to_legacy_float_point,
    )
attach(Interval, from_legacy=classmethod(interval_from_legacy_as), to_legacy=interval_to_legacy)
attach(Box, from_legacy=classmethod(box_from_legacy_as), to_legacy=box_to_legacy)
attach(CellIJ, from_legacy=staticmethod(cell_ij_from_legacy), to_legacy=cell_ij_to_legacy)
attach(CellGrid, from_legacy=staticmethod(cell_grid_from_legacy), to_legacy=cell_grid_to_legacy)
attach(
    Image,
    from_legacy=staticmethod(image_from_legacy),
    to_legacy=image_to_legacy,
    read_legacy=staticmethod(image_read_legacy),
    from_legacy_hdu_list=_ignoring_class(image_from_legacy_hdu_list),
)
attach(MaskPlane, read_legacy=_ignoring_class(mask_plane_read_legacy))
attach(
    Mask,
    from_legacy=staticmethod(mask_from_legacy),
    to_legacy=mask_to_legacy,
    read_legacy=staticmethod(mask_read_legacy),
)
attach(
    MaskedImage,
    from_legacy=staticmethod(masked_image_from_legacy),
    to_legacy=masked_image_to_legacy,
    read_legacy=staticmethod(masked_image_read_legacy),
    from_legacy_hdu_list=classmethod(masked_image_from_legacy_hdu_list),
)
attach(Polygon, from_legacy=staticmethod(polygon_from_legacy), to_legacy=polygon_to_legacy)
attach(Transform, from_legacy=staticmethod(transform_from_legacy), to_legacy=transform_to_legacy)
attach(
    SkyProjection,
    from_legacy=staticmethod(sky_projection_from_legacy),
    to_legacy=sky_projection_to_legacy,
)
attach(
    ImageBasisConvolutionKernel,
    from_legacy=staticmethod(kernel_from_legacy),
    to_legacy=kernel_to_legacy,
)
attach(
    BaseField,
    to_legacy=field_to_legacy,
    to_legacy_photo_calib=field_to_legacy_photo_calib,
    make_legacy_photo_calib=staticmethod(make_legacy_photo_calib),
)
attach(
    ChebyshevField,
    from_legacy=staticmethod(chebyshev_field_from_legacy),
    to_legacy=chebyshev_field_to_legacy,
    from_legacy_background=staticmethod(chebyshev_field_from_legacy_background),
    from_legacy_function2=staticmethod(chebyshev_field_from_legacy_function2),
    to_legacy_function2=chebyshev_field_to_legacy_function2,
)
attach(ProductField, from_legacy=staticmethod(product_field_from_legacy), to_legacy=product_field_to_legacy)
attach(SplineField, from_legacy_background=staticmethod(spline_field_from_legacy_background))
attach(SumField, from_legacy_background=staticmethod(sum_field_from_legacy_background))
attach(
    FitsOpaqueMetadata,
    extract_legacy_primary_header=extract_legacy_primary_header,
    get_instrumental_unit=get_instrumental_unit,
)
attach(PointSpreadFunction, from_legacy=_ignoring_class(psf_from_legacy), to_legacy=psf_to_legacy)
attach(
    GaussianPointSpreadFunction,
    from_legacy=classmethod(gaussian_psf_from_legacy),
    to_legacy=gaussian_psf_to_legacy,
)
attach(PiffWrapper, from_legacy=classmethod(piff_psf_from_legacy), to_legacy=piff_psf_to_legacy)
