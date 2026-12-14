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

__all__ = ("LegacyPointSpreadFunction", "PSFExSerializationModel", "PSFExWrapper")

from functools import cached_property
from typing import Any, ClassVar

import numpy as np
import pydantic
from tadpl import Bounds, Box, Image, serialization
from tadpl._concrete_bounds import BoundsSerializationModel
from tadpl.psfs import BadKernelError, PointSpreadFunction


class LegacyPointSpreadFunction(PointSpreadFunction):
    """A PSF model backed by a legacy `lsst.afw.detection.Psf` object.

    Parameters
    ----------
    impl
        An `lsst.afw.detection.Psf` instance.
    bounds
        The pixel-coordinate region where the model can safely be evaluated.

    Notes
    -----
    This wrapper is usable as-is on any `lsst.afw.detection.Psf` instance that
    has a spatially-constant kernel bounding box.

    Subclasses (e.g. `PSFExWrapper`) must be used for serialization.
    """

    def __init__(self, impl: Any, bounds: Bounds) -> None:
        self._impl = impl
        self._bounds = bounds

    @property
    def bounds(self) -> Bounds:
        return self._bounds

    @cached_property
    def kernel_bbox(self) -> Box:
        return Box.from_legacy(self._impl.computeBBox(self._impl.getAveragePosition()))

    def compute_kernel_image(self, *, x: float, y: float) -> Image:
        from lsst.afw.detection import InvalidPsfError
        from lsst.geom import Point2D

        try:
            result = Image.from_legacy(self._impl.computeKernelImage(Point2D(x, y)))
        except InvalidPsfError as err:
            raise BadKernelError(f"PSF model is not valid at x={x}, y={y}") from err
        if result.bbox != self.kernel_bbox:
            raise RuntimeError(
                f"{type(self._impl).__name__} has spatially-varying kernel_bbox: "
                f"{self.kernel_bbox} at {self._impl.getAveragePosition()}, "
                f"vs. {result.bbox} at {Point2D(x, y)}."
            )
        return result

    def compute_stellar_image(self, *, x: float, y: float) -> Image:
        from lsst.afw.detection import InvalidPsfError
        from lsst.geom import Point2D

        try:
            result = Image.from_legacy(self._impl.computeImage(Point2D(x, y)))
        except InvalidPsfError as err:
            raise BadKernelError(f"PSF model is not valid at x={x}, y={y}") from err
        expected = self.compute_stellar_bbox(x=x, y=y)
        if result.bbox != expected:
            raise RuntimeError(
                f"{type(self._impl).__name__} has spatially-varying dimensions: "
                f"{expected} at {self._impl.getAveragePosition()}, "
                f"vs. {result.bbox} at {Point2D(x, y)}."
            )
        return result

    @property
    def legacy_psf(self) -> Any:
        """The backing `lsst.afw.detection.Psf` object."""
        return self._impl

    @classmethod
    def from_legacy(cls, legacy_psf: Any, bounds: Bounds) -> LegacyPointSpreadFunction:
        from lsst.meas.extensions.psfex import PsfexPsf

        if isinstance(legacy_psf, PsfexPsf):
            return PSFExWrapper(legacy_psf, bounds)
        return cls(impl=legacy_psf, bounds=bounds)

    def to_legacy(self) -> Any:
        return self.legacy_psf


class PSFExWrapper(LegacyPointSpreadFunction):
    """A specialization of LegacyPointSpreadFunction for the PSFEx backend.

    Parameters
    ----------
    impl
        A `lsst.meas.extensions.psfex.PsfexPsf` instance.
    bounds
        The pixel-coordinate region where the model can safely be
        evaluated.
    """

    def __init__(self, impl: Any, bounds: Bounds) -> None:
        from lsst.meas.extensions.psfex import PsfexPsf

        if not isinstance(impl, PsfexPsf):
            raise TypeError(f"{impl!r} is not a PSFEx object.")
        super().__init__(impl, bounds)

    def serialize(self, archive: serialization.OutputArchive[Any]) -> PSFExSerializationModel:
        """Serialize the PSF to an archive.

        This method is intended to be usable as the callback function passed to
        `tadpl.serialization.OutputArchive.serialize_direct` or
        `tadpl.serialization.OutputArchive.serialize_pointer`.

        Parameters
        ----------
        archive
            Archive to write to.
        """
        data = self._impl.getSerializationData()
        shape = tuple(reversed(data.size))
        array_ref = archive.add_array(data.comp.reshape(*shape), name="parameters")
        return PSFExSerializationModel(
            average_x=data.average_x,
            average_y=data.average_y,
            pixel_step=data.pixel_step,
            group=data.group,
            degree=data.degree,
            basis=data.basis,
            coeff=data.coeff,
            parameters=array_ref,
            context=data.context,
            bounds=self.bounds.serialize(),
        )

    @staticmethod
    def _get_archive_tree_type(
        pointer_type: type[pydantic.BaseModel],
    ) -> type[PSFExSerializationModel]:
        """Return the serialization model type for this object for an archive
        type that uses the given pointer type.
        """
        return PSFExSerializationModel


class PSFExSerializationModel(serialization.ArchiveTree):
    """Serialization model for PSFEx PSFs."""

    SCHEMA_NAME: ClassVar[str] = "psfex_psf"
    SCHEMA_URL_BASE: ClassVar[str] = "https://images.lsst.io/schemas"
    SCHEMA_VERSION: ClassVar[str] = "1.0.0"
    MIN_READ_VERSION: ClassVar[int] = 1
    PUBLIC_TYPE: ClassVar[type] = PSFExWrapper

    average_x: float = pydantic.Field(
        description="Average X position of the stars used to build this PSF model."
    )

    average_y: float = pydantic.Field(
        description="Average Y position of the stars used to build this PSF model."
    )

    pixel_step: float = pydantic.Field(
        description="Size of a model pixel, as a fraction or multiple of the native pixel size."
    )

    group: list[int] = pydantic.Field(
        default_factory=lambda: [0, 0],
        exclude_if=lambda v: v == [0, 0],
        description="Number of model groups in each dimension.",
    )

    degree: list[int] = pydantic.Field(description="Polynomial degree for each model group.")

    basis: list[float] = pydantic.Field(description="Basis function values.")

    coeff: list[float] = pydantic.Field(description="Polynomial coefficients.")

    parameters: serialization.ArrayReferenceModel | serialization.InlineArrayModel = pydantic.Field(
        description="Reference to an array with the complete model parameters."
    )

    context: serialization.InlineArray = pydantic.Field(description="Internal PSFEx context array.")

    bounds: BoundsSerializationModel = pydantic.Field(description="Validity range for this PSF model.")

    model_config = pydantic.ConfigDict(ser_json_inf_nan="constants")

    def deserialize(self, archive: serialization.InputArchive[Any], **kwargs: Any) -> PSFExWrapper:
        """Deserialize the PSF from an archive.

        This method is intended to be usable as the callback function passed to
        `tadpl.serialization.InputArchive.deserialize_pointer`.

        Parameters
        ----------
        archive
            Archive to read from.
        **kwargs
            Unsupported keyword arguments are accepted only to provide
            better error messages (raising
            `~tadpl.serialization.InvalidParameterError`).
        """
        if kwargs:
            raise serialization.InvalidParameterError(
                f"Unrecognized parameters for PsfExWrapper: {set(kwargs.keys())}."
            )
        try:
            from lsst.meas.extensions.psfex import PsfexPsf, PsfexPsfSerializationData
        except ImportError:
            raise serialization.ArchiveReadError("Failed to import lsst.meas.extensions.psfex.") from None

        parameters = archive.get_array(self.parameters).astype(np.float32)
        data = PsfexPsfSerializationData()
        data.average_x = self.average_x
        data.average_y = self.average_y
        data.pixel_step = self.pixel_step
        data.group = self.group
        data.degree = self.degree
        data.basis = self.basis
        data.coeff = self.coeff
        data.size = list(reversed(parameters.shape))
        data.comp = parameters.flatten()
        data.context = self.context
        legacy_psf = PsfexPsf.fromSerializationData(data)
        return PSFExWrapper(legacy_psf, self.bounds.deserialize())
