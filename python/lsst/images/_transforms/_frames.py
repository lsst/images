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
    "ICRS",
    "DetectorFrame",
    "FieldAngleFrame",
    "FocalPlaneFrame",
    "Frame",
    "GeneralFrame",
    "SerializableFrame",
    "SkyFrame",
    "TractFrame",
)

import enum
from typing import Annotated, Literal, Protocol, final

import astropy.units as u
import numpy as np
import pydantic

from .._geom import Box
from ..describe import DescribableMixin, DescribeOptions, FieldRole, Report, ReportField
from ..serialization import Unit
from ..utils import is_none


def _frame_report(frame: pydantic.BaseModel) -> Report:
    """Return a `Report` describing a pydantic frame model.

    Parameters
    ----------
    frame
        A frozen pydantic model representing a coordinate frame.
    """
    # These are the model's own fields, so they are constructor arguments even
    # though pydantic's repr, not the report, is what currently renders them.
    fields = [
        ReportField(label=name, value=getattr(frame, name), role=FieldRole.ARG)
        for name in type(frame).model_fields
    ]
    return Report(type_name=type(frame).__name__, fields=fields)


class Frame(Protocol):
    """A description of a coordinate system."""

    @property
    def unit(self) -> u.UnitBase:
        """Units of the coordinates in this frame
        (`astropy.units.UnitBase`).
        """
        ...

    def standardize_x[T: float | np.ndarray](self, x: T) -> T:
        """Coerce ``x`` coordinates into their standard range.

        Parameters
        ----------
        x
            ``x`` coordinate values to standardize.
        """
        ...

    def standardize_y[T: float | np.ndarray](self, y: T) -> T:
        """Coerce ``y`` coordinates into their standard range.

        Parameters
        ----------
        y
            ``y`` coordinate values to standardize.
        """
        ...

    def serialize(self) -> SerializableFrame:
        """Return a Pydantic-serializable version of this Frame.

        Notes
        -----
        The returned object must support direct nesting with Pydantic models
        and have a ``deserialize`` method (taking no arguments) that converts
        back to this `Frame` type.  It is common for `serialize` and
        ``deserialize`` to just return ``self``, when the frame object is
        natively serializable.
        """
        ...

    @property
    def _ast_ident(self) -> str:
        """String to use as the 'Ident' attribute of an AST Frame."""
        ...


@final
class DetectorFrame(pydantic.BaseModel, DescribableMixin, frozen=True):
    """A coordinate frame for a particular detector's pixels.

    Notes
    -----
    This frame is only used for post-assembly images (i.e. not those with
    overscan regions still present).
    """

    instrument: str = pydantic.Field(description="Name of the instrument.")
    visit: int | None = pydantic.Field(
        default=None,
        description=(
            "ID of the visit.  May be unset in contexts where there "
            "is no visit or only a single relevant visit."
        ),
        exclude_if=is_none,
    )
    detector: int = pydantic.Field(description="ID of the detector.")
    bbox: Box = pydantic.Field(description="Bounding box of the detector.")
    frame_type: Literal["DETECTOR"] = pydantic.Field(
        default="DETECTOR", description="Discriminator for the frame type."
    )

    @property
    def unit(self) -> u.UnitBase:
        """Units of the coordinates in this frame
        (`astropy.units.UnitBase`).
        """
        return u.pix

    def __str__(self) -> str:
        return f"{self.instrument} detector {self.detector}"

    def standardize_x[T: float | np.ndarray](self, x: T) -> T:
        """Coerce ``x`` coordinates into their standard range.

        Parameters
        ----------
        x
            ``x`` coordinate values to standardize.
        """
        return x

    def standardize_y[T: float | np.ndarray](self, y: T) -> T:
        """Coerce ``y`` coordinates into their standard range.

        Parameters
        ----------
        y
            ``y`` coordinate values to standardize.
        """
        return y

    def _describe(self, options: DescribeOptions = DescribeOptions(), /) -> Report:
        """Return a `Report` describing this detector frame.

        Parameters
        ----------
        options : `DescribeOptions`, optional
            Unused; accepted for interface compatibility.
        """
        return _frame_report(self)

    def serialize(self) -> DetectorFrame:
        """Return a Pydantic-serializable version of this Frame."""
        return self

    def deserialize(self) -> DetectorFrame:
        """Convert a serialized frame to an in-memory one."""
        return self

    @property
    def _ast_ident(self) -> str:
        return f"{_camera_ast_ident(self.instrument, self.visit)}/DETECTOR_{self.detector:03d}"


@final
class FocalPlaneFrame(pydantic.BaseModel, DescribableMixin, frozen=True):
    """A Euclidean coordinate frame for the focal plane of a camera."""

    instrument: str = pydantic.Field(description="Name of the instrument.")
    visit: int | None = pydantic.Field(
        default=None,
        description=(
            "ID of the visit.  May be unset in contexts where there "
            "is no visit or only a relevant single visit."
        ),
        exclude_if=is_none,
    )
    unit: Unit = pydantic.Field(description="Units of the coordinates in this frame.")

    frame_type: Literal["FOCAL_PLANE"] = pydantic.Field(
        default="FOCAL_PLANE", description="Discriminator for the frame type."
    )

    def __str__(self) -> str:
        return f"{self.instrument} focal plane"

    def standardize_x[T: float | np.ndarray](self, x: T) -> T:
        """Coerce ``x`` coordinates into their standard range.

        Parameters
        ----------
        x
            Coordinates to standardize.
        """
        return x

    def standardize_y[T: float | np.ndarray](self, y: T) -> T:
        """Coerce ``y`` coordinates into their standard range.

        Parameters
        ----------
        y
            Coordinates to standardize.
        """
        return y

    def _describe(self, options: DescribeOptions = DescribeOptions(), /) -> Report:
        """Return a `Report` describing this focal plane frame.

        Parameters
        ----------
        options : `DescribeOptions`, optional
            Unused; accepted for interface compatibility.
        """
        return _frame_report(self)

    def serialize(self) -> FocalPlaneFrame:
        """Return a Pydantic-serializable version of this Frame."""
        return self

    def deserialize(self) -> FocalPlaneFrame:
        """Convert a serialized frame to an in-memory one."""
        return self

    @property
    def _ast_ident(self) -> str:
        return f"{_camera_ast_ident(self.instrument, self.visit)}/FOCAL_PLANE"


@final
class FieldAngleFrame(pydantic.BaseModel, DescribableMixin, frozen=True):
    """An angular coordinate frame that maps a camera onto the sky about its
    boresight.

    Notes
    -----
    The transform between a `FocalPlaneFrame` and a `FieldAngleFrame` includes
    optical distortions but no rotation.  It may include a parity flip.
    """

    instrument: str = pydantic.Field(description="Name of the instrument.")
    visit: int | None = pydantic.Field(
        default=None,
        description=(
            "ID of the visit.  May be unset in contexts where there "
            "is no visit or only a relevant single visit."
        ),
        exclude_if=is_none,
    )
    frame_type: Literal["FIELD_ANGLE"] = pydantic.Field(
        default="FIELD_ANGLE", description="Discriminator for the frame type."
    )

    @property
    def unit(self) -> u.UnitBase:
        """Units of the coordinates in this frame
        (`astropy.units.UnitBase`).
        """
        return u.rad

    def __str__(self) -> str:
        return f"{self.instrument} field angle"

    def standardize_x[T: float | np.ndarray](self, x: T) -> T:
        """Coerce ``x`` coordinates into their standard range.

        Parameters
        ----------
        x
            Coordinates to standardize.
        """
        return _wrap_symmetric(x)

    def standardize_y[T: float | np.ndarray](self, y: T) -> T:
        """Coerce ``y`` coordinates into their standard range.

        Parameters
        ----------
        y
            Coordinates to standardize.
        """
        return _wrap_symmetric(y)

    def _describe(self, options: DescribeOptions = DescribeOptions(), /) -> Report:
        """Return a `Report` describing this field angle frame.

        Parameters
        ----------
        options : `DescribeOptions`, optional
            Unused; accepted for interface compatibility.
        """
        return _frame_report(self)

    def serialize(self) -> FieldAngleFrame:
        """Return a Pydantic-serializable version of this Frame."""
        return self

    def deserialize(self) -> FieldAngleFrame:
        """Convert a serialized frame to an in-memory one."""
        return self

    @property
    def _ast_ident(self) -> str:
        return f"{_camera_ast_ident(self.instrument, self.visit)}/FIELD_ANGLE"


@final
class TractFrame(pydantic.BaseModel, DescribableMixin, frozen=True):
    """The pixel coordinates of a tract: a region on the sky used for
    coaddition, defined by a 'skymap' and split into 'patches' that share
    a common pixel grid.
    """

    skymap: str = pydantic.Field(description="Name of the skymap.")
    tract: int = pydantic.Field(description="ID of the tract within its skymap.")
    bbox: Box = pydantic.Field(description="Bounding box of the full tract.")
    frame_type: Literal["TRACT"] = pydantic.Field(
        default="TRACT", description="Discriminator for the frame type."
    )

    @property
    def unit(self) -> u.UnitBase:
        """Units of the coordinates in this frame
        (`astropy.units.UnitBase`).
        """
        return u.pix

    def __str__(self) -> str:
        """Return a short human-readable name for this frame."""
        return f"{self.skymap}[{self.tract}]"

    def standardize_x[T: float | np.ndarray](self, x: T) -> T:
        """Coerce ``x`` coordinates into their standard range.

        Parameters
        ----------
        x
            Coordinates to standardize.
        """
        return x

    def standardize_y[T: float | np.ndarray](self, y: T) -> T:
        """Coerce ``y`` coordinates into their standard range.

        Parameters
        ----------
        y
            Coordinates to standardize.
        """
        return y

    def _describe(self, options: DescribeOptions = DescribeOptions(), /) -> Report:
        """Return a `Report` describing this tract frame.

        Parameters
        ----------
        options : `DescribeOptions`, optional
            Unused; accepted for interface compatibility.
        """
        return _frame_report(self)

    def serialize(self) -> TractFrame:
        """Return a Pydantic-serializable version of this Frame."""
        return self

    def deserialize(self) -> TractFrame:
        """Convert a serialized frame to an in-memory one."""
        return self

    @property
    def _ast_ident(self) -> str:
        return f"{self.skymap}@{self.tract}"


@final
class GeneralFrame(pydantic.BaseModel, DescribableMixin, frozen=True):
    """An arbitrary Euclidean coordinate system."""

    unit: Unit = pydantic.Field(description="Units of the coordinates in this frame.")

    frame_type: Literal["GENERAL"] = pydantic.Field(
        default="GENERAL", description="Discriminator for the frame type."
    )

    def __str__(self) -> str:
        return "general coordinates"

    def standardize_x[T: float | np.ndarray](self, x: T) -> T:
        """Coerce ``x`` coordinates into their standard range.

        Parameters
        ----------
        x
            Coordinates to standardize.
        """
        return x

    def standardize_y[T: float | np.ndarray](self, y: T) -> T:
        """Coerce ``y`` coordinates into their standard range.

        Parameters
        ----------
        y
            Coordinates to standardize.
        """
        return y

    def _describe(self, options: DescribeOptions = DescribeOptions(), /) -> Report:
        """Return a `Report` describing this general frame.

        Parameters
        ----------
        options : `DescribeOptions`, optional
            Unused; accepted for interface compatibility.
        """
        return _frame_report(self)

    def serialize(self) -> GeneralFrame:
        """Return a Pydantic-serializable version of this Frame."""
        return self

    def deserialize(self) -> GeneralFrame:
        """Convert a serialized frame to an in-memory one."""
        return self

    @property
    def _ast_ident(self) -> str:
        return "GENERAL"


class SkyFrame(enum.StrEnum):
    """The special frame that represents the sky, in ICRS coordinates."""

    ICRS = "ICRS"

    @property
    def unit(self) -> u.UnitBase:
        """Units of the coordinates in this frame
        (`astropy.units.UnitBase`).
        """
        return u.rad

    def standardize_x[T: float | np.ndarray](self, x: T) -> T:
        """Coerce ``x`` coordinates into their standard range.

        Parameters
        ----------
        x
            Coordinates to standardize.
        """
        return _wrap_positive(x)

    def standardize_y[T: float | np.ndarray](self, y: T) -> T:
        """Coerce ``y`` coordinates into their standard range.

        Parameters
        ----------
        y
            Coordinates to standardize.
        """
        return _wrap_symmetric(y)

    def serialize(self) -> SkyFrame:
        """Return a Pydantic-serializable version of this Frame."""
        return self

    def deserialize(self) -> SkyFrame:
        """Convert a serialized frame to an in-memory one."""
        return self

    @property
    def _ast_ident(self) -> str:
        return self.value


ICRS = SkyFrame.ICRS


type SerializableFrame = (
    SkyFrame
    | Annotated[
        DetectorFrame | TractFrame | FocalPlaneFrame | FieldAngleFrame | GeneralFrame,
        pydantic.Field(discriminator="frame_type"),
    ]
)


_TWOPI: float = np.pi * 2


def _camera_ast_ident(instrument: str, visit: int | None) -> str:
    return f"{instrument}@{visit}" if visit is not None else instrument


def _wrap_positive[T: float | np.ndarray](a: T) -> T:
    return a % _TWOPI  # type: ignore[return-value]


def _wrap_symmetric[T: float | np.ndarray](a: T) -> T:
    return (a + np.pi) % _TWOPI - np.pi  # type: ignore[return-value]
