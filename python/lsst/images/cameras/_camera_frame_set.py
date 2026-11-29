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

__all__ = ("CameraFrameSet", "CameraFrameSetSerializationModel")

from typing import Any, ClassVar

import astropy.units as u
import pydantic
from tadpl import Bounds, Box, FrameLookupError, FrameSet, Transform
from tadpl._transforms import _ast as astshim
from tadpl._transforms import _frames
from tadpl.describe import DescribeOptions, FieldRole, Report, ReportField
from tadpl.serialization import ArchiveTree, InputArchive, InvalidParameterError, OutputArchive


class CameraFrameSet(FrameSet):
    """A `~tadpl.FrameSet` that manages the coordinate systems of a camera.

    The `CameraFrameSet` class constructor is considered a private
    implementation detail.  At present, instances can only be obtained by
    loading them from storage (via
    `~CameraFrameSetSerializationModel.deserialize`) or converting a legacy
    `lsst.afw.cameraGeom` object (`from_legacy`).

    Parameters
    ----------
    instrument
        Short (butler dimension) name of the instrument.
    ast
        AST frame set describing the camera's coordinate systems.
    """

    # This constructor is kept private while we support both the astshim
    # and starlink-pyast AST wrappers.  For now:
    # 'instrument': the short (butler dimension) name.
    # 'ast': an astshim.FrameSet as returned by
    #        lsst.afw.cameraGeom.TransformMap.makeFrameSet.
    #        Should have frames with Ident values FOCAL_PLANE, FIELD_ANGLE
    #        and DETECTOR_${ID}, and the focal plane frame must know its
    #        units.
    def __init__(self, instrument: str, ast: astshim.FrameSet) -> None:
        self._ast = ast
        self._focal_plane_frame_id: int = 0
        self._field_angle_frame_id: int = 0
        self._detector_frame_ids: dict[int, int] = {}
        for frame_id in range(1, self._ast.nFrame + 1):
            ast_frame = self._ast.getFrame(frame_id, copy=False)
            match ast_frame.ident:
                case "FOCAL_PLANE":
                    self._focal_plane_frame_id = frame_id
                case "FIELD_ANGLE":
                    self._field_angle_frame_id = frame_id
                case str(s) if s.startswith("DETECTOR_"):
                    detector_id = int(s.removeprefix("DETECTOR_"))
                    self._detector_frame_ids[detector_id] = frame_id
                case _:
                    raise ValueError(f"Unexpected frame in camera AST FrameSet:\n{ast_frame.show()}.")
        if self._focal_plane_frame_id == 0:
            raise ValueError("No FOCAL_PLANE frame in camera AST FrameSet.")
        self._focal_plane_frame = _frames.FocalPlaneFrame(
            instrument=instrument,
            unit=u.Unit(self._ast.getFrame(self._focal_plane_frame_id, copy=False).getUnit(1)),
        )
        self._field_angle_frame = _frames.FieldAngleFrame(instrument=instrument)
        if self._field_angle_frame_id == 0:
            raise ValueError("No FIELD_ANGLE frame in camera AST FrameSet.")

    def __eq__(self, other: object) -> bool:
        if type(other) is not CameraFrameSet:
            return NotImplemented
        # Every cached attribute on this class is derived from ``_ast`` and
        # the instrument name.  Compare the *simplified* AST serialisations
        # explicitly rather than relying on ``Object.__eq__``: what we care
        # about is that the two frame sets describe the same transforms, and
        # simplifying first makes the check about behaviour rather than the
        # particular intermediate representation.
        return (
            self.instrument == other.instrument
            and self._ast.simplified().show() == other._ast.simplified().show()
        )

    __hash__ = None  # type: ignore[assignment]

    @property
    def instrument(self) -> str:
        """Name of the instrument (`str`)."""
        return self._focal_plane_frame.instrument

    def _describe(self, options: DescribeOptions = DescribeOptions(), /) -> Report:
        """Return a `Report` describing this camera frame set.

        Parameters
        ----------
        options : `DescribeOptions`, optional
            Rendering options.  `DescribeOptions.brief` omits the detector
            list, which is one entry per detector in the camera.
        """
        detectors = sorted(self._detector_frame_ids)
        count = len(detectors)
        summary = f"CameraFrameSet({self.instrument!r}, {count} detector{'' if count == 1 else 's'})"
        fields = [
            ReportField(label="instrument", value=self.instrument, role=FieldRole.DERIVED),
            # The focal plane and field angle frames are required by the
            # constructor, so only their configuration is worth reporting.
            ReportField(
                label="focal plane unit",
                value=self._focal_plane_frame.unit,
                role=FieldRole.DERIVED,
            ),
        ]
        if not options.brief:
            fields.append(
                ReportField(
                    label="detectors",
                    value=", ".join(str(detector) for detector in detectors),
                    role=FieldRole.DERIVED,
                )
            )
        return Report(type_name="CameraFrameSet", summary=summary, fields=fields)

    def focal_plane(self, visit: int | None = None) -> _frames.FocalPlaneFrame:
        """Return a focal plane frame for this instrument.

        Parameters
        ----------
        visit
            ID for the visit this frame will correspond to.  This only needs
            to be provided in contexts where camera frames will be related to
            the sky via a `~tadpl.SkyProjection`.
        """
        if visit is None:
            return self._focal_plane_frame
        else:
            return self._focal_plane_frame.model_copy(update={"visit": visit})

    def field_angle(self, visit: int | None = None) -> _frames.FieldAngleFrame:
        """Return a field angle frame for this instrument.

        Parameters
        ----------
        visit
            ID for the visit this frame will correspond to.  This only needs
            to be provided in contexts where camera frames will be related to
            the sky via a `~tadpl.SkyProjection`.
        """
        if visit is None:
            return self._field_angle_frame
        else:
            return self._field_angle_frame.model_copy(update={"visit": visit})

    def detector(self, detector: int, *, visit: int | None = None) -> _frames.DetectorFrame:
        """Return a detector pixel-coordinate frame for this instrument.

        Parameters
        ----------
        detector
            ID of the detector.
        visit
            ID for the visit this frame will correspond to.  This only needs
            to be provided in contexts where camera frames will be related to
            the sky via a `~tadpl.SkyProjection`.
        """
        try:
            frame_id = self._detector_frame_ids[detector]
        except KeyError:
            raise FrameLookupError(
                f"No frame for detector {detector!r} in camera for {self.instrument!r}."
            ) from None
        ast_frame = self._ast.getFrame(frame_id, copy=False)
        # AST's Bottom and Top are both inclusive, but Box.stop is exclusive.
        bbox = Box.factory[
            int(ast_frame.getBottom(2)) : int(ast_frame.getTop(2)) + 1,
            int(ast_frame.getBottom(1)) : int(ast_frame.getTop(1)) + 1,
        ]
        return _frames.DetectorFrame(instrument=self.instrument, detector=detector, visit=visit, bbox=bbox)

    def __contains__(self, frame: _frames.Frame) -> bool:
        try:
            self._parse_frame_arg(frame)
            return True
        except FrameLookupError:
            return False

    def __getitem__[I: _frames.Frame, O: _frames.Frame](self, key: tuple[I, O]) -> Transform[I, O]:
        in_frame, out_frame = key
        in_frame_id, in_bounds = self._parse_frame_arg(in_frame)
        out_frame_id, out_bounds = self._parse_frame_arg(out_frame)
        return Transform(
            in_frame,
            out_frame,
            self._ast.getMapping(in_frame_id, out_frame_id),
            in_bounds=in_bounds,
            out_bounds=out_bounds,
        )

    def _parse_frame_arg(self, frame: _frames.Frame) -> tuple[int, Bounds | None]:
        bounds: Bounds | None = None
        match frame:
            case _frames.DetectorFrame(instrument=self.instrument, detector=detector_id):
                try:
                    frame_id = self._detector_frame_ids[detector_id]
                except KeyError:
                    raise FrameLookupError(
                        f"No frame for detector {detector_id!r} in camera for {self.instrument!r}."
                    ) from None
                bounds = frame.bbox
            case _frames.FocalPlaneFrame(instrument=self.instrument):
                frame_id = self._focal_plane_frame_id
            case _frames.FieldAngleFrame(instrument=self.instrument):
                frame_id = self._field_angle_frame_id
            case _:
                raise FrameLookupError(f"Invalid frame for camera {self.instrument}: {frame!r}.")
        return frame_id, bounds

    def serialize(self, archive: OutputArchive[Any]) -> CameraFrameSetSerializationModel:
        """Serialize the frame set to an archive.

        Parameters
        ----------
        archive
            Archive to serialize to.

        Returns
        -------
        `CameraFrameSetSerializationModel`
            Serialized form of the frame set.
        """
        return CameraFrameSetSerializationModel(instrument=self.instrument, ast=self._ast.show())

    @staticmethod
    def _get_archive_tree_type(
        pointer_type: type[pydantic.BaseModel],
    ) -> type[CameraFrameSetSerializationModel]:
        """Return the serialization model type for this object for an archive
        type that uses the given pointer type.
        """
        return CameraFrameSetSerializationModel

    @classmethod
    def from_legacy(cls, camera: Any, name: str | None = None) -> CameraFrameSet:
        """Construct a transform from a legacy `lsst.afw.cameraGeom.Camera`.

        Parameters
        ----------
        camera
            An `lsst.afw.cameraGeom.Camera` instance to convert.
        name
            Instrument name.  Defaults to ``camera.getName()``.
        """
        transform_map = camera.getTransformMap()
        ast_frame_set = transform_map.makeFrameSet(list(camera))
        if name is None:
            name = camera.getName()
        return CameraFrameSet(name, ast_frame_set)


class CameraFrameSetSerializationModel(ArchiveTree):
    """Serialization model for `CameraFrameSet`."""

    SCHEMA_NAME: ClassVar[str] = "camera_frame_set"
    SCHEMA_URL_BASE: ClassVar[str] = "https://images.lsst.io/schemas"
    SCHEMA_VERSION: ClassVar[str] = "1.0.0"
    MIN_READ_VERSION: ClassVar[int] = 1
    PUBLIC_TYPE: ClassVar[type] = CameraFrameSet

    instrument: str = pydantic.Field(description="Name of the instrument.")
    ast: str = pydantic.Field(
        description="A serialized Starlink AST FrameSet, using the AST native encoding."
    )

    def deserialize(self, archive: InputArchive[Any], **kwargs: Any) -> CameraFrameSet:
        """Deserialize a frame set from an archive.

        Parameters
        ----------
        archive
            Archive to read from.
        **kwargs
            Unsupported keyword arguments are accepted only to provide better
            error messages (raising
            `~tadpl.serialization.InvalidParameterError`).
        """
        if kwargs:
            raise InvalidParameterError(f"Unrecognized parameters for CameraFrameSet: {set(kwargs.keys())}.")
        return CameraFrameSet(self.instrument, astshim.FrameSet.fromString(self.ast))
