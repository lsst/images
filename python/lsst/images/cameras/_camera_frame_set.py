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

from collections.abc import Iterable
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
    `~CameraFrameSetSerializationModel.deserialize`), converting a legacy
    `lsst.afw.cameraGeom` object (`from_legacy`), or composing coordinate
    transforms with `from_transforms`.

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
        # Reset the current frame to the base frame to make the FrameSet's
        # as-a-Frame attributes deterministic.
        self._ast.current = self._ast.base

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

    @staticmethod
    def from_transforms(
        focal_plane_to_field_angle: Transform[_frames.FocalPlaneFrame, _frames.FieldAngleFrame],
        detector_to_focal_plane: Iterable[Transform[_frames.DetectorFrame, _frames.FocalPlaneFrame]],
    ) -> CameraFrameSet:
        """Construct a frame set from coordinate transforms.

        Parameters
        ----------
        focal_plane_to_field_angle
            Transform from focal-plane to field-angle coordinates.
        detector_to_focal_plane
            Iterable of per-detector pixel to focal-plane transforms.

        Returns
        -------
        frame_set : `CameraFrameSet`
            A frame set relating the detector, focal-plane, and field-angle
            coordinate systems of the camera.

        Notes
        -----
        All frame objects on the given transforms must have the same
        ``instrument``, the same visit ID, and consistent focal plane units.

        The AST frames are written with the titles, axis labels, axis units,
        and zero-padded detector idents that
        `lsst.afw.cameraGeom.TransformMap.makeFrameSet` writes, so a frame set
        built here compares equal to one converted from an equivalent legacy
        `lsst.afw.cameraGeom.Camera`.
        """
        fp_frame = focal_plane_to_field_angle.in_frame
        fa_frame = focal_plane_to_field_angle.out_frame
        detector_transforms = list(detector_to_focal_plane)
        if fp_frame.instrument != fa_frame.instrument:
            raise ValueError(
                f"Focal plane frame has instrument={fp_frame.instrument}, while field angle frame has "
                f"{fa_frame.instrument}."
            )
        if fp_frame.visit != fa_frame.visit:
            raise ValueError(
                f"Focal plane frame has visit={fp_frame.visit}, while field angle frame has {fa_frame.visit}."
            )
        for transform in detector_transforms:
            if fp_frame.instrument != transform.in_frame.instrument:
                raise ValueError(
                    f"Focal plane frame has instrument={fp_frame.instrument}, while detector frame "
                    f"{transform.in_frame.detector} has {transform.in_frame.instrument}."
                )
            if fp_frame.visit != transform.in_frame.visit:
                raise ValueError(
                    f"Focal plane frame has visit={fp_frame.visit}, while detector frame "
                    f"{transform.in_frame.detector} has {transform.in_frame.visit}."
                )
            if transform.out_frame != fp_frame:
                raise ValueError(
                    f"Detector transform output frame must be {fp_frame!r}, got {transform.out_frame!r}."
                )
        ast_frame_set = astshim.FrameSet(
            CameraFrameSet._make_ast_frame(
                "FOCAL_PLANE", title="Focal Plane Coordinates", unit=str(fp_frame.unit)
            )
        )
        ast_frame_set.addFrame(
            astshim.FrameSet.BASE,
            focal_plane_to_field_angle._ast_mapping,
            CameraFrameSet._make_ast_frame(
                "FIELD_ANGLE", title="Field Angle Coordinates", unit=str(fa_frame.unit)
            ),
        )
        for transform in detector_transforms:
            # Detector IDs are zero-padded to three digits in the frame ident
            # to match lsst.afw.cameraGeom.
            ast_frame_set.addFrame(
                astshim.FrameSet.BASE,
                transform._ast_mapping.inverted(),
                CameraFrameSet._make_ast_frame(
                    f"DETECTOR_{transform.in_frame.detector:03d}",
                    title=f"Pixel Coordinates (Detector {transform.in_frame.detector})",
                    unit="pix",
                    bbox=transform.in_frame.bbox,
                ),
            )
        return CameraFrameSet(fp_frame.instrument, ast_frame_set)

    @staticmethod
    def _make_ast_frame(
        ident: str,
        *,
        title: str,
        unit: u.UnitBase | None = None,
        bbox: Box | None = None,
    ) -> Any:
        lines = ["Begin Frame", f'  Ident = "{ident}"', " IsA Object", f'  Title = "{title}"', "  Naxes = 2"]
        for axis, label in ((1, "x"), (2, "y")):
            lines += [f"  Ax{axis} =", "    Begin Axis", f'      Label = "{label}"']
            if unit is not None:
                lines.append(f'      Unit = "{unit}"')
            if bbox is not None:
                interval = bbox.x if axis == 1 else bbox.y
                lines.append(f"      Bottom = {interval.min}")
                lines.append(f"      Top = {interval.max}")
            lines.append("    End Axis")
        lines.append("End Frame")
        return astshim.Frame.fromString("\n".join(lines))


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
