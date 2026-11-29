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

import dataclasses
import functools
import os
from typing import Any, ClassVar

import astropy.units as u
import numpy as np
import pydantic
import pytest

from lsst.images import (
    YX,
    Box,
    DetectorFrame,
    FieldAngleFrame,
    FocalPlaneFrame,
    Transform,
    TransformSerializationModel,
)
from lsst.images.cameras import (
    Amplifier,
    AmplifierCalibrations,
    AmplifierRawGeometry,
    CameraFrameSet,
    CameraFrameSetSerializationModel,
    Detector,
    ReadoutCorner,
)
from lsst.images.describe import DescribableMixin, Report
from lsst.images.fits import PointerModel
from lsst.images.serialization import (
    ArchiveTree,
    InputArchive,
    JsonRef,
    OutputArchive,
    read_archive,
)
from lsst.images.tests import (
    DP2_VISIT_DETECTOR_DATA_ID,
    RoundtripFits,
    RoundtripJson,
    check_transform,
    compare_amplifier_to_legacy,
    compare_detector_to_legacy,
    legacy_points_to_xy_array,
    reset_afw_mask_planes,  # noqa: F401
)

LOCAL_DATA_DIR = os.path.join(os.path.dirname(__file__), "data")

EXTERNAL_DATA_DIR = os.environ.get("TESTDATA_IMAGES_DIR", None)


@pytest.fixture(scope="session")
def legacy_camera() -> Any:
    """Return a legacy Camera loaded from camera.fits.

    Skips if TESTDATA_IMAGES_DIR is unset or lsst.afw.cameraGeom is
    unavailable.
    """
    if EXTERNAL_DATA_DIR is None:
        pytest.skip("TESTDATA_IMAGES_DIR is not in the environment.")
    try:
        from lsst.afw.cameraGeom import Camera
    except ImportError:
        pytest.skip("'lsst.afw.cameraGeom' could not be imported.")
    filename = os.path.join(EXTERNAL_DATA_DIR, "dp2", "legacy", "camera.fits")
    return Camera.readFits(filename)


@pytest.fixture
def legacy_camera_data(reset_afw_mask_planes: None) -> dict[str, Any]:  # noqa: F811
    """Return a dict with legacy_camera and legacy_detector loaded from the
    test data directory.
    """
    if EXTERNAL_DATA_DIR is None:
        pytest.skip("TESTDATA_IMAGES_DIR is not in the environment.")
    # reset_afw_mask_planes will have already skipped if afw is not available.
    from lsst.afw.cameraGeom import Camera as LegacyCamera
    from lsst.afw.image import ExposureFitsReader

    legacy_camera = LegacyCamera.readFits(os.path.join(EXTERNAL_DATA_DIR, "dp2", "legacy", "camera.fits"))
    legacy_detector = ExposureFitsReader(
        os.path.join(EXTERNAL_DATA_DIR, "dp2", "legacy", "visit_image.fits")
    ).readDetector()
    return {"legacy_camera": legacy_camera, "legacy_detector": legacy_detector}


def test_visit_image_detector_legacy_conversions(legacy_camera_data: dict[str, Any]) -> None:
    """Test converting a visit-image detector from legacy and back with
    serialization in between.
    """
    legacy_detector = legacy_camera_data["legacy_detector"]
    detector = Detector.from_legacy(
        legacy_detector,
        instrument=DP2_VISIT_DETECTOR_DATA_ID["instrument"],
        visit=DP2_VISIT_DETECTOR_DATA_ID["visit"],
    )
    compare_detector_to_legacy(detector, legacy_detector, is_raw_assembled=True)
    with RoundtripFits(detector) as roundtrip:
        pass
    compare_detector_to_legacy(roundtrip.result, legacy_detector, is_raw_assembled=True)
    compare_detector_to_legacy(detector, roundtrip.result.to_legacy(), is_raw_assembled=True)


def test_camera_detector_legacy_conversions(legacy_camera_data: dict[str, Any]) -> None:
    """Test converting one detector of each type from a legacy Camera and
    back.
    """
    legacy_camera = legacy_camera_data["legacy_camera"]
    detector_types_seen = set()
    for legacy_detector_1 in legacy_camera:
        if legacy_detector_1.getType() in detector_types_seen:
            continue
        detector_types_seen.add(legacy_detector_1.getType())
        detector = Detector.from_legacy(
            legacy_detector_1,
            instrument=DP2_VISIT_DETECTOR_DATA_ID["instrument"],
        )
        compare_detector_to_legacy(detector, legacy_detector_1, is_raw_assembled=False)
        with RoundtripFits(detector) as roundtrip:
            pass
        compare_detector_to_legacy(roundtrip.result, legacy_detector_1, is_raw_assembled=False)
        legacy_detector_2 = roundtrip.result.to_legacy()
        compare_detector_to_legacy(detector, legacy_detector_2, is_raw_assembled=False)


def test_expanded_detector_roundtrip(legacy_camera_data: dict[str, Any]) -> None:
    """Test round-tripping a detector that holds both assembled and
    unassembled raw amplifier geometry.
    """
    legacy_camera = legacy_camera_data["legacy_camera"]
    legacy_detector = legacy_camera_data["legacy_detector"]
    legacy_camera_detector = legacy_camera[DP2_VISIT_DETECTOR_DATA_ID["detector"]]
    detector = Detector.from_legacy(
        legacy_camera_detector,
        instrument=DP2_VISIT_DETECTOR_DATA_ID["instrument"],
        visit=DP2_VISIT_DETECTOR_DATA_ID["visit"],
        is_raw_assembled=False,
    )
    for amplifier, legacy_assembled_amplifier in zip(
        detector.amplifiers, legacy_detector.getAmplifiers(), strict=True
    ):
        assert amplifier.unassembled_raw_geometry is not None
        assert amplifier.assembled_raw_geometry is None
        amplifier.assembled_raw_geometry = AmplifierRawGeometry.from_legacy_amplifier(
            legacy_assembled_amplifier
        )
    with RoundtripFits(detector) as roundtrip:
        pass
    compare_detector_to_legacy(roundtrip.result, legacy_camera_detector, is_raw_assembled=False)
    compare_detector_to_legacy(roundtrip.result, legacy_detector, is_raw_assembled=True)


def test_as_flips() -> None:
    """Tes that ReadoutCorner.as_flips returns the correct YX flip flags for
    each corner.
    """
    assert ReadoutCorner.LL.as_flips() == YX(y=False, x=False)
    assert ReadoutCorner.LR.as_flips() == YX(y=False, x=True)
    assert ReadoutCorner.UL.as_flips() == YX(y=True, x=False)
    assert ReadoutCorner.UR.as_flips() == YX(y=True, x=True)


def test_flips_roundtrip() -> None:
    """Test that ReadoutCorner.from_flips is the inverse of as_flips for all
    corners.
    """
    for corner in ReadoutCorner:
        flips = corner.as_flips()
        assert ReadoutCorner.from_flips(y=flips.y, x=flips.x) is corner


def test_apply_flips() -> None:
    """Test that ReadoutCorner.apply_flips with identity returns the same
    corner, and a few specific flips are correct.
    """
    for corner in ReadoutCorner:
        assert corner.apply_flips(y=False, x=False) is corner
    assert ReadoutCorner.LL.apply_flips(y=True, x=True) is ReadoutCorner.UR
    assert ReadoutCorner.LR.apply_flips(y=False, x=True) is ReadoutCorner.LL
    assert ReadoutCorner.UL.apply_flips(y=True, x=False) is ReadoutCorner.LL
    assert ReadoutCorner.UR.apply_flips(y=True, x=True) is ReadoutCorner.LL


def test_detector_describe() -> None:
    """Detector._describe returns a Report with the expected fields."""
    detector = read_archive(os.path.join(LOCAL_DATA_DIR, "detector.json"), Detector)
    assert isinstance(detector, DescribableMixin)
    report = detector._describe()
    assert isinstance(report, Report)
    assert report.type_name == "Detector"
    labels = {f.label for f in report.fields}
    assert "instrument" in labels
    assert "name" in labels
    assert "id" in labels
    assert "type" in labels
    assert "serial" in labels
    assert "bbox" in labels
    name_field = next(f for f in report.fields if f.label == "name")
    assert name_field.value == detector.name


def _make_legacy_amplifier(*, has_prescan: bool) -> Any:
    """Return a legacy amplifier with a simple raw geometry.

    The raw regions tile the raw bounding box: 4 columns of prescan, 100
    columns of data and 10 columns of serial overscan make up its 114
    columns, and 50 rows of data plus 6 rows of parallel overscan make up
    its 56 rows.

    Parameters
    ----------
    has_prescan
        Whether to give the amplifier a prescan region.  DECam amplifiers
        have none, and afw reports a missing region as an empty box.
    """
    from lsst.afw.cameraGeom import Amplifier as LegacyAmplifier
    from lsst.afw.cameraGeom import ReadoutCorner as LegacyReadoutCorner
    from lsst.geom import Box2I, Extent2I, Point2I

    builder = LegacyAmplifier.Builder()
    builder.setName("C00")
    builder.setBBox(Box2I(Point2I(0, 0), Extent2I(100, 50)))
    builder.setRawBBox(Box2I(Point2I(0, 0), Extent2I(114, 56)))
    builder.setRawDataBBox(Box2I(Point2I(4, 0), Extent2I(100, 50)))
    builder.setRawSerialOverscanBBox(Box2I(Point2I(104, 0), Extent2I(10, 50)))
    builder.setRawParallelOverscanBBox(Box2I(Point2I(4, 50), Extent2I(100, 6)))
    if has_prescan:
        builder.setRawPrescanBBox(Box2I(Point2I(0, 0), Extent2I(4, 50)))
    # LL plus a flip in x puts the readout corner of the trimmed image at
    # LR, so the tests can tell whether the corner was converted.
    builder.setReadoutCorner(LegacyReadoutCorner.LL)
    builder.setRawFlipX(True)
    builder.setRawXYOffset(Extent2I(0, 0))
    return builder.finish()


def test_amplifier_calibrations_nan_sentinels_equal() -> None:
    """Test that two calibrations whose NaN sentinels (an unset suspect
    level, unused linearity coefficients) survived a JSON round trip
    compare equal, so a round-tripped block does not spuriously compare
    unequal to its source.
    """
    calibrations = AmplifierCalibrations(
        gain=3.43,
        read_noise=1.5,
        saturation=50000.0,
        suspect_level=np.nan,
        linearity_coefficients=np.array([1.6e-7, 0.0, np.nan, np.nan]),
        linearity_type="Squared",
    )
    round_tripped = AmplifierCalibrations.model_validate_json(calibrations.model_dump_json())
    assert round_tripped == calibrations


def test_amplifier_with_full_raw_geometry(reset_afw_mask_planes: None) -> None:  # noqa: F811
    """Test converting a legacy amplifier whose raw geometry can be fully
    represented.
    """
    legacy_amplifier = _make_legacy_amplifier(has_prescan=True)
    amplifier = Amplifier.from_legacy(legacy_amplifier, is_raw_assembled=True)
    raw_geometry = amplifier.assembled_raw_geometry
    assert raw_geometry is not None
    assert amplifier.unassembled_raw_geometry is None
    # The legacy readout corner belongs to the raw image, which is flipped in
    # x relative to the assembled, trimmed image.
    assert raw_geometry.readout_corner == ReadoutCorner.LL
    assert amplifier.readout_corner == ReadoutCorner.LR
    compare_amplifier_to_legacy(amplifier, legacy_amplifier, is_raw_assembled=True)
    round_tripped = amplifier.to_legacy_builder(True).finish()
    compare_amplifier_to_legacy(amplifier, round_tripped, is_raw_assembled=True)


def test_amplifier_without_prescan(reset_afw_mask_planes: None) -> None:  # noqa: F811
    """Test converting a legacy amplifier whose prescan region is empty.

    `Box` requires a positive size, so the prescan box is `None` while the
    rest of the raw geometry is kept.
    """
    legacy_amplifier = _make_legacy_amplifier(has_prescan=False)
    raw_geometry = AmplifierRawGeometry.from_legacy_amplifier(legacy_amplifier)
    assert raw_geometry.prescan_bbox is None
    assert raw_geometry.serial_prescan_bbox is None
    assert raw_geometry.horizontal_prescan_bbox is None
    amplifier = Amplifier.from_legacy(legacy_amplifier, is_raw_assembled=True)
    assert amplifier.assembled_raw_geometry is not None
    assert amplifier.assembled_raw_geometry.prescan_bbox is None
    assert amplifier.unassembled_raw_geometry is None
    assert amplifier.assembled_raw_geometry.readout_corner == ReadoutCorner.LL
    assert amplifier.readout_corner == ReadoutCorner.LR
    compare_amplifier_to_legacy(amplifier, legacy_amplifier, is_raw_assembled=True)
    # Everything but the prescan survives the round trip, and the prescan
    # comes back as the empty box afw uses for an amplifier that has none.
    round_tripped = amplifier.to_legacy_builder(True).finish()
    assert round_tripped.getRawPrescanBBox().isEmpty()
    assert round_tripped.getRawBBox() == legacy_amplifier.getRawBBox()
    assert round_tripped.getRawDataBBox() == legacy_amplifier.getRawDataBBox()
    assert round_tripped.getRawSerialOverscanBBox() == legacy_amplifier.getRawSerialOverscanBBox()
    assert round_tripped.getRawParallelOverscanBBox() == legacy_amplifier.getRawParallelOverscanBBox()
    assert round_tripped.getRawFlipX() == legacy_amplifier.getRawFlipX()
    assert round_tripped.getReadoutCorner() == legacy_amplifier.getReadoutCorner()
    compare_amplifier_to_legacy(amplifier, round_tripped, is_raw_assembled=True)


def test_amplifier_wrong_raw_geometry_kind(reset_afw_mask_planes: None) -> None:  # noqa: F811
    """Test that asking for the raw geometry the amplifier does not have is
    still an error.
    """
    amplifier = Amplifier.from_legacy(_make_legacy_amplifier(has_prescan=True), is_raw_assembled=True)
    with pytest.raises(ValueError, match="unassembled_raw_geometry is None"):
        amplifier.to_legacy_builder(False)


def test_camera_frame_set_from_legacy_uses_camera_name(reset_afw_mask_planes: None) -> None:  # noqa: F811
    """Test that converting a legacy camera uses the right name."""
    from lsst.afw.cameraGeom.testUtils import CameraWrapper

    legacy_camera = CameraWrapper().camera
    frames = CameraFrameSet.from_legacy(legacy_camera)
    assert frames.instrument == legacy_camera.getName()
    for legacy_detector in legacy_camera:
        assert frames.detector(legacy_detector.getId()).detector == legacy_detector.getId()


def compare_to_legacy_camera(legacy_camera: Any, frame_set: CameraFrameSet, *, detector_id: int) -> None:
    """Assert that transforms extracted from a CameraFrameSet match the
    legacy afw implementations.

    Parameters
    ----------
    legacy_camera
        Legacy `lsst.afw.cameraGeom.Camera` to compare against.
    frame_set
        Frame set to check.  Every detector's bounding box is checked; the
        transforms of one detector are exercised in detail.
    detector_id
        ID of the detector whose transforms are exercised.
    """
    from lsst.afw.cameraGeom import FIELD_ANGLE, FOCAL_PLANE, PIXELS
    from lsst.geom import Point2D

    for legacy_detector in legacy_camera:
        assert frame_set.detector(legacy_detector.getId()).bbox == Box.from_legacy(
            legacy_detector.getBBox()
        ), f"Detector {legacy_detector.getId()}"
    legacy_detector = legacy_camera[detector_id]
    bbox = Box.from_legacy(legacy_detector.getBBox())
    x0, x1 = bbox.x.start, bbox.x.stop - 1
    y0, y1 = bbox.y.start, bbox.y.stop - 1
    # One corner plus two interior points that are not centered on pixels or
    # symmetric about the center, so polynomial cross terms cannot cancel.
    pixel_legacy_points = [
        Point2D(x0, y0),
        Point2D(x0 + 0.25 * (x1 - x0), y0 + 0.75 * (y1 - y0)),
        Point2D(x0 + 0.625 * (x1 - x0), y0 + 0.375 * (y1 - y0)),
    ]
    fp_legacy_points = [legacy_detector.transform(p, PIXELS, FOCAL_PLANE) for p in pixel_legacy_points]
    fa_legacy_points = [legacy_detector.transform(p, PIXELS, FIELD_ANGLE) for p in pixel_legacy_points]
    pixel_xy_array = legacy_points_to_xy_array(pixel_legacy_points)
    fp_xy_array = legacy_points_to_xy_array(fp_legacy_points)
    fa_xy_array = legacy_points_to_xy_array(fa_legacy_points)
    # AST recovers pixel positions through an iterative inverse (TolInv=1e-8),
    # so recovered coordinates carry ~1e-10 of noise that a purely relative
    # tolerance cannot absorb at a pixel or field-angle coordinate of zero.
    pixel_atol = 1e-9 * u.pix
    fp_atol = 1e-7 * u.mm
    fa_atol = 1e-7 * u.arcsec
    # Test transforms extracted directly from the frame set.
    pixel_to_fp = frame_set[frame_set.detector(detector_id), frame_set.focal_plane()]
    check_transform(
        pixel_to_fp,
        pixel_xy_array,
        fp_xy_array,
        frame_set.detector(detector_id),
        frame_set.focal_plane(),
        in_atol=pixel_atol,
        out_atol=fp_atol,
    )
    pixel_to_fa = frame_set[frame_set.detector(detector_id), frame_set.field_angle()]
    check_transform(
        pixel_to_fa,
        pixel_xy_array,
        fa_xy_array,
        frame_set.detector(detector_id),
        frame_set.field_angle(),
        in_atol=pixel_atol,
        out_atol=fa_atol,
    )
    fp_to_fa = frame_set[frame_set.focal_plane(), frame_set.field_angle()]
    check_transform(
        fp_to_fa,
        fp_xy_array,
        fa_xy_array,
        frame_set.focal_plane(),
        frame_set.field_angle(),
        in_atol=fp_atol,
        out_atol=fa_atol,
    )
    # Test a composition.
    pixel_to_fa_indirect = pixel_to_fp.then(fp_to_fa)
    check_transform(
        pixel_to_fa_indirect,
        pixel_xy_array,
        fa_xy_array,
        frame_set.detector(detector_id),
        frame_set.field_angle(),
        in_atol=pixel_atol,
        out_atol=fa_atol,
    )
    pixel_to_fp_d, fp_to_fa_d = pixel_to_fa_indirect.decompose()
    check_transform(
        pixel_to_fp_d,
        pixel_xy_array,
        fp_xy_array,
        frame_set.detector(detector_id),
        frame_set.focal_plane(),
        in_atol=pixel_atol,
        out_atol=fp_atol,
    )
    check_transform(
        fp_to_fa_d,
        fp_xy_array,
        fa_xy_array,
        frame_set.focal_plane(),
        frame_set.field_angle(),
        in_atol=fp_atol,
        out_atol=fa_atol,
    )
    fa_to_fp_d, fp_to_pixel_d = pixel_to_fa_indirect.inverted().decompose()
    check_transform(
        fa_to_fp_d,
        fa_xy_array,
        fp_xy_array,
        frame_set.field_angle(),
        frame_set.focal_plane(),
        in_atol=fa_atol,
        out_atol=fp_atol,
    )
    check_transform(
        fp_to_pixel_d,
        fp_xy_array,
        pixel_xy_array,
        frame_set.focal_plane(),
        frame_set.detector(detector_id),
        in_atol=fp_atol,
        out_atol=pixel_atol,
    )


def test_camera(legacy_camera: Any) -> None:
    """Test CameraFrameSet construction, transforms, and FITS/JSON
    serialization round-trips.

    Also verifies the archive system's pointer and frame-set reference
    machinery.
    """
    legacy_camera = legacy_camera
    frame_set = CameraFrameSet.from_legacy(legacy_camera)
    detector_id: int = DP2_VISIT_DETECTOR_DATA_ID["detector"]
    compare_to_legacy_camera(legacy_camera, frame_set, detector_id=detector_id)
    test_holder = FrameSetTestHolder(
        frames=frame_set,
        pixels_to_fp=frame_set[frame_set.detector(detector_id), frame_set.focal_plane()],
    )
    with RoundtripFits(test_holder) as roundtrip1:
        assert len(roundtrip1.serialized.pixels_to_fp.frames) == 2
        assert len(roundtrip1.serialized.pixels_to_fp.bounds) == 2
        assert len(roundtrip1.serialized.pixels_to_fp.mappings) == 1
        # Instead of storing the AST mapping directly, we should have
        # stored a reference to the frame set:
        assert isinstance(roundtrip1.serialized.pixels_to_fp.mappings[0], PointerModel)
    compare_to_legacy_camera(legacy_camera, roundtrip1.result.frames, detector_id=detector_id)
    assert roundtrip1.result.pixels_to_fp.in_frame == frame_set.detector(detector_id)
    assert roundtrip1.result.pixels_to_fp.out_frame == frame_set.focal_plane()
    assert (
        roundtrip1.result.pixels_to_fp._ast_mapping.simplified().show()
        == test_holder.pixels_to_fp._ast_mapping.simplified().show()
    )
    with RoundtripJson(test_holder) as roundtrip2:
        assert len(roundtrip2.serialized.pixels_to_fp.frames) == 2
        assert len(roundtrip2.serialized.pixels_to_fp.bounds) == 2
        assert len(roundtrip2.serialized.pixels_to_fp.mappings) == 1
        # Instead of storing the AST mapping directly, we should have
        # stored a reference to the frame set:
        assert isinstance(roundtrip2.serialized.pixels_to_fp.mappings[0], JsonRef)
        raw_data = roundtrip2.inspect()
        assert len(raw_data["indirect"]) == 1
        assert raw_data["frames"] == {"$ref": "#/indirect/0"}
    compare_to_legacy_camera(legacy_camera, roundtrip2.result.frames, detector_id=detector_id)
    assert roundtrip2.result.pixels_to_fp.in_frame == frame_set.detector(detector_id)
    assert roundtrip2.result.pixels_to_fp.out_frame == frame_set.focal_plane()
    assert (
        roundtrip2.result.pixels_to_fp._ast_mapping.simplified().show()
        == test_holder.pixels_to_fp._ast_mapping.simplified().show()
    )


def test_frame_set_from_transforms_matches_legacy(legacy_camera: Any) -> None:
    """Build a `~.cameras.CameraFrameSet` from `~.transforms.Transform`
    objects converted out of a legacy Camera and require it to agree with the
    frame set converted from that Camera directly.
    """
    from lsst.afw.cameraGeom import FIELD_ANGLE, FOCAL_PLANE, PIXELS

    instrument = legacy_camera.getName()
    frame_set = CameraFrameSet.from_legacy(legacy_camera)
    focal_plane = frame_set.focal_plane()
    field_angle = frame_set.field_angle()
    first_legacy_detector = next(iter(legacy_camera))
    detector_transforms = {
        legacy_detector.getId(): Transform.from_legacy(
            legacy_detector.getTransform(PIXELS, FOCAL_PLANE),
            DetectorFrame(
                instrument=instrument,
                detector=legacy_detector.getId(),
                bbox=Box.from_legacy(legacy_detector.getBBox()),
            ),
            focal_plane,
        )
        for legacy_detector in legacy_camera
    }
    built = CameraFrameSet.from_transforms(
        instrument,
        focal_plane_unit=focal_plane.unit,
        focal_plane_to_field_angle=Transform.from_legacy(
            first_legacy_detector.getTransform(FOCAL_PLANE, FIELD_ANGLE), focal_plane, field_angle
        ),
        detector_transforms=detector_transforms,
    )
    assert built == frame_set
    compare_to_legacy_camera(legacy_camera, built, detector_id=first_legacy_detector.getId())
    # An AST FrameSet reports the attributes of its current frame, so a frame
    # set assembled by appending frames is named after the last frame added
    # unless it is anchored on its base frame.
    assert built._ast.current == built._ast.base
    assert built._ast.title == "Focal Plane Coordinates"


def test_frame_set_from_transforms_frame_metadata() -> None:
    """`~.cameras.CameraFrameSet.from_transforms` writes the AST frame
    metadata that ``lsst.afw.cameraGeom.TransformMap.makeFrameSet`` writes:
    zero-padded detector idents, per-frame titles, axis labels, and axis
    units.

    Detector IDs are chosen to exercise three-digit padding, including an ID
    that grows past it.
    """
    instrument = "CamTest"
    focal_plane = FocalPlaneFrame(instrument=instrument, unit=u.mm)
    field_angle = FieldAngleFrame(instrument=instrument)
    pixel_scale = 0.011  # mm/pixel
    focal_length = 1.0e4  # mm
    detector_ids = (0, 10, 85, 120, 1234)
    bboxes = {
        detector_id: Box.factory[0 : detector_id + 7, 0 : detector_id + 3] for detector_id in detector_ids
    }
    built = CameraFrameSet.from_transforms(
        instrument,
        focal_plane_unit=u.mm,
        focal_plane_to_field_angle=Transform.affine(
            focal_plane,
            field_angle,
            np.array(
                [[-1.0 / focal_length, 0.0, 0.0], [0.0, 1.0 / focal_length, 0.0], [0.0, 0.0, 1.0]],
            ),
        ),
        detector_transforms={
            detector_id: Transform.affine(
                DetectorFrame(instrument=instrument, detector=detector_id, bbox=bboxes[detector_id]),
                focal_plane,
                np.array([[pixel_scale, 0.0, 0.0], [0.0, pixel_scale, 0.0], [0.0, 0.0, 1.0]]),
            )
            for detector_id in detector_ids
        },
    )
    ast_frames: dict[str, Any] = {}
    for frame_id in range(1, built._ast.nFrame + 1):
        ast_frame = built._ast.getFrame(frame_id, copy=False)
        ast_frames[ast_frame.ident] = ast_frame
    assert set(ast_frames) == {"FOCAL_PLANE", "FIELD_ANGLE"} | {
        f"DETECTOR_{detector_id:03d}" for detector_id in detector_ids
    }
    for ident, title, unit in [
        ("FOCAL_PLANE", "Focal Plane Coordinates", "mm"),
        ("FIELD_ANGLE", "Field Angle Coordinates", "rad"),
    ]:
        assert ast_frames[ident].title == title, ident
        assert (ast_frames[ident].getLabel(1), ast_frames[ident].getLabel(2)) == ("x", "y"), ident
        assert (ast_frames[ident].getUnit(1), ast_frames[ident].getUnit(2)) == (unit, unit), ident
    for detector_id in detector_ids:
        ast_frame = ast_frames[f"DETECTOR_{detector_id:03d}"]
        assert ast_frame.title == f"Pixel Coordinates (Detector {detector_id})"
        assert (ast_frame.getLabel(1), ast_frame.getLabel(2)) == ("x", "y")
        assert (ast_frame.getUnit(1), ast_frame.getUnit(2)) == ("pix", "pix")
        assert built.detector(detector_id).bbox == bboxes[detector_id]


@dataclasses.dataclass
class FrameSetTestHolder:
    """A top-level object that holds a CameraFrameSet and a transform
    extracted from it, for testing archive pointers and frame set references.
    """

    frames: CameraFrameSet
    pixels_to_fp: Transform[DetectorFrame, FocalPlaneFrame]

    def serialize[P: pydantic.BaseModel](self, archive: OutputArchive[P]) -> FrameSetTestHolderModel[P]:
        frames_model = archive.serialize_frame_set(
            "frames", self.frames, self.frames.serialize, key=id(self.frames)
        )
        pixels_to_fp_model = archive.serialize_direct(
            "pixels_to_fp", functools.partial(self.pixels_to_fp.serialize, use_frame_sets=True)
        )
        return FrameSetTestHolderModel[P](frames=frames_model, pixels_to_fp=pixels_to_fp_model)

    @staticmethod
    def _get_archive_tree_type[P: pydantic.BaseModel](
        pointer_type: type[P],
    ) -> type[FrameSetTestHolderModel[P]]:
        return FrameSetTestHolderModel[pointer_type]  # type: ignore


class FrameSetTestHolderModel[P: pydantic.BaseModel](ArchiveTree):
    """The serialization model for FrameSetTestHolder."""

    SCHEMA_NAME: ClassVar[str] = "_test_frame_set_holder"
    SCHEMA_VERSION: ClassVar[str] = "1.0.0"
    MIN_READ_VERSION: ClassVar[int] = 1
    PUBLIC_TYPE: ClassVar[type] = FrameSetTestHolder

    frames: CameraFrameSetSerializationModel | P
    pixels_to_fp: TransformSerializationModel[P]

    def deserialize(self, archive: InputArchive[Any]) -> FrameSetTestHolder:
        assert not isinstance(self.frames, CameraFrameSetSerializationModel), "Archive pointer expected."
        frames = archive.deserialize_pointer(
            self.frames, CameraFrameSetSerializationModel, CameraFrameSetSerializationModel.deserialize
        )
        pixels_to_fp = self.pixels_to_fp.deserialize(archive)
        return FrameSetTestHolder(frames, pixels_to_fp)
