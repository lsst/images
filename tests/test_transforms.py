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
    Box,
    DetectorFrame,
    FocalPlaneFrame,
    GeneralFrame,
    SkyProjection,
    Transform,
    TransformSerializationModel,
)
from lsst.images._transforms import _ast as astshim
from lsst.images.cameras import CameraFrameSet, CameraFrameSetSerializationModel
from lsst.images.fits import PointerModel
from lsst.images.serialization import ArchiveTree, InputArchive, JsonRef, OutputArchive
from lsst.images.tests import (
    DP2_VISIT_DETECTOR_DATA_ID,
    RoundtripFits,
    RoundtripJson,
    check_transform,
    compare_sky_projection_to_legacy_wcs,
    legacy_points_to_xy_array,
    make_random_sky_projection,
    reset_afw_mask_planes,  # noqa: F401
)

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
def legacy_detector_wcs(reset_afw_mask_planes: None) -> dict[str, Any]:  # noqa: F811
    """Return WCS-related objects read from visit_image.fits.

    Skips if TESTDATA_IMAGES_DIR is unset or lsst.afw.image is unavailable.
    """
    # reset_afw_mask_planes will have already skipped if afw is not available.
    from lsst.afw.image import ExposureFitsReader

    if EXTERNAL_DATA_DIR is None:
        pytest.skip("TESTDATA_IMAGES_DIR is not in the environment.")
    filename = os.path.join(EXTERNAL_DATA_DIR, "dp2", "legacy", "visit_image.fits")
    reader = ExposureFitsReader(filename)
    return {
        "legacy_wcs": reader.readWcs(),
        "wcs_bbox": Box.from_legacy(reader.readDetector().getBBox()),
        "subimage_bbox": Box.from_legacy(reader.readBBox()),
    }


def compare_to_legacy_camera(legacy_camera: Any, frame_set: CameraFrameSet) -> None:
    """Assert that transforms extracted from a CameraFrameSet match the
    legacy afw implementations.
    """
    from lsst.afw.cameraGeom import FIELD_ANGLE, FOCAL_PLANE, PIXELS
    from lsst.geom import Point2D

    legacy_detector = legacy_camera[16]
    pixel_legacy_points = [Point2D(50.0, 60.0), Point2D(801.2, 322.8), Point2D(33.5, 22.1)]
    fp_legacy_points = [legacy_detector.transform(p, PIXELS, FOCAL_PLANE) for p in pixel_legacy_points]
    fa_legacy_points = [legacy_detector.transform(p, PIXELS, FIELD_ANGLE) for p in pixel_legacy_points]
    pixel_xy_array = legacy_points_to_xy_array(pixel_legacy_points)
    fp_xy_array = legacy_points_to_xy_array(fp_legacy_points)
    fa_xy_array = legacy_points_to_xy_array(fa_legacy_points)
    # Test transforms extracted directly from the frame set.
    pixel_to_fp = frame_set[frame_set.detector(16), frame_set.focal_plane()]
    check_transform(pixel_to_fp, pixel_xy_array, fp_xy_array, frame_set.detector(16), frame_set.focal_plane())
    pixel_to_fa = frame_set[frame_set.detector(16), frame_set.field_angle()]
    check_transform(pixel_to_fa, pixel_xy_array, fa_xy_array, frame_set.detector(16), frame_set.field_angle())
    fp_to_fa = frame_set[frame_set.focal_plane(), frame_set.field_angle()]
    check_transform(fp_to_fa, fp_xy_array, fa_xy_array, frame_set.focal_plane(), frame_set.field_angle())
    # Test a composition.
    pixel_to_fa_indirect = pixel_to_fp.then(fp_to_fa)
    check_transform(
        pixel_to_fa_indirect,
        pixel_xy_array,
        fa_xy_array,
        frame_set.detector(16),
        frame_set.field_angle(),
    )
    pixel_to_fp_d, fp_to_fa_d = pixel_to_fa_indirect.decompose()
    check_transform(
        pixel_to_fp_d, pixel_xy_array, fp_xy_array, frame_set.detector(16), frame_set.focal_plane()
    )
    check_transform(fp_to_fa_d, fp_xy_array, fa_xy_array, frame_set.focal_plane(), frame_set.field_angle())
    fa_to_fp_d, fp_to_pixel_d = pixel_to_fa_indirect.inverted().decompose()
    check_transform(fa_to_fp_d, fa_xy_array, fp_xy_array, frame_set.field_angle(), frame_set.focal_plane())
    check_transform(
        fp_to_pixel_d, fp_xy_array, pixel_xy_array, frame_set.focal_plane(), frame_set.detector(16)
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
    compare_to_legacy_camera(legacy_camera, frame_set)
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
    compare_to_legacy_camera(legacy_camera, roundtrip1.result.frames)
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
    compare_to_legacy_camera(legacy_camera, roundtrip2.result.frames)
    assert roundtrip2.result.pixels_to_fp.in_frame == frame_set.detector(detector_id)
    assert roundtrip2.result.pixels_to_fp.out_frame == frame_set.focal_plane()
    assert (
        roundtrip2.result.pixels_to_fp._ast_mapping.simplified().show()
        == test_holder.pixels_to_fp._ast_mapping.simplified().show()
    )


def test_fits_wcs_projection_to_legacy() -> None:
    """Verify that a projection created by from_fits_wcs can be converted
    to a legacy SkyWcs.

    The AST pixel frame uses the domain PIXEL, while lsst.afw.geom.SkyWcs
    requires PIXELS, so to_legacy has to rename it.
    """
    pytest.importorskip("lsst.afw.geom")
    rng = np.random.default_rng(43)
    bbox = Box.factory[75:275, 25:225]
    pixel_frame = GeneralFrame(unit=u.pix)
    sky_projection = make_random_sky_projection(rng, pixel_frame, bbox)
    legacy_wcs = sky_projection.to_legacy()
    compare_sky_projection_to_legacy_wcs(sky_projection, legacy_wcs, pixel_frame, bbox, is_fits=True)
    # The conversion must not modify the projection in place: its own AST
    # mapping keeps the PIXEL domain, and the conversion is repeatable.
    frame_set = sky_projection.pixel_to_sky_transform._ast_mapping
    assert isinstance(frame_set, astshim.FrameSet)
    domains = {frame_set.getFrame(i, copy=False).domain for i in range(1, frame_set.nFrame + 1)}
    assert "PIXEL" in domains
    assert "PIXELS" not in domains
    compare_sky_projection_to_legacy_wcs(
        sky_projection, sky_projection.to_legacy(), pixel_frame, bbox, is_fits=True
    )


def test_detector_wcs(legacy_detector_wcs: dict[str, Any]) -> None:
    """Test the Transform/SkyProjection representation of a detector WCS."""
    legacy_wcs = legacy_detector_wcs["legacy_wcs"]
    wcs_bbox = legacy_detector_wcs["wcs_bbox"]
    subimage_bbox = legacy_detector_wcs["subimage_bbox"]
    detector_frame = DetectorFrame(**DP2_VISIT_DETECTOR_DATA_ID, bbox=wcs_bbox)
    sky_projection = SkyProjection.from_legacy(legacy_wcs, detector_frame)
    assert sky_projection.fits_approximation is not None
    compare_sky_projection_to_legacy_wcs(sky_projection, legacy_wcs, detector_frame, subimage_bbox)
    # When we convert from a legacy SkyWcs, the internal AST Mapping needs
    # to really be an AST FrameSet in order to be able to convert back.
    assert "Begin FrameSet" in sky_projection.show()
    compare_sky_projection_to_legacy_wcs(
        sky_projection, sky_projection.to_legacy(), detector_frame, subimage_bbox
    )
    assert "Begin FrameSet" in sky_projection.fits_approximation.show()
    compare_sky_projection_to_legacy_wcs(
        sky_projection.fits_approximation,
        sky_projection.fits_approximation.to_legacy(),
        detector_frame,
        subimage_bbox,
        is_fits=True,
    )
    with RoundtripJson(sky_projection, "SkyProjection") as roundtrip:
        pass
    compare_sky_projection_to_legacy_wcs(roundtrip.result, legacy_wcs, detector_frame, subimage_bbox)
    # The AST FrameSet-ness needs to propagate through serialization.
    assert "Begin FrameSet" in roundtrip.result.show()
    compare_sky_projection_to_legacy_wcs(
        sky_projection, roundtrip.result.to_legacy(), detector_frame, subimage_bbox
    )
    with RoundtripJson(sky_projection.fits_approximation, "SkyProjection") as roundtrip:
        pass
    compare_sky_projection_to_legacy_wcs(
        roundtrip.result,
        legacy_wcs.getFitsApproximation(),
        detector_frame,
        subimage_bbox,
        is_fits=True,
    )
    assert "Begin FrameSet" in roundtrip.result.show()
    compare_sky_projection_to_legacy_wcs(
        sky_projection.fits_approximation,
        roundtrip.result.to_legacy(),
        detector_frame,
        subimage_bbox,
        is_fits=True,
    )


def test_detector_wcs_full_bbox(legacy_detector_wcs: dict[str, Any]) -> None:
    """Test that a from_legacy sky projection matchesthe legacy WCS over the
    whole detector bbox, not just a subregion away from the origin.

    We use a smaller box in most other tests for performance reasons, but this
    one is more senstive to the precision floor close to the origin in
    particular.
    """
    legacy_wcs = legacy_detector_wcs["legacy_wcs"]
    wcs_bbox = legacy_detector_wcs["wcs_bbox"]
    detector_frame = DetectorFrame(**DP2_VISIT_DETECTOR_DATA_ID, bbox=wcs_bbox)
    sky_projection = SkyProjection.from_legacy(legacy_wcs, detector_frame)
    compare_sky_projection_to_legacy_wcs(sky_projection, legacy_wcs, detector_frame, wcs_bbox)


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
